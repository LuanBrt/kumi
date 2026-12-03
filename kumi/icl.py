# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from `sdm/models/kumo/tabular/icl.py` of NVIDIA structured-data-models
# (commit 9eb03956c861bf1468a3fe209fa6e49259ab7cbc). Modified for Kumi: the
# last layer also updates the context rows, and the MLP output head is replaced
# by the attention-retrieval head of `kumi.head`.

"""In-context learning block of Kumi Tabular."""

from typing import Any, cast

import torch
from sdm.cache import Cache, KVCacheEntry
from sdm.models.kumo.tabular.icl import ICLBlock, _clone
from torch import Tensor

from kumi.head import RetrievalHead


class RetrievalICLBlock(ICLBlock):
    """Kumo's ICL transformer followed by a TabPFN-3 retrieval head.

    The layers, label embedding and final norm are those of Kumo's
    :class:`~sdm.models.kumo.tabular.icl.ICLBlock`, with unchanged parameter
    names. Kumo's last layer updates only the query rows, which are all its MLP
    head reads. The retrieval head also needs the final embeddings of the
    context rows as keys, so here every layer updates both.

    Args:
        num_classes: Number of classes, the size of the label embedding.
        channels: Width of the transformer.
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads per layer.
        num_key_value_heads_for_query: Key/value heads that query rows attend
            to, as in Kumo's medium and large models. ``None`` uses all heads.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        num_key_value_heads_for_query: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if num_classes <= 0:
            raise ValueError("Kumi Tabular supports classification only")
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        super().__init__(
            num_classes=num_classes,
            out_channels=num_classes,
            channels=channels,
            num_layers=num_layers,
            num_heads=num_heads,
            num_key_value_heads_for_query=num_key_value_heads_for_query,
            **factory_kwargs,
        )
        # Replace Kumo's `Linear -> GELU -> Linear` head.
        self.head = RetrievalHead(
            channels=channels,
            num_classes=num_classes,
            **factory_kwargs,
        )

    def forward(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:  # [..., R or R_test, num_classes]
        """Return class logits.

        Without ``train_size`` the output covers the query rows,
        ``x[..., R_train:, :]``. With ``train_size`` (padded training) it
        covers all rows, and the caller slices the query rows.
        """
        R_train = y.size(-1)
        context_mask = None
        if train_size is not None:
            context_mask = torch.arange(x.size(-2), device=x.device)
            context_mask = context_mask < train_size[..., None]

        if y.numel() > 0:
            assert self.y_emb is not None
            y_emb = self.y_emb(y)  # [..., R_train, D]
            if context_mask is not None:
                y_emb = y_emb.masked_fill(
                    ~context_mask[..., :R_train, None], 0
                )
            x[..., :R_train, :] += y_emb.to(x.dtype)
            del y_emb

        # Write each layer's output into `x` when no autograd graph needs the
        # input, as Kumo does at inference.
        in_place = not torch.is_grad_enabled() and train_size is None

        for i, layer in enumerate(self.layers):
            cache_key = f"icl_block.layer{i}"

            if self.kv_heads is None or cache is not None:
                result = layer(
                    query=x,
                    key_value=(
                        cast(KVCacheEntry, cache[cache_key])
                        if cache is not None and cache.is_replaying
                        else x[..., :R_train, :]
                    ),
                    seqused_key_value=train_size,
                    return_key_value=cache is not None and cache.is_recording,
                    kv_cache_dtype=None
                    if cache is None
                    else cache.kv_cache_dtype,
                    out=x if in_place else None,
                )

                if cache is not None and cache.is_recording:
                    x, entry = result
                    kv_heads = self.kv_heads
                    if kv_heads is not None and kv_heads < entry.key.size(-2):
                        entry = entry._apply_tensor(
                            lambda t: _clone(t[..., :kv_heads, :])  # noqa: B023
                        )
                    # The rows of the table (-2) are the dimension -3 of
                    # keys and values of shape `[..., R, H, C]`.
                    cache._record(cache_key, entry, dims={-2: -3})
                    del entry
                else:
                    x = result
                del result
                continue

            x_context, entry = layer(
                query=x if train_size is not None else x[..., :R_train, :],
                key_value=x[..., :R_train, :],
                seqused_key_value=train_size,
                return_key_value=True,
                out=x[..., :R_train, :] if in_place else None,
            )
            key_value = KVCacheEntry(
                key=entry.key[..., : self.kv_heads, :].contiguous(),
                value=entry.value[..., : self.kv_heads, :].contiguous(),
            )
            del entry
            x_query = layer(
                query=x if train_size is not None else x[..., R_train:, :],
                key_value=key_value,
                seqused_key_value=train_size,
                out=x[..., R_train:, :] if in_place else None,
            )
            if context_mask is not None:
                x = torch.where(context_mask[..., None], x_context, x_query)
            elif not in_place:
                x = torch.cat([x_context, x_query], -2)
            del x_context, x_query, key_value

        x = self.norm(x)

        if cache is not None and cache.is_replaying:
            # `x` holds only query rows; the head replays its context.
            return self.head(x, None, y, cache=cache)
        return self.head(
            x if train_size is not None else x[..., R_train:, :],
            x[..., :R_train, :],
            y,
            seqused_context=train_size,
            cache=cache,
        )
