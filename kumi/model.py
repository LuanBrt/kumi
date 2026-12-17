# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Derived from `sdm/models/kumo/tabular/model.py` and the checkpoint export of
# `train/kumo/tabular/train.py` of NVIDIA structured-data-models (commit
# 9eb03956c861bf1468a3fe209fa6e49259ab7cbc). Modified for Kumi: the ICL block
# ends in the retrieval head of `kumi.head`, ECOC is removed, only
# classification is supported, and weights load from local checkpoints.

"""Kumi Tabular: Kumo Tabular with a TabPFN-3 attention-retrieval head."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import torch
from sdm import RelatedTables, Stype, TableTensor, Task
from sdm.cache import Cache
from sdm.models import ICLModel
from sdm.models.kumo.tabular.model import (
    MODEL_KWARGS,
    KumoTabular,
    _KumoTabular,
)
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from torch import Tensor
from torch.nn import Identity, Linear

from kumi.icl import RetrievalICLBlock

#: Number of classes of the label embeddings (C_max). ECOC is not used, so
#: tasks with more classes are rejected.
MAX_CLASSES = 100

#: Parameter prefixes of the label embeddings that training replaces with
#: `OneHotLinear`; see `fold_label_projections`.
LABEL_EMBEDDINGS = ("row_embedding.y_emb", "icl_block.y_emb")


class _KumiTabular(_KumoTabular):
    """Kumo's row encoder and ICL transformer with a retrieval head.

    ``forward`` and ``forward_train`` are inherited from Kumo unchanged and
    return class logits from the retrieval head.
    """

    def __init__(
        self,
        num_classes: int = MAX_CLASSES,
        cell_channels: int = 128,
        num_embedding_layers: int = 4,
        num_embedding_heads: int = 4,
        num_inducing_points: int = 128,
        group_size: int = 3,
        num_frequencies: int = 32,
        num_readout_tokens: int = 4,
        icl_channels: int = 512,
        num_icl_layers: int = 12,
        num_icl_heads: int = 8,
        num_icl_key_value_heads_for_query: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        # Skip `_KumoTabular.__init__`, which would build the MLP head.
        torch.nn.Module.__init__(self)
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.row_embedding = RowEmbedding(
            num_classes=num_classes,
            channels=cell_channels,
            num_layers=num_embedding_layers,
            num_heads=num_embedding_heads,
            group_size=group_size,
            num_frequencies=num_frequencies,
            num_inducing_points=num_inducing_points,
            num_readout_tokens=num_readout_tokens,
            **factory_kwargs,
        )
        if cell_channels * num_readout_tokens != icl_channels:
            self.row_project = Linear(
                cell_channels * num_readout_tokens,
                icl_channels,
                **factory_kwargs,
            )
        else:
            self.row_project = Identity()
        self.icl_block = RetrievalICLBlock(
            num_classes=num_classes,
            channels=icl_channels,
            num_layers=num_icl_layers,
            num_heads=num_icl_heads,
            num_key_value_heads_for_query=num_icl_key_value_heads_for_query,
            **factory_kwargs,
        )


def fold_label_projections(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Convert training label projections to ``Embedding`` weights in place.

    Training replaces each label ``Embedding`` with a one-hot ``Linear`` that
    has a bias. Adding the bias to each column of the transposed weight gives
    the equivalent embedding table.
    """
    for prefix in LABEL_EMBEDDINGS:
        bias = state.pop(f"{prefix}.bias", None)
        if bias is not None:
            state[f"{prefix}.weight"] = (
                state[f"{prefix}.weight"].T.contiguous() + bias
            )
    return state


class KumiTabular(KumoTabular):
    r"""Kumo Tabular with the classification head of TabPFN-3.

    The row encoder, ICL transformer, preprocessing recipe and ensembling
    are those of :class:`~sdm.models.KumoTabular`. The MLP output head is
    replaced by an attention-retrieval head: each query row attends to the
    context rows and averages their one-hot labels. ECOC is removed, so at
    most ``MAX_CLASSES`` (100) classes are supported.

    Args:
        checkpoint: Weights saved by ``train/kumo/tabular/train.py``, either the training
            output or its ``-sdm`` export. ``None`` keeps a random
            initialization.
        size: The model size, one of ``"small"``, ``"medium"``, or
            ``"large"``. Must match the checkpoint.
        device: The device for model parameters.
    """

    supported_target_stypes: ClassVar[frozenset[Stype]] = frozenset(
        {Stype.categorical}
    )

    source: ClassVar[str] = ""
    release_date: ClassVar[str] = ""
    parameter_count: ClassVar[str] = ""
    weights_license: ClassVar[tuple[str, str]] = ("", "")
    metadata: ClassVar[Mapping[str, str]] = {
        "Classification Output": (
            "Class probabilities from an attention-retrieval head; "
            f"at most {MAX_CLASSES} classes, no ECOC"
        ),
        "Missing Values": "Handled natively",
    }

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        size: Literal["small", "medium", "large"] = "small",
        device: torch.device | str | None = None,
    ) -> None:
        # Skip `KumoTabular.__init__`, which builds ECOC and downloads weights.
        ICLModel.__init__(self, task=Task.classification)
        self.size = size

        self.model = _KumiTabular(
            num_classes=MAX_CLASSES,
            device="meta" if checkpoint is not None else device,
            **MODEL_KWARGS[size],
        )
        if checkpoint is not None:
            self.load_checkpoint(checkpoint, device=device)

        self.eval()

    def load_checkpoint(
        self,
        path: str | Path,
        device: torch.device | str | None = None,
    ) -> KumiTabular:
        """Load weights saved by ``train/kumo/tabular/train.py``."""
        device = torch.get_default_device() if device is None else device
        state = torch.load(path, map_location=device, weights_only=True)
        if "model" in state:  # The training output, not its `-sdm` export.
            if state.get("size", self.size) != self.size:
                raise ValueError(
                    f"Checkpoint size {state['size']!r} does not match "
                    f"{self.size!r}"
                )
            state = fold_label_projections(dict(state["model"]))
        self.model.load_state_dict(state, assign=True)
        return self

    def _forward(
        self,
        x_context: TableTensor | None,  # [..., R_context, D]
        y_context: TableTensor | None,  # [..., R_context, 1]
        x_query: TableTensor | None,  # [..., R_query, D]
        x_context_only: TableTensor | None,  # [..., R_context, D_only]
        related_context_tables: RelatedTables[TableTensor] | None,
        related_query_tables: RelatedTables[TableTensor] | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        *,
        categorical_mask: Tensor,
        **kwargs: Any,
    ) -> TableTensor:  # [..., R_query, num_classes]

        if x_query is None and x_context is not None:
            x = x_context.numerical
        elif x_context is None and x_query is not None:
            x = x_query.numerical
        else:
            assert x_context is not None
            assert x_query is not None
            x = torch.cat([x_context.numerical, x_query.numerical], dim=-2)

        classes: Tensor | None
        if y_context is not None and y_context.categorical.size(-1) > 0:
            y = y_context.categorical.code.squeeze(-1)
            classes = y_context.categorical.categories[0]
        else:
            assert cache is not None
            classes = cast("Tensor | None", cache["classes"])
            y = x.new_empty((*x.size()[:-2], 0), dtype=torch.int64)
        if classes is None:
            raise ValueError("Kumi Tabular supports classification only")

        num_classes = len(classes)
        if num_classes > MAX_CLASSES:
            raise ValueError(
                f"Kumi Tabular supports at most {MAX_CLASSES} classes "
                f"(got {num_classes})"
            )

        categorical_mask = categorical_mask.expand(*x.size()[:-2], -1)
        out = self.model(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            cache=cache,
        )[..., :num_classes]

        if cache is not None and cache.is_replaying:
            columns = cast(tuple[str, ...], cache["class_columns"])
        else:
            columns = tuple(str(i) for i in classes.tolist())

        if cache is not None and cache.is_recording:
            cache["class_columns"] = columns

        return TableTensor(
            columns={"numerical": columns},
            numerical=out,
        )
