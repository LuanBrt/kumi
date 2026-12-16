r"""Attention-retrieval classification head in the style of TabPFN-3.

TabPFN-3 (https://arxiv.org/abs/2605.13986, Section 2.2) replaces the
fixed-width MLP output head with a decoder that retrieves labels: the final
embeddings of the context rows act as keys, their one-hot labels act as
values, and the final embeddings of the query rows act as queries.

.. math::

    p_m = \frac{1}{H} \sum_{h=1}^{H} \sum_{n=1}^{N}
          \alpha^{(h)}_{m,n} \, y_n,
    \qquad
    \alpha^{(h)}_{m,n} = \operatorname{softmax}_n
          \left( q^{(h)}_m \cdot k^{(h)}_n / \sqrt{d_h} \right)

The queries are first scaled by QASSMax, as in the released TabPFN-3
classifier. The head returns logits, ``log(clip(p))``, and its weights do not
depend on the number of classes.
"""

from typing import Any, cast

import torch
import torch.nn.functional as F
from sdm.cache import Cache, KVCacheEntry
from sdm.nn import SDPA
from sdm.nn.scaling import QASSMax
from torch import Tensor
from torch.nn import Linear

#: Cache key under which a fit records the projected keys and one-hot values.
CACHE_KEY = "icl_block.head"

#: Floor of the probabilities, as in TabPFN-3: `log(max(p, MIN_PROB) + OFFSET)`.
MIN_PROB = 1e-5
OFFSET = 3e-5


class RetrievalHead(torch.nn.Module):
    """Predict class logits by attending to labeled context rows.

    Args:
        channels: Width of the row embeddings.
        num_classes: Number of output classes. Must not exceed
            ``head_channels``, since the one-hot values are padded to the
            head width to share the fused attention kernels.
        num_heads: Number of attention heads, averaged at the output.
        head_channels: Channels per attention head.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        num_classes: int,
        num_heads: int = 6,
        head_channels: int = 128,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_classes > head_channels:
            raise ValueError(
                f"`num_classes` ({num_classes}) must not exceed "
                f"`head_channels` ({head_channels})"
            )
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.head_channels = head_channels

        self.query = Linear(
            channels, num_heads * head_channels, **factory_kwargs
        )
        self.key = Linear(
            channels, num_heads * head_channels, **factory_kwargs
        )
        self.attn = SDPA(
            num_query_heads=num_heads,
            query_scaling=QASSMax(
                channels=head_channels, num_heads=num_heads, **factory_kwargs
            ),
        )

    def forward(
        self,
        x_query: Tensor,  # [..., Q, D]
        x_context: Tensor | None,  # [..., R_train, D]
        y: Tensor,  # [..., R_train]
        *,
        seqused_context: Tensor | None = None,  # [...], int32
        cache: Cache | None = None,
    ) -> Tensor:  # [..., Q, num_classes]
        """Return class logits for the query rows.

        Args:
            x_query: Final (normalized) embeddings of the query rows.
            x_context: Final (normalized) embeddings of the context rows.
                Ignored when ``cache`` is replaying.
            y: Integer context labels in ``[0, num_classes)``.
            seqused_context: Valid context lengths when ``y`` and
                ``x_context`` are padded.
            cache: Records keys and values on fit and replays them on
                predict.
        """
        H, C = self.num_heads, self.head_channels

        if cache is not None and cache.is_replaying:
            entry = cast(KVCacheEntry, cache[CACHE_KEY])
            key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        else:
            assert x_context is not None
            key = self.key(x_context).unflatten(-1, (H, C))
            # Padding the one-hot labels to `C` channels keeps the value width
            # equal to the key width, which every attention backend accepts.
            value = F.one_hot(y.long(), C).unsqueeze(-2).to(key.dtype)
            if cache is not None and cache.is_recording:
                # The rows of the table (-2) are dimension -3 of `[..., R, H, C]`.
                cache._record(
                    CACHE_KEY,
                    KVCacheEntry(key=key, value=value),
                    dims={-2: -3},
                )

        query = self.query(x_query).unflatten(-1, (H, C))
        out = self.attn(
            query,
            key,
            value.expand(*value.shape[:-2], H, C),
            seqused_key_value=seqused_context,
        )  # [..., Q, H, C]
        prob = out.float().mean(dim=-2)[..., : self.num_classes]
        return (prob.clamp_min(MIN_PROB) + OFFSET).log()
