#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
SVD-Compressed Sequence Attention

Low-rank factorized sequence attention reducing computational complexity via intermediate projection ranks.
"""

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.adapters import UniversalAdapter
from neuralops.core.attention_mask import apply_attention_mask, get_token_valid_mask
from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb
from neuralops.core.base import BaseAttention
from neuralops.core.common import _cfg_get
from neuralops.core.registry import ATTENTION_REGISTRY
from neuralops.core.utils.gqa import repeat_kv

logger = logging.getLogger(__name__)


@ATTENTION_REGISTRY.register(
    "svd_attention",
    supports_causal=True,
    supports_bidirectional=True,
    supports_gqa=True,
)
@ATTENTION_REGISTRY.register(
    "svd_seq",
    is_alias=True,
    supports_causal=True,
    supports_bidirectional=True,
    supports_gqa=True,
)
class SVDLinearAttention(BaseAttention):
    r"""Low-Rank SVD-Compressed Sequence Attention Mechanism.
    Hardened for production use across diverse transformer architectures.
    """

    supports_gqa: bool = True
    supports_causal: bool = True
    supports_bidirectional: bool = True
    supports_rope: bool = True
    is_custom_attention: bool = True
    triton_kernel: str = "low_rank"

    def __init__(
        self,
        config: Any | None = None,
        old_attn: nn.Module | None = None,
        rank: int | None = 64,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        is_decoder: bool | None = None,
        dropout: float | None = 0.1,
        pretrained_attn: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, rank)
        if old_attn is None and pretrained_attn is not None:
            old_attn = pretrained_attn

        self.hidden_size: int = int(
            _cfg_get(
                config,
                "hidden_size",
                kwargs.get(
                    "hidden_size",
                    kwargs.get("embed_dim", kwargs.get("dim", kwargs.get("d_model", 768))),
                ),
            )
        )
        self.num_heads: int = int(
            kwargs.get("num_heads")
            or kwargs.get("num_attention_heads")
            or _cfg_get(
                config,
                "num_attention_heads",
                _cfg_get(config, "num_heads", 12),
            )
        )
        self.head_dim: int = int(
            _cfg_get(
                config,
                "head_dim",
                kwargs.get(
                    "head_dim",
                    self.hidden_size // self.num_heads if self.num_heads > 0 else 64,
                ),
            )
        )

        cfg_kv = _cfg_get(config, "num_key_value_heads", _cfg_get(config, "num_kv_heads", None))
        if cfg_kv is not None:
            self.num_kv_heads = int(cfg_kv)
        elif kwargs.get("num_kv_heads") is not None:
            self.num_kv_heads = int(kwargs["num_kv_heads"])
        else:
            self.num_kv_heads = self.num_heads

        self.num_kv_heads = max(1, min(self.num_kv_heads, self.num_heads))
        self.kv_repeat: int = max(1, self.num_heads // self.num_kv_heads)
        self.kv_head_size: int = self.num_kv_heads * self.head_dim
        self.q_head_size: int = self.num_heads * self.head_dim
        self.all_head_size: int = self.q_head_size

        if rank is None:
            svd_disabled = _cfg_get(config, "svd_disabled", False)
            if svd_disabled or ("rank" in kwargs and kwargs["rank"] is None):
                self.rank: int | None = None
            else:
                cfg_r = _cfg_get(config, "svd_rank", _cfg_get(config, "rank", None))
                self.rank = int(cfg_r) if cfg_r is not None else None
        else:
            self.rank = int(rank)
        self.lora_rank: int = int(lora_rank if lora_rank is not None else 16)
        self.lora_alpha: float = lora_alpha

        if is_decoder is not None:
            self.is_decoder = bool(is_decoder)
        else:
            self.is_decoder = (
                bool(_cfg_get(config, "is_decoder", False))
                or bool(_cfg_get(config, "is_causal", False))
                or bool(kwargs.get("is_causal", False))
                or any(
                    str(_cfg_get(config, "model_type", "")).lower().startswith(p)
                    for p in (
                        "gpt",
                        "qwen",
                        "llama",
                        "mistral",
                        "gemma",
                        "phi",
                        "opt",
                        "bloom",
                        "falcon",
                        "olmo",
                        "mpt",
                        "stablelm",
                    )
                )
                or (old_attn is not None and hasattr(old_attn, "c_attn"))
            )

        self.is_nested_encoder: bool = False

        self.query = LoRALinear(
            self.hidden_size,
            self.q_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        self.key = LoRALinear(
            self.hidden_size,
            self.kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        self.value = LoRALinear(
            self.hidden_size,
            self.kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        self.out_proj = LoRALinear(
            self.q_head_size,
            self.hidden_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        with torch.no_grad():
            for proj in (self.query, self.key, self.value, self.out_proj):
                if getattr(proj, "bias", None) is not None:
                    proj.bias.zero_()

        dropout_val: float = dropout if dropout is not None else getattr(config, "dropout", 0.1)
        self.dropout: nn.Dropout = nn.Dropout(dropout_val)
        self._last_u_r: torch.Tensor | None = None

        init_rank = max(1, self.rank or 64)
        self.register_buffer("svd_proj", torch.eye(self.hidden_size, init_rank), persistent=True)
        self._svd_proj_ready: bool = False
        self.triton_kwargs = {}

        if old_attn is not None:
            self.copy_weights(old_attn)

    @property
    def q_proj(self) -> LoRALinear:
        return self.query

    @property
    def k_proj(self) -> LoRALinear:
        return self.key

    @property
    def v_proj(self) -> LoRALinear:
        return self.value

    @property
    def q_lin(self) -> LoRALinear:
        return self.query

    @property
    def k_lin(self) -> LoRALinear:
        return self.key

    @property
    def v_lin(self) -> LoRALinear:
        return self.value

    def copy_weights(self, old_attn: nn.Module) -> None:
        """Robust weight copying from DistilBERT, RoBERTa nested, GPT-2 Conv1D, or Qwen/LLaMA."""
        with torch.no_grad():
            w_q, b_q = None, None
            w_k, b_k = None, None
            w_v, b_v = None, None
            w_o, b_o = None, None

            src_cls_name = getattr(old_attn, "__class__", type(old_attn)).__name__
            if src_cls_name in ("BertSelfAttention", "RobertaSelfAttention") or (
                hasattr(old_attn, "query") and not hasattr(old_attn, "dense") and not hasattr(old_attn, "out_proj")
            ):
                self.is_nested_encoder = True

            if hasattr(old_attn, "self") and hasattr(old_attn, "output"):
                self.is_nested_encoder = True
                src = old_attn
                while hasattr(src, "self") and not any(
                    hasattr(src, attr) for attr in ["query", "key", "value", "q_proj", "k_proj", "v_proj"]
                ):
                    src = src.self
                if hasattr(old_attn.output, "dense"):
                    w_o = old_attn.output.dense.weight
                    b_o = old_attn.output.dense.bias
            else:
                src = old_attn

            if hasattr(src, "c_attn") and hasattr(src, "c_proj"):
                c_attn_w = src.c_attn.weight.detach()
                c_attn_b = src.c_attn.bias.detach() if src.c_attn.bias is not None else None
                p_cls = getattr(src.c_attn, "__class__", type(src.c_attn)).__name__
                if (
                    ("Conv1D" in p_cls)
                    or hasattr(src.c_attn, "nf")
                    or (c_attn_w.shape[0] == self.hidden_size and c_attn_w.shape[1] != self.hidden_size)
                ):
                    c_attn_w = c_attn_w.t().contiguous()

                q_dim = self.q_head_size
                k_dim = self.kv_head_size
                v_dim = self.kv_head_size

                w_q = c_attn_w[:q_dim, :]
                w_k = c_attn_w[q_dim : q_dim + k_dim, :]
                w_v = c_attn_w[q_dim + k_dim : q_dim + k_dim + v_dim, :]

                if c_attn_b is not None:
                    b_q = c_attn_b[:q_dim]
                    b_k = c_attn_b[q_dim : q_dim + k_dim]
                    b_v = c_attn_b[q_dim + k_dim : q_dim + k_dim + v_dim]

                out_w = src.c_proj.weight.detach()
                p_proj_cls = getattr(src.c_proj, "__class__", type(src.c_proj)).__name__
                if (
                    ("Conv1D" in p_proj_cls)
                    or hasattr(src.c_proj, "nf")
                    or (out_w.shape[0] == self.hidden_size and out_w.shape[1] != self.hidden_size)
                ):
                    out_w = out_w.t().contiguous()
                w_o = out_w
                b_o = src.c_proj.bias.detach() if src.c_proj.bias is not None else None

            elif hasattr(src, "query") and hasattr(src, "key") and hasattr(src, "value"):
                w_q = src.query.weight.detach()
                b_q = src.query.bias.detach() if src.query.bias is not None else None
                w_k = src.key.weight.detach()
                b_k = src.key.bias.detach() if src.key.bias is not None else None
                w_v = src.value.weight.detach()
                b_v = src.value.bias.detach() if src.value.bias is not None else None

                if w_o is None:
                    for attr in ("dense", "out_proj", "o_proj"):
                        if hasattr(src, attr):
                            proj = getattr(src, attr)
                            w_o = proj.weight.detach()
                            b_o = proj.bias.detach() if proj.bias is not None else None
                            break

            elif hasattr(src, "q_proj") and hasattr(src, "k_proj") and hasattr(src, "v_proj"):
                w_q = src.q_proj.weight.detach()
                b_q = src.q_proj.bias.detach() if src.q_proj.bias is not None else None
                w_k = src.k_proj.weight.detach()
                b_k = src.k_proj.bias.detach() if src.k_proj.bias is not None else None
                w_v = src.v_proj.weight.detach()
                b_v = src.v_proj.bias.detach() if src.v_proj.bias is not None else None
                if hasattr(src, "o_proj"):
                    w_o = src.o_proj.weight.detach()
                    b_o = src.o_proj.bias.detach() if src.o_proj.bias is not None else None

            elif hasattr(src, "q_lin") and hasattr(src, "k_lin") and hasattr(src, "v_lin"):
                w_q = src.q_lin.weight.detach()
                b_q = src.q_lin.bias.detach() if src.q_lin.bias is not None else None
                w_k = src.k_lin.weight.detach()
                b_k = src.k_lin.bias.detach() if src.k_lin.bias is not None else None
                w_v = src.v_lin.weight.detach()
                b_v = src.v_lin.bias.detach() if src.v_lin.bias is not None else None
                if hasattr(src, "out_lin"):
                    w_o = src.out_lin.weight.detach()
                    b_o = src.out_lin.bias.detach() if src.out_lin.bias is not None else None

            if w_q is None or w_k is None or w_v is None:
                try:
                    w_q, b_q = UniversalAdapter.get_weight_bias(old_attn, "q")
                    w_k, b_k = UniversalAdapter.get_weight_bias(old_attn, "k")
                    w_v, b_v = UniversalAdapter.get_weight_bias(old_attn, "v")
                    if w_o is None:
                        w_o, b_o = UniversalAdapter.get_weight_bias(old_attn, "o")
                except Exception as e:
                    logger.debug("UniversalAdapter fallback failed: %s", e)

            missing = []
            if w_q is None:
                missing.append("query/q_proj")
            if w_k is None:
                missing.append("key/k_proj")
            if w_v is None:
                missing.append("value/v_proj")
            if missing:
                raise RuntimeError(
                    f"SVD-Compressed Sequence Attention: cannot extract "
                    f"{missing} from {old_attn.__class__.__name__}. "
                    f"Aborting to avoid silent corruption."
                )

            for name, w in [("w_q", w_q), ("w_k", w_k), ("w_v", w_v)]:
                if w is None:
                    continue
                if torch.norm(w.float(), p="fro").item() < 1e-4:
                    raise RuntimeError(
                        f"SVD-Sequence: {name} weight has near-zero Frobenius norm. This will destroy the model."
                    )

            if w_q.shape == self.query.weight.shape:
                self.query.weight.copy_(w_q)
            else:
                self.query.weight.data[
                    : min(self.q_head_size, w_q.shape[0]),
                    : min(self.hidden_size, w_q.shape[1]),
                ].copy_(
                    w_q[
                        : min(self.q_head_size, w_q.shape[0]),
                        : min(self.hidden_size, w_q.shape[1]),
                    ]
                )
            if b_q is not None and self.query.bias is not None:
                self.query.bias.data[: min(len(self.query.bias), len(b_q))].copy_(
                    b_q[: min(len(self.query.bias), len(b_q))]
                )
            elif self.query.bias is not None:
                self.query.bias.data.zero_()

            def _copy_kv(target_proj, w, b):
                if w.shape[0] == self.kv_head_size:
                    target_proj.weight.copy_(w)
                    if target_proj.bias is not None:
                        if b is not None:
                            target_proj.bias.copy_(b)
                        else:
                            target_proj.bias.zero_()
                elif w.shape[0] > self.kv_head_size and w.shape[0] % self.kv_head_size == 0:
                    rep = w.shape[0] // self.kv_head_size
                    w_grouped = w.view(self.num_kv_heads, rep, self.head_dim, -1)[:, 0].reshape(self.kv_head_size, -1)
                    target_proj.weight.copy_(w_grouped)
                    if target_proj.bias is not None:
                        if b is not None:
                            b_grouped = b.view(self.num_kv_heads, rep, self.head_dim)[:, 0].reshape(-1)
                            target_proj.bias.copy_(b_grouped)
                        else:
                            target_proj.bias.zero_()
                elif w.shape[0] < self.kv_head_size and self.kv_head_size % w.shape[0] == 0:
                    rep = self.kv_head_size // w.shape[0]
                    src_heads = max(1, w.shape[0] // self.head_dim)
                    if src_heads * self.head_dim == w.shape[0]:
                        w_rep = (
                            w.view(src_heads, self.head_dim, -1)
                            .repeat_interleave(rep, dim=0)
                            .reshape(self.kv_head_size, -1)
                        )
                        target_proj.weight.copy_(w_rep)
                        if target_proj.bias is not None:
                            if b is not None:
                                b_rep = b.view(src_heads, self.head_dim).repeat_interleave(rep, dim=0).reshape(-1)
                                target_proj.bias.copy_(b_rep)
                            else:
                                target_proj.bias.zero_()
                    else:
                        target_proj.weight.copy_(w.repeat(rep, 1))
                        if target_proj.bias is not None:
                            if b is not None:
                                target_proj.bias.copy_(b.repeat(rep))
                            else:
                                target_proj.bias.zero_()
                else:
                    target_proj.weight.data[
                        : min(self.kv_head_size, w.shape[0]),
                        : min(self.hidden_size, w.shape[1]),
                    ].copy_(
                        w[
                            : min(self.kv_head_size, w.shape[0]),
                            : min(self.hidden_size, w.shape[1]),
                        ]
                    )
                    if target_proj.bias is not None:
                        if b is not None:
                            target_proj.bias.data[: min(len(target_proj.bias), len(b))].copy_(
                                b[: min(len(target_proj.bias), len(b))]
                            )
                        else:
                            target_proj.bias.data.zero_()

            _copy_kv(self.key, w_k, b_k)
            _copy_kv(self.value, w_v, b_v)

            if w_o is not None:
                if torch.norm(w_o.float(), p="fro").item() < 1e-4:
                    logger.warning("out_proj weight has near-zero Frobenius norm — skipping copy")
                else:
                    if w_o.shape == self.out_proj.weight.shape:
                        self.out_proj.weight.copy_(w_o)
                    else:
                        r = min(self.out_proj.weight.shape[0], w_o.shape[0])
                        c = min(self.out_proj.weight.shape[1], w_o.shape[1])
                        self.out_proj.weight.data[:r, :c].copy_(w_o[:r, :c])
                    if self.out_proj.bias is not None:
                        if b_o is not None:
                            mn = min(len(self.out_proj.bias), len(b_o))
                            self.out_proj.bias.data[:mn].copy_(b_o[:mn])
                        else:
                            self.out_proj.bias.data.zero_()

            self._compute_svd_proj_from_key()

    def _compute_svd_proj_from_key(self) -> None:
        """Compute right singular subspace projection from current key weights."""
        try:
            with torch.no_grad():
                wk = self.key.weight.float()
                try:
                    _, _, Vh = torch.linalg.svd(wk, full_matrices=False)
                except Exception:
                    _, _, Vh = torch.linalg.svd(wk.cpu(), full_matrices=False)
                    Vh = Vh.to(device=wk.device)
                r = min(self.rank or 64, Vh.shape[0], self.hidden_size, self.svd_proj.shape[1])
                proj = Vh[:r, :].T.to(device=self.svd_proj.device, dtype=self.svd_proj.dtype)
                self.svd_proj.zero_()
                self.svd_proj[:, :r].copy_(proj)
                self._svd_proj_ready = True
                logger.info(
                    "SVD projection computed from W_K: shape=%s, rank=%d",
                    self.svd_proj.shape,
                    r,
                )
        except Exception as e:
            logger.warning(
                "SVD projection computation failed: %s — falling back to identity",
                e,
            )
            self._svd_proj_ready = False

    def _reshape_head_mask(self, head_mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        hm = head_mask.to(device=device, dtype=dtype)
        if hm.dim() == 1:
            return hm.view(1, -1, 1, 1)
        if hm.dim() == 2:
            return hm.unsqueeze(1).unsqueeze(-1)
        if hm.dim() == 3:
            return hm.unsqueeze(-1)
        return hm

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
        return_dict: bool | None = True,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype
        is_cross = encoder_hidden_states is not None
        kv_input = encoder_hidden_states if is_cross else hidden_states
        kv_len = kv_input.shape[1]

        Q = (
            self.query(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        K = self.key(kv_input).view(batch_size, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        V = self.value(kv_input).view(batch_size, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        if position_embeddings is None:
            position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is not None and not is_cross:
            cos, sin = position_embeddings
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        if self.num_kv_heads < self.num_heads:
            K = repeat_kv(K, self.kv_repeat)
            V = repeat_kv(V, self.kv_repeat)

        eff_mask = encoder_attention_mask if is_cross else attention_mask
        is_causal = self.is_decoder and not is_cross
        scale = 1.0 / math.sqrt(max(int(self.head_dim), 1))

        use_full_attention = (
            self.rank is None
            or kv_len <= (self.rank or 0) + 8
            or (is_causal and seq_len != kv_len)
            or bool(output_attentions)
        )

        if use_full_attention:
            _use_sdpa = head_mask is None and not output_attentions and (eff_mask is None or not is_causal)

            if _use_sdpa:
                try:
                    _attn_mask = None
                    if eff_mask is not None and eff_mask.dim() == 2:
                        _attn_mask = eff_mask.bool().view(eff_mask.shape[0], 1, 1, eff_mask.shape[1])
                    elif eff_mask is not None and eff_mask.dim() == 4:
                        _attn_mask = eff_mask.bool() if eff_mask.dtype == torch.bool else eff_mask.to(dtype=Q.dtype)

                    context = torch.nn.functional.scaled_dot_product_attention(
                        Q,
                        K,
                        V,
                        attn_mask=_attn_mask,
                        is_causal=is_causal if _attn_mask is None else False,
                        dropout_p=self.dropout.p if self.training else 0.0,
                    ).to(dtype)
                    probs = None
                except Exception as e:
                    logger.debug("SDPA failed: %s, falling back", e)
                    _use_sdpa = False

            if not _use_sdpa:
                scores = torch.matmul(Q.float(), K.float().transpose(-2, -1).contiguous()) * scale
                if is_causal and seq_len > 1:
                    causal_mask = (
                        torch.triu(
                            torch.full(
                                (seq_len, kv_len),
                                float("-inf"),
                                device=device,
                                dtype=torch.float32,
                            ),
                            diagonal=1 + (kv_len - seq_len),
                        )
                        .unsqueeze(0)
                        .unsqueeze(0)
                    )
                    scores = scores + causal_mask
                if eff_mask is not None:
                    scores = apply_attention_mask(scores, eff_mask)
                scores = torch.nan_to_num(scores, nan=-1e4, posinf=1e4, neginf=-1e4)
                probs = F.softmax(scores, dim=-1)
                probs = self.dropout(probs)
                if head_mask is not None:
                    probs = probs * self._reshape_head_mask(head_mask, probs.dtype, device)
                context = torch.matmul(probs, V.float()).to(dtype)

            if attention_mask is not None:
                q_valid_mask = get_token_valid_mask(
                    attention_mask,
                    batch_size,
                    seq_len,
                    device,
                )
                if q_valid_mask is not None and not q_valid_mask.all():
                    context = context * q_valid_mask.unsqueeze(1).unsqueeze(-1).to(dtype)
            attn_ret = probs.to(dtype) if output_attentions else None
        else:
            if not self._svd_proj_ready:
                self._compute_svd_proj_from_key()

            with torch.no_grad():
                proj = self.svd_proj.to(device=device, dtype=torch.float32)
                actual_r = proj.shape[1]
                seq_scores = torch.matmul(kv_input.float(), proj)
                try:
                    U_r, _ = torch.linalg.qr(seq_scores, mode="reduced")
                except Exception:
                    U_r, _ = torch.linalg.qr(seq_scores.cpu(), mode="reduced")
                    U_r = U_r.to(device=device)
                self._last_u_r = U_r.to(dtype).detach()

            k_valid_mask = None
            if eff_mask is not None:
                k_valid_mask = get_token_valid_mask(eff_mask, batch_size, kv_len, device)

            if is_causal:
                chunk_size = max(16, min(actual_r, 64))
                num_chunks = (kv_len + chunk_size - 1) // chunk_size
                m_per_chunk = max(2, min(8, actual_r // max(1, num_chunks - 1)))
                proj_sub = proj[:, :m_per_chunk]
                proj_scale = 1.0 / math.sqrt(max(1, proj_sub.shape[0]))

                Q_f = Q.float()
                K_f = K.float()
                V_f = V.float()

                prefix_k: list[torch.Tensor] = []
                prefix_v: list[torch.Tensor] = []
                prefix_bias: list[torch.Tensor] = []
                out_chunks: list[torch.Tensor] = []

                for c in range(num_chunks):
                    start = c * chunk_size
                    end = min(start + chunk_size, kv_len)
                    Lc = end - start

                    qc = Q_f[:, :, start:end, :]
                    kc = K_f[:, :, start:end, :]
                    vc = V_f[:, :, start:end, :]
                    km_c = k_valid_mask[:, start:end] if k_valid_mask is not None else None

                    if c > 0:
                        k_cat = torch.cat(prefix_k + [kc], dim=2)
                        v_cat = torch.cat(prefix_v + [vc], dim=2)
                        scores_c = torch.matmul(qc, k_cat.transpose(-2, -1).contiguous()) * scale
                        p_bias = torch.cat(prefix_bias, dim=-1)
                        M_p = p_bias.shape[-1]
                        scores_c[:, :, :, :M_p] = scores_c[:, :, :, :M_p] + p_bias.unsqueeze(1).unsqueeze(2)
                    else:
                        v_cat = vc
                        scores_c = torch.matmul(qc, kc.transpose(-2, -1).contiguous()) * scale
                        M_p = 0

                    if Lc > 1:
                        causal_intra = torch.triu(
                            torch.full((Lc, Lc), float("-inf"), device=device, dtype=torch.float32),
                            diagonal=1,
                        )
                        scores_c[:, :, :, M_p:] = scores_c[:, :, :, M_p:] + causal_intra.unsqueeze(0).unsqueeze(0)

                    if km_c is not None:
                        pad_intra = torch.zeros((batch_size, Lc), device=device, dtype=torch.float32)
                        pad_intra = pad_intra.masked_fill(~km_c, -1e4)
                        scores_c[:, :, :, M_p:] = scores_c[:, :, :, M_p:] + pad_intra.unsqueeze(1).unsqueeze(2)

                    scores_c = torch.nan_to_num(scores_c, nan=-1e4, posinf=1e4, neginf=-1e4)
                    probs_c = F.softmax(scores_c, dim=-1)
                    probs_c = self.dropout(probs_c)
                    if head_mask is not None:
                        probs_c = probs_c * self._reshape_head_mask(head_mask, probs_c.dtype, device)
                    out_chunks.append(torch.matmul(probs_c, v_cat))

                    if c < num_chunks - 1:
                        xc = kv_input[:, start:end, :].float()
                        logits_p = torch.matmul(xc, proj_sub) * proj_scale
                        if km_c is not None:
                            neg_inf_p = -65500.0 if logits_p.dtype == torch.float16 else -1e4
                            logits_p = logits_p.masked_fill(~km_c.unsqueeze(-1), neg_inf_p).clamp(
                                min=-65500.0, max=65500.0
                            )
                            w_p = F.softmax(logits_p, dim=1) * km_c.unsqueeze(-1).float()
                            cnt_p = km_c.float().sum(dim=1, keepdim=True)
                            has_valid_p = km_c.any(dim=1, keepdim=True)
                            bias_p = torch.where(
                                has_valid_p,
                                torch.log((cnt_p / float(m_per_chunk)).clamp(min=1.0)),
                                torch.full_like(cnt_p, -1e4),
                            ).expand(-1, m_per_chunk)
                        else:
                            w_p = F.softmax(logits_p, dim=1)
                            bias_p = torch.full(
                                (batch_size, m_per_chunk),
                                math.log(max(1.0, float(Lc) / float(m_per_chunk))),
                                device=device,
                                dtype=torch.float32,
                            )

                        w_p_t = w_p.unsqueeze(1).transpose(-2, -1).contiguous()
                        prefix_k.append(torch.matmul(w_p_t, kc))
                        prefix_v.append(torch.matmul(w_p_t, vc))
                        prefix_bias.append(bias_p)

                context = torch.cat(out_chunks, dim=2).to(dtype)
            else:
                m_total = max(1, min(actual_r, kv_len))
                proj_sub = proj[:, :m_total]
                proj_scale = 1.0 / math.sqrt(max(1, proj_sub.shape[0]))
                logits_s = torch.matmul(kv_input.float(), proj_sub) * proj_scale

                if k_valid_mask is not None:
                    neg_inf_s = -65500.0 if logits_s.dtype == torch.float16 else -1e4
                    logits_s = logits_s.masked_fill(~k_valid_mask.unsqueeze(-1), neg_inf_s).clamp(
                        min=-65500.0, max=65500.0
                    )
                    w_s = F.softmax(logits_s, dim=1) * k_valid_mask.unsqueeze(-1).float()
                    cnt_s = k_valid_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    has_valid = k_valid_mask.any(dim=1, keepdim=True)
                    log_bias = torch.where(
                        has_valid,
                        torch.log((cnt_s / float(m_total)).clamp(min=1.0)),
                        torch.full_like(cnt_s, -1e4),
                    ).expand(-1, m_total)
                else:
                    w_s = F.softmax(logits_s, dim=1)
                    log_bias = torch.full(
                        (batch_size, m_total),
                        math.log(max(1.0, float(kv_len) / float(m_total))),
                        device=device,
                        dtype=torch.float32,
                    )

                w_s_t = w_s.unsqueeze(1).transpose(-2, -1).contiguous()
                K_proj = torch.matmul(w_s_t, K.float())
                V_proj = torch.matmul(w_s_t, V.float())

                scores = torch.matmul(Q.float(), K_proj.transpose(-2, -1).contiguous()) * scale
                scores = scores + log_bias.unsqueeze(1).unsqueeze(2)
                scores = torch.nan_to_num(scores, nan=-1e4, posinf=1e4, neginf=-1e4)
                probs = F.softmax(scores, dim=-1)
                probs = self.dropout(probs)

                if head_mask is not None:
                    probs = probs * self._reshape_head_mask(head_mask, probs.dtype, device)

                context = torch.matmul(probs, V_proj).to(dtype)

            if attention_mask is not None:
                q_valid_mask = get_token_valid_mask(
                    attention_mask,
                    batch_size,
                    seq_len,
                    device,
                )
                if q_valid_mask is not None and not q_valid_mask.all():
                    context = context * q_valid_mask.unsqueeze(1).unsqueeze(-1).to(dtype)
            attn_ret = None

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.all_head_size)
        context = torch.nan_to_num(context, nan=0.0, posinf=1e4, neginf=-1e4)

        if self.is_nested_encoder:
            out = context
        else:
            out = self.out_proj(context)

        if out.shape[-1] != hidden_states.shape[-1]:
            if out.shape[-1] < hidden_states.shape[-1]:
                out = F.pad(out, (0, hidden_states.shape[-1] - out.shape[-1]))
            else:
                out = out[..., : hidden_states.shape[-1]]

        return (out, attn_ret)

    def get_ortho_loss(self) -> torch.Tensor:
        """
        Orthogonality diagnostic for the QR basis.
        Returns a scalar (no gradient). Use only for logging.
        """
        device = self.query.weight.device
        if self._last_u_r is None:
            return torch.tensor(0.0, device=device)
        U = self._last_u_r
        r = U.size(-1)
        gram = torch.matmul(U.transpose(-2, -1).float(), U.float())
        I = torch.eye(r, device=U.device, dtype=torch.float32)
        loss = (gram - I.unsqueeze(0)).abs().mean()
        return loss.detach()


LowRankSVDSequenceAttention = SVDLinearAttention


def inject_svd_linear_attention(
    layer: Any = None,
    model: Any = None,
    model_config: Any = None,
    comp_config: Any = None,
    layer_idx: int = 0,
    total_layers: int = 12,
    old_attn: nn.Module | None = None,
    **kwargs: Any,
):
    target = layer if layer is not None else model
    if target is None:
        target = kwargs.get("model", kwargs.get("layer"))
    if target is None:
        return None

    cfg = model_config if model_config is not None else getattr(target, "config", None)

    layer_list = None
    if hasattr(target, "distilbert") and hasattr(target.distilbert, "transformer"):
        layer_list = target.distilbert.transformer.layer
    elif hasattr(target, "roberta") and hasattr(target.roberta, "encoder"):
        layer_list = target.roberta.encoder.layer
    elif hasattr(target, "transformer") and hasattr(target.transformer, "h"):
        layer_list = target.transformer.h
    elif hasattr(target, "h") and isinstance(target.h, (torch.nn.ModuleList, list)):
        layer_list = target.h
    elif hasattr(target, "model") and hasattr(target.model, "layers"):
        layer_list = target.model.layers
    elif hasattr(target, "encoder") and hasattr(target.encoder, "layer"):
        layer_list = target.encoder.layer
    elif hasattr(target, "bert") and hasattr(target.bert, "encoder") and hasattr(target.bert.encoder, "layer"):
        layer_list = target.bert.encoder.layer
    elif hasattr(target, "layers") and isinstance(target.layers, (torch.nn.ModuleList, list)):
        layer_list = target.layers

    if layer_list is not None:
        num_injected = 0
        tot = len(layer_list)
        for idx, lyr in enumerate(layer_list):
            res = inject_svd_linear_attention(
                layer=lyr,
                model_config=cfg,
                comp_config=(comp_config if "comp_config" in locals() or "comp_config" in kwargs else None),
                layer_idx=idx,
                total_layers=tot,
                **kwargs,
            )
            if res is not None:
                num_injected += 1
        return target if num_injected > 0 else None

    layer = target

    if old_attn is None and layer is not None:
        old_attn = getattr(
            layer,
            "attention",
            getattr(layer, "attn", getattr(layer, "self_attn", None)),
        )
        if old_attn is None and hasattr(layer, "self"):
            old_attn = layer
    if old_attn is None:
        return None

    config = cfg
    if config is None and hasattr(layer, "config"):
        config = layer.config
    if config is None and hasattr(old_attn, "config"):
        config = old_attn.config

    rank = kwargs.pop("rank", None)
    lora_rank = kwargs.pop("lora_rank", None)
    r = rank if rank is not None else _cfg_get(comp_config, "rank", _cfg_get(comp_config, "svd_rank", 64))
    lr = lora_rank if lora_rank is not None else _cfg_get(comp_config, "lora_rank", 16)
    dropout = _cfg_get(comp_config, "dropout", 0.1)

    try:
        new_attn = SVDLinearAttention(
            config=config,
            old_attn=old_attn,
            lora_rank=lr,
            rank=r,
            dropout=dropout,
            **kwargs,
        )
    except Exception as e:
        logger.warning(f"Failed to instantiate SVDLinearAttention: {e}")
        return None

    if hasattr(layer, "attention"):
        if hasattr(layer.attention, "self"):
            layer.attention.self = new_attn
        else:
            layer.attention = new_attn
    elif hasattr(layer, "attn"):
        layer.attn = new_attn
    elif hasattr(layer, "self_attn"):
        layer.self_attn = new_attn
    elif hasattr(layer, "self"):
        layer.self = new_attn
    return new_attn


inject_svd_attention = inject_svd_linear_attention
SVDAttention = SVDLinearAttention
