#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Native Sparse Attention (NSA)

Native sparse attention combining sliding-window local context with fine-grained dynamic token selection.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb

logger = logging.getLogger(__name__)

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.amp_utils import maybe_half
from neuralops.core.attention_mask import get_token_valid_mask
from neuralops.core.base import BaseAttention
from neuralops.core.registry import ATTENTION_REGISTRY
from neuralops.core.utils.gqa import repeat_kv


class DSAConfig:
    """Configuration for Dynamic Sparse Attention (DSA) Learned Block Routing."""

    def __init__(
        self,
        block_size: int = 64,
        top_k: int = 8,
        router_hidden: int = 64,
        **kwargs: Any,
    ) -> None:
        self.block_size = block_size
        self.top_k = top_k
        self.router_hidden = router_hidden
        for k, v in kwargs.items():
            setattr(self, k, v)


class LearnedBlockRouter(nn.Module):
    """Learned Block-Sparse Router for DSA."""

    def __init__(self, d: int, num_blocks: int, router_hidden: int = 64) -> None:
        super().__init__()
        self.d = int(d)
        self.num_blocks = max(1, int(num_blocks))
        self.router_hidden = int(router_hidden)
        self.router = nn.Sequential(
            nn.Linear(self.d, self.router_hidden),
            nn.GELU(),
            nn.Linear(self.router_hidden, self.num_blocks),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.router:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        q: torch.Tensor,
        top_k: int | None = None,
        num_blocks: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route query representation to top-k key/value blocks.

        Args:
            q: Query tensor of shape [B, L, d] (or [B, d]).
            top_k: Number of blocks to select.
            num_blocks: Optional dynamic block count.

        Returns:
            block_logits: Tensor of shape [B, num_blocks]
            selected_blocks: Top-k selected block indices of shape [B, top_k]
        """
        if q.ndim == 3:
            q_rep = q.mean(dim=1)
        elif q.ndim == 2:
            q_rep = q
        elif q.ndim == 4:
            q_rep = q.mean(dim=(1, 2))
        else:
            q_rep = q.reshape(-1, q.shape[-1])

        # Guard contiguity and numerical hygiene against cuBLAS Tensor Op crashes
        q_rep = q_rep.contiguous()
        q_rep = torch.nan_to_num(q_rep, nan=0.0, posinf=1.0, neginf=-1.0)

        # Validate in_features vs representation dimension
        first_linear = self.router[0]
        in_dim = getattr(first_linear, "in_features", self.d)
        if q_rep.shape[-1] != in_dim:
            if q_rep.shape[-1] > in_dim:
                q_rep = q_rep[..., :in_dim]
            else:
                q_rep = F.pad(q_rep, (0, in_dim - q_rep.shape[-1]))
            q_rep = q_rep.contiguous()

        # Ensure device and dtype consistency
        target_device = first_linear.weight.device
        target_dtype = first_linear.weight.dtype
        if q_rep.device != target_device or q_rep.dtype != target_dtype:
            q_rep = q_rep.to(device=target_device, dtype=target_dtype)

        # Execute router with cuBLAS protection and FP32 fallback
        try:
            h = q_rep
            for layer in self.router:
                if isinstance(layer, nn.Linear):
                    h = h.contiguous()
                    if h.device != layer.weight.device or h.dtype != layer.weight.dtype:
                        h = h.to(device=layer.weight.device, dtype=layer.weight.dtype)
                h = layer(h)
                if isinstance(layer, nn.Linear):
                    h = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0)
            block_logits = h
        except (RuntimeError, Exception) as exc:
            logger.warning("LearnedBlockRouter cuBLAS/forward error: %s. Falling back to FP32 calculation.", exc)
            with torch.no_grad():
                h_fp32 = q_rep.float().contiguous()
                for layer in self.router:
                    if isinstance(layer, nn.Linear):
                        w = layer.weight.float()
                        b = layer.bias.float() if layer.bias is not None else None
                        h_fp32 = F.linear(h_fp32, w, b)
                    elif isinstance(layer, nn.GELU):
                        h_fp32 = F.gelu(h_fp32)
                    else:
                        h_fp32 = layer(h_fp32)
                    h_fp32 = torch.nan_to_num(h_fp32, nan=0.0)
                block_logits = h_fp32.to(dtype=target_dtype)

        eff_num_blocks = num_blocks if num_blocks is not None else self.num_blocks
        if block_logits.shape[-1] > eff_num_blocks:
            block_logits = block_logits[..., :eff_num_blocks]
        elif block_logits.shape[-1] < eff_num_blocks:
            pad_size = eff_num_blocks - block_logits.shape[-1]
            block_logits = F.pad(block_logits, (0, pad_size), value=-1e4)

        block_logits = torch.nan_to_num(block_logits, nan=0.0)
        k_val = top_k if top_k is not None else eff_num_blocks
        k_val = max(1, min(int(k_val), block_logits.shape[-1]))
        selected_blocks = torch.topk(block_logits, k=k_val, dim=-1).indices
        return block_logits, selected_blocks


@ATTENTION_REGISTRY.register(
    "nsa_attention",
    supports_causal=True,
    supports_bidirectional=True,
    supports_gqa=True,
)
class NativeSparseAttention(BaseAttention):
    """NativeSparseAttention neural operator.

    Native Sparse Attention (NSA) Module (Production-Hardened).

    Attributes:
        supports_causal (bool): Whether causal autoregressive masking is supported.
        is_custom_attention (bool): Flag indicating specialized non-standard attention mechanics.
    """

    is_custom_attention: bool = True

    def __init__(
        self,
        config: Any | None = None,
        rank: int | None = None,
        window_size: int = 32,
        top_k: int = 16,
        pretrained_attn: nn.Module | None = None,
        old_attn: nn.Module | None = None,
        comp_config: Any | None = None,
        **kwargs: Any,
    ) -> None:
        source_attn = pretrained_attn if pretrained_attn is not None else old_attn
        super().__init__(config, rank, **kwargs)

        hidden_size = kwargs.get("dim") or kwargs.get("hidden_size") or kwargs.get("d_model")
        num_heads = kwargs.get("num_heads") or kwargs.get("num_attention_heads")
        num_kv_heads = kwargs.get("num_key_value_heads") or kwargs.get("num_kv_heads")

        if hidden_size is None:
            if config is not None:
                hidden_size = getattr(config, "hidden_size", getattr(config, "dim", 768))
            elif source_attn is not None:
                out_layer = getattr(
                    source_attn,
                    "out_lin",
                    getattr(
                        source_attn,
                        "dense",
                        getattr(source_attn, "c_proj", getattr(source_attn, "o_proj", None)),
                    ),
                )
                hidden_size = getattr(out_layer, "out_features", 768) if out_layer is not None else 768
            else:
                hidden_size = 768

        if num_heads is None:
            if config is not None:
                num_heads = getattr(config, "num_attention_heads", getattr(config, "n_heads", 12))
            elif source_attn is not None:
                num_heads = getattr(
                    source_attn,
                    "num_attention_heads",
                    getattr(source_attn, "n_heads", 12),
                )
            else:
                num_heads = 12

        if num_kv_heads is None:
            if config is not None:
                num_kv_heads = getattr(
                    config,
                    "num_key_value_heads",
                    getattr(config, "num_kv_heads", num_heads),
                )
            elif source_attn is not None:
                num_kv_heads = getattr(source_attn, "num_key_value_heads", num_heads)
            else:
                num_kv_heads = num_heads

        self.dim = int(hidden_size)
        self.hidden_size = self.dim
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = self.dim // self.num_heads if self.num_heads > 0 else 64
        self.all_head_size = self.num_heads * self.head_dim
        self.all_kv_head_size = self.num_kv_heads * self.head_dim
        self.kv_repeat = max(1, self.num_heads // max(1, self.num_kv_heads))
        self.supports_gqa = True
        self.block_size = int(kwargs.get("block_size", getattr(config, "block_size", 64)))
        self.window_size = getattr(config, "nsa_window_size", window_size) if config else window_size
        self.top_k = getattr(config, "nsa_top_k", top_k) if config else top_k
        self.router_hidden = int(kwargs.get("router_hidden", getattr(config, "router_hidden", 64)))

        init_max_len = getattr(config, "max_position_embeddings", 512) if config else 512
        init_blocks = max(16, (int(init_max_len) + self.block_size - 1) // self.block_size)
        self._learned_router: LearnedBlockRouter = LearnedBlockRouter(
            d=self.all_head_size,
            num_blocks=init_blocks,
            router_hidden=self.router_hidden,
        )

        model_type = getattr(config, "model_type", "").lower() if config else ""
        is_dec = (
            getattr(
                config,
                "is_decoder",
                getattr(config, "is_causal", kwargs.get("is_causal", False)),
            )
            if config
            else False
        )
        _mt = (model_type or "").lower()
        _decoder_prefixes = (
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
        if (
            any(_mt.startswith(p) for p in _decoder_prefixes)
            or hasattr(config, "architectures")
            and any("GPT" in str(a) or "CausalLM" in str(a) for a in (getattr(config, "architectures", []) or []))
        ):
            is_dec = True
        if kwargs.get("is_decoder", False) or kwargs.get("is_causal", False):
            is_dec = True
        self.is_decoder = bool(is_dec)
        self.is_causal = bool(is_dec)
        self.is_nested_encoder = False

        self.lora_rank = (
            getattr(
                config,
                "lora_rank",
                getattr(comp_config, "lora_rank", kwargs.get("lora_rank", 16)),
            )
            if config
            else 16
        )
        self.lora_alpha = (
            getattr(
                config,
                "lora_alpha",
                getattr(comp_config, "lora_alpha", kwargs.get("lora_alpha", 32.0)),
            )
            if config
            else 32.0
        )
        self.freeze_base = self.lora_rank > 0

        self.q_proj = LoRALinear(
            self.dim,
            self.all_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.k_proj = LoRALinear(
            self.dim,
            self.all_kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.v_proj = LoRALinear(
            self.dim,
            self.all_kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.out_proj = LoRALinear(
            self.all_head_size,
            self.dim,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )

        self.query = self.q_proj
        self.key = self.k_proj
        self.value = self.v_proj

        dropout_p = getattr(config, "dropout", getattr(config, "attention_probs_dropout_prob", 0.1)) if config else 0.1
        self.dropout = nn.Dropout(dropout_p)

        if source_attn is not None:
            self.copy_weights(source_attn)

    def copy_weights(self, src: Any) -> None:
        if src is None:
            return

        cls_name = getattr(src, "__class__", type(src)).__name__
        has_out = (
            hasattr(src, "dense")
            or hasattr(src, "out_proj")
            or hasattr(src, "out_lin")
            or hasattr(src, "c_proj")
            or hasattr(src, "o_proj")
        )
        if cls_name in ["BertSelfAttention", "RobertaSelfAttention"] or (hasattr(src, "query") and not has_out):
            self.is_nested_encoder = True
        if hasattr(src, "self") and hasattr(src, "output"):
            self.is_nested_encoder = True

        extracted: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {
            "q": (None, None),
            "k": (None, None),
            "v": (None, None),
            "o": (None, None),
        }

        if hasattr(src, "c_attn") and src.c_attn is not None:
            c_attn_mod = src.c_attn
            base_c = getattr(c_attn_mod, "base_layer", c_attn_mod)
            c_w = getattr(base_c, "weight", getattr(c_attn_mod, "weight", None))
            if c_w is not None:
                c_w = c_w.data.clone()
                if (
                    (c_attn_mod.__class__.__name__ == "Conv1D")
                    or (base_c.__class__.__name__ == "Conv1D")
                    or hasattr(c_attn_mod, "nf")
                    or (c_w.ndim == 2 and c_w.shape[0] < c_w.shape[1])
                ):
                    c_w = c_w.t().contiguous()
                split_size = c_w.size(0) // 3
                bias_mod = getattr(base_c, "bias", getattr(c_attn_mod, "bias", None))
                c_b = bias_mod.data.clone() if bias_mod is not None else None
                extracted["q"] = (
                    c_w[:split_size, :],
                    c_b[:split_size] if c_b is not None else None,
                )
                extracted["k"] = (
                    c_w[split_size : 2 * split_size, :],
                    c_b[split_size : 2 * split_size] if c_b is not None else None,
                )
                extracted["v"] = (
                    c_w[2 * split_size :, :],
                    c_b[2 * split_size :] if c_b is not None else None,
                )

            if hasattr(src, "c_proj") and src.c_proj is not None:
                c_proj_mod = src.c_proj
                base_o = getattr(c_proj_mod, "base_layer", c_proj_mod)
                o_w = getattr(base_o, "weight", getattr(c_proj_mod, "weight", None))
                if o_w is not None:
                    o_w = o_w.data.clone()
                    if (
                        (c_proj_mod.__class__.__name__ == "Conv1D")
                        or (base_o.__class__.__name__ == "Conv1D")
                        or hasattr(c_proj_mod, "nf")
                        or (o_w.ndim == 2 and o_w.shape[0] < o_w.shape[1])
                    ):
                        o_w = o_w.t().contiguous()
                    bias_o = getattr(base_o, "bias", getattr(c_proj_mod, "bias", None))
                    extracted["o"] = (
                        o_w,
                        bias_o.data.clone() if bias_o is not None else None,
                    )

        elif hasattr(src, "self") and hasattr(src.self, "query"):
            s = src.self
            for proj_key, sub_name in [("q", "query"), ("k", "key"), ("v", "value")]:
                mod = getattr(s, sub_name, None)
                if mod is not None and hasattr(mod, "weight"):
                    extracted[proj_key] = (
                        mod.weight.data.clone(),
                        mod.bias.data.clone() if mod.bias is not None else None,
                    )
            if hasattr(src, "output") and hasattr(src.output, "dense"):
                out_mod = src.output.dense
                extracted["o"] = (
                    out_mod.weight.data.clone(),
                    out_mod.bias.data.clone() if out_mod.bias is not None else None,
                )

        else:
            proj_candidates = {
                "q": ["q_lin", "q_proj", "query"],
                "k": ["k_lin", "k_proj", "key"],
                "v": ["v_lin", "v_proj", "value"],
                "o": ["out_lin", "out_proj", "dense", "o_proj"],
            }
            for proj_key, names in proj_candidates.items():
                for name in names:
                    if hasattr(src, name):
                        mod = getattr(src, name)
                        if mod is not None and hasattr(mod, "weight"):
                            w_data = mod.weight.data.clone()
                            if (
                                (mod.__class__.__name__ == "Conv1D")
                                or hasattr(mod, "nf")
                                or (w_data.ndim == 2 and proj_key == "o" and w_data.shape[0] < w_data.shape[1])
                            ):
                                w_data = w_data.t().contiguous()
                            extracted[proj_key] = (
                                w_data,
                                mod.bias.data.clone() if mod.bias is not None else None,
                            )
                            break

        missing = [k for k, (w, _) in extracted.items() if w is None and (k != "o" or not self.is_nested_encoder)]
        if missing:
            try:
                from neuralops.core.adapters import UniversalAdapter

                adapter = UniversalAdapter()
                for k in missing:
                    w, b = adapter.get_weight_bias(src, k)
                    if w is not None:
                        extracted[k] = (w.clone(), b.clone() if b is not None else None)
            except Exception as e:
                logger.debug(f"UniversalAdapter fallback: {e}")

        missing_after = [k for k, (w, _) in extracted.items() if w is None and (k != "o" or not self.is_nested_encoder)]
        if missing_after:
            raise RuntimeError(
                f"NativeSparseAttention copy_weights failed: missing mandatory projections {missing_after} from {src.__class__.__name__}."
            )

        target_map = {
            "q": self.q_proj,
            "k": self.k_proj,
            "v": self.v_proj,
            "o": self.out_proj,
        }

        with torch.no_grad():
            for proj_key, target_mod in target_map.items():
                w, b = extracted[proj_key]
                if w is None:
                    if proj_key == "o" and self.is_nested_encoder:
                        nn.init.eye_(target_mod.weight)
                        if target_mod.bias is not None:
                            nn.init.zeros_(target_mod.bias)
                    continue

                if w.ndim != 2:
                    w = w.reshape(w.size(0), -1)

                if w.shape != target_mod.weight.shape and target_mod.weight.shape == w.t().contiguous().shape:
                    w = w.t().contiguous()
                out_d = min(target_mod.weight.size(0), w.size(0))
                in_d = min(target_mod.weight.size(1), w.size(1))

                target_mod.weight.data[:out_d, :in_d].copy_(
                    w[:out_d, :in_d].to(device=target_mod.weight.device, dtype=target_mod.weight.dtype)
                )

                if b is not None and target_mod.bias is not None:
                    min_b = min(target_mod.bias.numel(), b.numel())
                    target_mod.bias.data[:min_b].copy_(
                        b[:min_b].to(device=target_mod.bias.device, dtype=target_mod.bias.dtype)
                    )
                elif target_mod.bias is not None:
                    nn.init.zeros_(target_mod.bias)

                w_norm = float(torch.norm(target_mod.weight.data).item())
                if w_norm < 1e-4:
                    logger.warning(
                        f"NativeSparseAttention weight verification failed for '{proj_key}': norm too small ({w_norm:.2e})"
                    )

                if self.freeze_base:
                    target_mod.freeze_base_weights()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool | None = False,
        *args: Any,
        return_mask: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor]:
        B, L, D = hidden_states.shape
        H, d = self.num_heads, self.head_dim
        device = hidden_states.device
        dtype = hidden_states.dtype

        if L == 0:
            out_dim = self.all_head_size if self.is_nested_encoder else self.dim
            zero_out = torch.zeros((B, 0, out_dim), device=device, dtype=dtype)
            if return_mask or kwargs.get("return_mask", False):
                return zero_out, torch.zeros((B, 0), device=device, dtype=torch.bool)
            return zero_out, None

        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()

        return_mask = return_mask or kwargs.get("return_mask", False)

        x_in = hidden_states
        if (
            not torch.is_autocast_enabled()
            and hasattr(self.q_proj, "weight")
            and x_in.dtype != self.q_proj.weight.dtype
        ):
            x_in = x_in.to(self.q_proj.weight.dtype)

        q_raw = self.q_proj(x_in).contiguous()
        k_raw = self.k_proj(x_in).contiguous()
        v_raw = self.v_proj(x_in).contiguous()

        num_blocks = max(1, (L + self.block_size - 1) // self.block_size)
        k_val = max(1, min(self.top_k, num_blocks))

        if (
            self._learned_router is None
            or self._learned_router.d != self.all_head_size
            or self._learned_router.num_blocks < num_blocks
        ):
            self._learned_router = LearnedBlockRouter(
                d=self.all_head_size,
                num_blocks=max(num_blocks, 16),
                router_hidden=self.router_hidden,
            ).to(device=device)
        else:
            router_param = next(self._learned_router.parameters(), None)
            if router_param is not None and router_param.device != device:
                self._learned_router = self._learned_router.to(device=device)

        try:
            _, selected_blocks = self._learned_router(q_raw, top_k=k_val, num_blocks=num_blocks)
        except Exception as router_exc:
            logger.warning("NSA router forward failed: %s. Using default block routing.", router_exc)
            selected_blocks = torch.arange(k_val, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

        selected_blocks = selected_blocks.long().clamp(0, num_blocks - 1)
        block_mask = torch.zeros(B, num_blocks, device=device, dtype=torch.bool).scatter_(-1, selected_blocks, True)

        Q = q_raw.reshape(B, L, H, d).permute(0, 2, 1, 3).contiguous()
        K = k_raw.reshape(B, L, self.num_kv_heads, d).permute(0, 2, 1, 3).contiguous()
        V = v_raw.reshape(B, L, self.num_kv_heads, d).permute(0, 2, 1, 3).contiguous()
        is_cross = bool(kwargs.get("is_cross_attention", False))

        pos_emb = position_embeddings if position_embeddings is not None else kwargs.get("position_embeddings")
        if pos_emb is not None and isinstance(pos_emb, (tuple, list)) and len(pos_emb) >= 2:
            cos, sin = pos_emb[0], pos_emb[1]
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
            Q = Q.contiguous()
            K = K.contiguous()

        if self.kv_repeat > 1:
            K = repeat_kv(K, self.kv_repeat).contiguous()
            V = repeat_kv(V, self.kv_repeat).contiguous()

        compute_dtype = Q.dtype
        scale = 1.0 / math.sqrt(max(int(d), 1))
        if (
            (2 * self.window_size + 1) >= L
            and attention_mask is None
            and not output_attentions
            and not return_mask
            and head_mask is None
        ):
            try:
                _qs = maybe_half(Q.contiguous())
                _ks = maybe_half(K.contiguous())
                _vs = maybe_half(V.contiguous())
                _is_causal = getattr(self, "is_decoder", False) and not is_cross and L > 1
                _sdpa_out = torch.nn.functional.scaled_dot_product_attention(
                    _qs,
                    _ks,
                    _vs,
                    is_causal=_is_causal,
                    dropout_p=self.dropout.p if self.training else 0.0,
                )
                _sdpa_out = _sdpa_out.to(compute_dtype).transpose(1, 2).contiguous().view(B, L, self.all_head_size)
                _sdpa_out = torch.nan_to_num(_sdpa_out, nan=0.0, posinf=1e4, neginf=-1e4)
                if getattr(self, "is_nested_encoder", False):
                    return _sdpa_out, None
                if (
                    not torch.is_autocast_enabled()
                    and hasattr(self.out_proj, "weight")
                    and _sdpa_out.dtype != self.out_proj.weight.dtype
                ):
                    _sdpa_out = _sdpa_out.to(self.out_proj.weight.dtype)
                return self.out_proj(_sdpa_out), None
            except Exception as exc:
                logger.debug("NSA SDPA fastpath failed, falling back: %s", exc)

        valid_mask_2d = get_token_valid_mask(attention_mask, B, L, device)
        if valid_mask_2d.shape != (B, L):
            if valid_mask_2d.shape[-1] > L:
                valid_mask_2d = valid_mask_2d[..., :L]
            else:
                valid_mask_2d = F.pad(valid_mask_2d, (0, L - valid_mask_2d.shape[-1]), value=False)
        valid_mask_2d = valid_mask_2d.to(device=device, dtype=torch.bool)
        key_valid_4d = valid_mask_2d.unsqueeze(1).unsqueeze(2)

        token_block_mask = block_mask.repeat_interleave(self.block_size, dim=-1)[..., :L].unsqueeze(1).unsqueeze(2)

        idx = torch.arange(L, device=device)
        is_dec = bool(
            self.is_decoder
            or getattr(self, "is_causal", False)
            or getattr(self.config, "is_decoder", False)
            or getattr(self.config, "is_causal", False)
        )
        if is_dec:
            local_mask = (idx.unsqueeze(1) - idx.unsqueeze(0) <= self.window_size) & (
                idx.unsqueeze(1) >= idx.unsqueeze(0)
            )
        else:
            local_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= self.window_size
        local_mask_4d = local_mask.unsqueeze(0).unsqueeze(0)

        if return_mask:
            total_mask = token_block_mask & key_valid_4d
        else:
            total_mask = (local_mask_4d | token_block_mask) & key_valid_4d
        if is_dec:
            causal_tril = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
            total_mask = total_mask & causal_tril

        accel_context = None
        if not output_attentions and not return_mask and head_mask is None:
            triton_dtype_ok = Q.dtype in (torch.float16, torch.bfloat16) and K.dtype == Q.dtype and V.dtype == Q.dtype
            triton_contig_ok = Q.is_contiguous() and K.is_contiguous() and V.is_contiguous()
            needs_grad = torch.is_grad_enabled() and (Q.requires_grad or K.requires_grad or V.requires_grad)

            if (
                Q.is_cuda
                and triton_dtype_ok
                and triton_contig_ok
                and (self.head_dim in (32, 64, 128))
                and (self.block_size in (16, 32, 64))
            ):
                # Fastpath Level 2A: Triton Block Streaming Fastpath (inference only, no backward op)
                if (
                    not needs_grad
                    and not is_dec
                    and attention_mask is None
                    and (2 * self.window_size + 1) >= L
                    and selected_blocks is not None
                ):
                    try:
                        from neuralops.ops.triton.block_sparse import triton_block_sparse_streaming_attn

                        num_blocks_q = (L + self.block_size - 1) // self.block_size
                        active_ids = (
                            selected_blocks.long()
                            .clamp(0, num_blocks - 1)
                            .unsqueeze(1)
                            .unsqueeze(2)
                            .expand(B, H, num_blocks_q, -1)
                            .contiguous()
                        )
                        accel_context = triton_block_sparse_streaming_attn(
                            Q,
                            K,
                            V,
                            active_block_indices=active_ids,
                            block_size=self.block_size,
                            sm_scale=scale,
                        )
                    except Exception as exc:
                        logger.debug("NSA Triton block sparse streaming fallback: %s", exc)
                        accel_context = None

                # Fastpath Level 2B: Triton Block-Sparse Attention Fastpath (4D mask [B, H, n_q, n_k])
                if accel_context is None and valid_mask_2d.all() and self.window_size >= self.block_size:
                    try:
                        from neuralops.ops.triton.sparse_attn import fwd as triton_sparse_fwd

                        num_blocks_q = (L + self.block_size - 1) // self.block_size
                        q_blk_idx = torch.arange(num_blocks_q, device=device).unsqueeze(1)
                        k_blk_idx = torch.arange(num_blocks, device=device).unsqueeze(0)
                        win_blocks = max(1, (self.window_size + self.block_size - 1) // self.block_size)
                        if is_dec:
                            local_blk = (q_blk_idx - k_blk_idx <= win_blocks) & (q_blk_idx >= k_blk_idx)
                        else:
                            local_blk = (q_blk_idx - k_blk_idx).abs() <= win_blocks
                        b_mask_3d = block_mask.unsqueeze(1).expand(B, num_blocks_q, num_blocks) | local_blk.unsqueeze(0)
                        b_mask_4d = b_mask_3d.unsqueeze(1).expand(B, H, num_blocks_q, num_blocks).contiguous()
                        accel_context = triton_sparse_fwd(
                            Q,
                            K,
                            V,
                            block_mask=b_mask_4d,
                            block_size=self.block_size,
                            is_causal=is_dec,
                        )
                    except Exception as exc:
                        logger.debug("NSA Triton block sparse fallback: %s", exc)
                        accel_context = None

            if accel_context is None:
                try:
                    accel_context = F.scaled_dot_product_attention(
                        Q,
                        K,
                        V,
                        attn_mask=total_mask,
                        dropout_p=self.dropout.p if self.training else 0.0,
                        scale=scale,
                    )
                except Exception as exc:
                    logger.debug("NSA SDPA masked fallback: %s", exc)
                    accel_context = None

        if accel_context is not None:
            context = torch.nan_to_num(accel_context, nan=0.0, posinf=1e4, neginf=-1e4)
            attn = None
        else:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                scores = torch.matmul(Q.float(), K.float().transpose(-2, -1).contiguous()) * scale
                score_mask_val = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(~total_mask, score_mask_val)
                attn = F.softmax(scores, dim=-1)
                attn = torch.nan_to_num(attn, nan=0.0)
                attn = self.dropout(attn)

                if head_mask is not None:
                    hm = head_mask.float()
                    if hm.dim() == 1:
                        hm = hm.view(1, -1, 1, 1)
                    elif hm.dim() == 2:
                        hm = hm.view(hm.size(0), -1, 1, 1)
                    attn = attn * hm

                context = torch.matmul(attn, V.float()).to(compute_dtype)
                if output_attentions:
                    attn = attn.to(dtype)

        context = torch.nan_to_num(context, nan=0.0, posinf=1e4, neginf=-1e4)
        context = context * valid_mask_2d.unsqueeze(1).unsqueeze(-1).to(context.dtype)
        context = context.permute(0, 2, 1, 3).contiguous().reshape(B, L, self.all_head_size)

        if self.is_nested_encoder:
            output = context
        else:
            if (
                not torch.is_autocast_enabled()
                and hasattr(self.out_proj, "weight")
                and context.dtype != self.out_proj.weight.dtype
            ):
                context = context.to(self.out_proj.weight.dtype)
            output = self.out_proj(context)

        if return_mask:
            return output, block_mask
        return output, (attn if output_attentions else None)


def inject_nsa(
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
            res = inject_nsa(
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

    src_attn = (
        old_attn
        if old_attn is not None
        else (
            getattr(layer, "attention", getattr(layer, "self", getattr(layer, "attn", None)))
            if layer is not None
            else None
        )
    )

    hidden_size = (
        getattr(src_attn, "hidden_size", None)
        or getattr(src_attn, "embed_dim", None)
        or (
            src_attn.q_proj.in_features
            if hasattr(src_attn, "q_proj") and hasattr(src_attn.q_proj, "in_features")
            else None
        )
        or (layer.in_features if hasattr(layer, "in_features") else None)
        or getattr(model_config, "hidden_size", 64)
    )
    num_heads = (
        getattr(src_attn, "num_heads", None)
        or getattr(src_attn, "num_attention_heads", None)
        or getattr(model_config, "num_attention_heads", 4)
    )

    try:
        window_size = getattr(comp_config, "window_size", 32) if comp_config else 32
        top_k = getattr(comp_config, "top_k", 16) if comp_config else 16
        new_attn = NativeSparseAttention(
            config=model_config,
            window_size=window_size,
            top_k=top_k,
            comp_config=comp_config,
            old_attn=src_attn,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_attention_heads=num_heads,
            **kwargs,
        )
        if src_attn is not None:
            new_attn.copy_weights(src_attn)
        if layer is not None:
            if hasattr(layer, "attention"):
                if hasattr(layer.attention, "self"):
                    layer.attention.self = new_attn
                    new_attn.is_nested_encoder = True
                else:
                    layer.attention = new_attn
            elif hasattr(layer, "self"):
                layer.self = new_attn
            elif hasattr(layer, "attn"):
                layer.attn = new_attn
        return new_attn
    except Exception as e:
        logger.error(f"NativeSparseAttention injection failed: {e}")
        return None


NSAAttention = NativeSparseAttention
inject_nsa_attention = inject_nsa
