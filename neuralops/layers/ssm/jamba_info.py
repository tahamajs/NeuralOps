#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Information-Bottlenecked Jamba Architecture

Information-bottlenecked Jamba variant integrating concept bottleneck projections into hybrid SSM-attention layers.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb
from neuralops.core.cache_utils import read_cache as _read_cache
from neuralops.core.common import _detect_decoder, _detect_return_format, repeat_kv

try:
    from .simple_ssm import SimpleSSM
except Exception:
    try:
        from neuralops.layers.ssm.simple_ssm import SimpleSSM
    except Exception as e:
        logging.getLogger(__name__).warning("SimpleSSM import failed: %s", e)
        SimpleSSM = None

from neuralops.core.attention_mask import get_token_valid_mask
from neuralops.core.base import BaseAttention
from neuralops.core.registry import ATTENTION_REGISTRY

logger = logging.getLogger(__name__)


class RMSNorm(nn.Module):
    """RMSNorm for stabilizing Differential Attention Outputs."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        norm = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_f * norm * self.weight.float()).to(orig_dtype)


class InfoMambaConceptBottleneck(nn.Module):
    """
    Information Bottleneck with down/up projections.
    SSM executes in the compressed (bottleneck_dim) space.
    """

    def __init__(self, dim: int, bottleneck_dim: int = 256) -> None:
        super().__init__()
        self.dim = dim
        self.bottleneck_dim = bottleneck_dim
        self.norm_in = nn.LayerNorm(dim)
        self.W_down = nn.Linear(dim, bottleneck_dim, bias=False)
        self.norm_mid = nn.LayerNorm(bottleneck_dim)
        self.W_up = nn.Linear(bottleneck_dim, dim, bias=False)
        self.norm_out = nn.LayerNorm(dim)

    def down(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_in(x)
        z = self.W_down(h)
        return self.norm_mid(z)

    def up(self, z: torch.Tensor) -> torch.Tensor:
        z = F.gelu(z)
        h = self.W_up(z)
        return self.norm_out(h)


@ATTENTION_REGISTRY.register("jamba_info", supports_causal=True, supports_gqa=True)
class JambaInfoBlock(BaseAttention):
    """JambaInfoBlock neural operator.

    Information-Bottlenecked Jamba Architecture with Dual Operational Modes. Differential attention with concept-bottlenecked SSM branch.

    Attributes:
        supports_causal (bool): Whether causal autoregressive masking is supported.
        is_custom_attention (bool): Flag indicating specialized non-standard attention mechanics.
    """

    is_custom_attention: bool = True

    def __init__(
        self,
        config: Any | None = None,
        rank: int | None = 64,
        pretrained_attn: nn.Module | None = None,
        old_attn: nn.Module | None = None,
        comp_config: Any | None = None,
        is_decoder: bool | None = None,
        per_head_alpha: bool = True,
        **kwargs: Any,
    ) -> None:
        source_attn = pretrained_attn if pretrained_attn is not None else old_attn
        super().__init__(config, rank)

        hidden_size = self._detect_hidden_size(config, source_attn, kwargs)
        num_heads = self._detect_num_heads(config, source_attn, kwargs, hidden_size)
        num_kv_heads = self._detect_num_kv_heads(config, source_attn, kwargs, num_heads)
        head_dim = self._detect_head_dim(config, source_attn, kwargs, hidden_size, num_heads)

        self.dim = int(hidden_size)
        self.hidden_size = self.dim
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.all_head_size = self.num_heads * self.head_dim
        self.all_kv_head_size = self.num_kv_heads * self.head_dim
        self.kv_repeat = max(1, self.num_heads // max(1, self.num_kv_heads))
        self.supports_gqa = True

        self.is_decoder = _detect_decoder(config, is_decoder, source_attn)
        self.is_causal = self.is_decoder
        self.is_nested_encoder = False
        self._return_format = _detect_return_format(source_attn, self.is_nested_encoder)

        self.rotary_emb = getattr(source_attn, "rotary_emb", None) if source_attn else None

        self.lora_rank = int(
            getattr(config, "lora_rank", None)
            or (getattr(comp_config, "lora_rank", None) if comp_config else None)
            or kwargs.get("lora_rank", 16)
        )
        self.lora_alpha = float(
            getattr(config, "lora_alpha", None)
            or (getattr(comp_config, "lora_alpha", None) if comp_config else None)
            or kwargs.get("lora_alpha", 32.0)
        )
        self.freeze_base = self.lora_rank > 0

        self.W_q1 = LoRALinear(
            self.dim,
            self.all_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.W_k1 = LoRALinear(
            self.dim,
            self.all_kv_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.W_q2 = LoRALinear(
            self.dim,
            self.all_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.W_k2 = LoRALinear(
            self.dim,
            self.all_kv_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.W_v = LoRALinear(
            self.dim,
            self.all_kv_head_size,
            bias=False,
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

        self.q_proj, self.k_proj, self.v_proj = self.W_q1, self.W_k1, self.W_v

        self.lambda_q1 = nn.Parameter(torch.zeros(self.num_heads))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.num_heads))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.num_heads))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.num_heads))

        head_ids = torch.arange(self.num_heads, dtype=torch.float32)
        lambda_init_values = 0.8 - 0.6 * torch.exp(-0.3 * head_ids)
        self.lambda_init = nn.Parameter(lambda_init_values)

        self.diff_norm = RMSNorm(self.all_head_size)
        self.ssm_norm = RMSNorm(self.dim)

        self.per_head_alpha = bool(per_head_alpha)
        if self.per_head_alpha:
            self.alpha_raw = nn.Parameter(torch.full((self.num_heads,), -2.0))
        else:
            self.alpha_raw = nn.Parameter(torch.tensor(-2.0))

        bottleneck_dim = int(getattr(comp_config, "bottleneck_dim", 256) if comp_config else 256)
        bottleneck_dim = max(64, min(bottleneck_dim, self.dim))
        self.bottleneck = InfoMambaConceptBottleneck(self.dim, bottleneck_dim=bottleneck_dim)

        self.ssm_fwd, self.ssm_bwd = None, None
        if SimpleSSM is not None:
            self.ssm_fwd = self._make_ssm(config, bottleneck_dim)
            if not self.is_decoder:
                self.ssm_bwd = self._make_ssm(config, bottleneck_dim)

        dropout_p = float(
            getattr(
                config,
                "dropout",
                getattr(config, "attention_probs_dropout_prob", 0.1),
            )
            if config
            else 0.1
        )
        self.dropout = nn.Dropout(dropout_p)

        if self.per_head_alpha and self.dim != self.all_head_size:
            self.ssm_adapter: nn.Linear | None = nn.Linear(self.dim, self.all_head_size, bias=False)
            nn.init.zeros_(self.ssm_adapter.weight)
            with torch.no_grad():
                m = min(self.dim, self.all_head_size)
                self.ssm_adapter.weight[:m, :m] = torch.eye(m)
        else:
            self.ssm_adapter = None

        if source_attn is not None:
            self.copy_weights(source_attn)

    def _make_ssm(self, config: Any | None, d_model: int) -> nn.Module | None:
        if SimpleSSM is None:
            return None
        try:
            num_heads = 4
            for cand in (8, 4, 2, 1):
                if d_model % cand == 0:
                    num_heads = cand
                    break
            return SimpleSSM(d_model=d_model, num_heads=num_heads, config=config, is_decoder=self.is_decoder)
        except Exception as e:
            logger.warning("SimpleSSM instantiation failed: %s", e)
            return None

    @staticmethod
    def _detect_hidden_size(config: Any, src: Any, kwargs: Any) -> int:
        for k in ("hidden_size", "d_model", "n_embd", "dim"):
            v = kwargs.get(k)
            if isinstance(v, int) and v > 0:
                return v
        if config is not None:
            for k in ("hidden_size", "d_model", "n_embd", "dim"):
                v = getattr(config, k, None)
                if isinstance(v, int) and v > 0:
                    return v
        if src is not None:
            for attr in ("out_lin", "out_proj", "o_proj", "dense", "c_proj"):
                mod = getattr(src, attr, None)
                if mod is not None and hasattr(mod, "out_features"):
                    return int(mod.out_features)
            for attr in ("q_proj", "q_lin", "query", "W_q1", "c_attn"):
                mod = getattr(src, attr, None)
                if mod is not None and hasattr(mod, "in_features"):
                    return int(mod.in_features)
        return 768

    @staticmethod
    def _detect_num_heads(config: Any, src: Any, kwargs: Any, hidden_size: int) -> int:
        for k in ("num_heads", "num_attention_heads", "n_heads", "n_head"):
            v = kwargs.get(k)
            if isinstance(v, int) and v > 0:
                return v
        if config is not None:
            for k in ("num_attention_heads", "num_heads", "n_heads", "n_head"):
                v = getattr(config, k, None)
                if isinstance(v, int) and v > 0:
                    return v
        if src is not None:
            for k in ("num_heads", "num_attention_heads", "n_heads"):
                v = getattr(src, k, None)
                if isinstance(v, int) and v > 0:
                    return v
        return max(1, hidden_size // 64)

    @staticmethod
    def _detect_num_kv_heads(config: Any, src: Any, kwargs: Any, num_heads: int) -> int:
        for k in ("num_key_value_heads", "num_kv_heads"):
            v = kwargs.get(k)
            if isinstance(v, int) and v > 0:
                return v
        if config is not None:
            for k in ("num_key_value_heads", "num_kv_heads"):
                v = getattr(config, k, None)
                if isinstance(v, int) and v > 0:
                    return v
        if src is not None:
            v = getattr(src, "num_key_value_heads", None)
            if isinstance(v, int) and v > 0:
                return v
        return num_heads

    @staticmethod
    def _detect_head_dim(config: Any, src: Any, kwargs: Any, hidden_size: int, num_heads: int) -> int:
        v = kwargs.get("head_dim")
        if isinstance(v, int) and v > 0:
            return v
        if config is not None:
            for k in ("head_dim", "kv_channels", "d_kv"):
                v = getattr(config, k, None)
                if isinstance(v, int) and v > 0:
                    return v
        if src is not None:
            for attr in ("q_proj", "query", "q_lin", "W_q1"):
                mod = getattr(src, attr, None)
                if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
                    try:
                        return int(mod.weight.shape[0] // max(1, num_heads))
                    except Exception:
                        # allowed-swallow: best-effort-telemetry
                        pass
        return max(1, hidden_size // max(1, num_heads))

    def _run_ssm(
        self,
        ssm: nn.Module | None,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if ssm is None:
            return torch.zeros_like(x)
        try:
            out = ssm(x, attention_mask=attention_mask, **kwargs)
        except TypeError:
            try:
                out = ssm(x, **kwargs)
            except TypeError:
                try:
                    out = ssm(x)
                except Exception as e:
                    logger.debug("SSM forward failed: %s", e)
                    return torch.zeros_like(x)
            except Exception as e:
                logger.debug("SSM forward failed: %s", e)
                return torch.zeros_like(x)
        return out[0] if isinstance(out, tuple) else out

    def _format_output(
        self,
        out: torch.Tensor,
        attn_weights: torch.Tensor | None,
        present: Any | None,
    ) -> tuple:
        fmt = self._return_format
        if fmt == "bert":
            return (out, attn_weights)
        if fmt == "gpt2":
            if attn_weights is not None:
                return (out, present, attn_weights)
            return (out, present)
        if attn_weights is not None:
            return (out, attn_weights, present)
        return (out, present)

    def _normalize_head_mask(self, head_mask: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        hm = head_mask.to(attn.dtype)
        H = self.num_heads
        if hm.dim() == 1:
            hm = hm.view(1, H, 1, 1) if hm.numel() == H else hm.view(1, -1, 1, 1)
        elif hm.dim() == 2:
            if hm.shape[-1] == H:
                hm = hm.view(hm.shape[0], H, 1, 1)
            elif hm.shape[0] == H:
                hm = hm.t().view(1, H, 1, 1)
            else:
                hm = hm.view(1, hm.shape[-1], 1, 1)
        elif hm.dim() == 3:
            if hm.shape[1] == H:
                hm = hm.unsqueeze(2)
            elif hm.shape[2] == H:
                hm = hm.permute(0, 2, 1).unsqueeze(2)
            else:
                hm = hm.unsqueeze(1)
        return attn * hm

    def copy_weights(self, src: Any) -> None:
        if src is None:
            return
        cls_name = src.__class__.__name__
        has_out_lin = any(hasattr(src, a) for a in ("out_lin", "c_proj", "o_proj"))
        is_nested = False
        if (
            (
                hasattr(src, "self")
                and hasattr(src.self, "query")
                and hasattr(src, "output")
                and hasattr(src.output, "dense")
            )
            or (
                cls_name
                in [
                    "BertSelfAttention",
                    "RobertaSelfAttention",
                    "XLMRobertaSelfAttention",
                    "ElectraSelfAttention",
                    "DebertaSelfAttention",
                ]
                or (cls_name.endswith("SelfAttention") and "distil" not in cls_name.lower())
            )
            and not has_out_lin
        ):
            is_nested = True
        self.is_nested_encoder = bool(is_nested)

        extracted = {
            "q": (None, None),
            "k": (None, None),
            "v": (None, None),
            "o": (None, None),
        }

        if hasattr(src, "c_attn") and src.c_attn is not None:
            c = src.c_attn
            base_c = getattr(c, "base_layer", c)
            cw = getattr(base_c, "weight", getattr(c, "weight", None))
            if cw is not None:
                cw = cw.data.clone()
                if (
                    c.__class__.__name__ == "Conv1D"
                    or base_c.__class__.__name__ == "Conv1D"
                    or (cw.ndim == 2 and cw.shape[1] == 3 * self.hidden_size)
                ):
                    cw = cw.t().contiguous()
                split = cw.size(0) // 3
                bmod = getattr(base_c, "bias", getattr(c, "bias", None))
                cb = bmod.data.clone() if bmod is not None else None
                extracted["q"] = (cw[:split], cb[:split] if cb is not None else None)
                extracted["k"] = (
                    cw[split : 2 * split],
                    cb[split : 2 * split] if cb is not None else None,
                )
                extracted["v"] = (
                    cw[2 * split :],
                    cb[2 * split :] if cb is not None else None,
                )
            if hasattr(src, "c_proj") and src.c_proj is not None:
                o = src.c_proj
                base_o = getattr(o, "base_layer", o)
                ow = getattr(base_o, "weight", getattr(o, "weight", None))
                if ow is not None:
                    ow = ow.data.clone()
                    if (
                        o.__class__.__name__ == "Conv1D"
                        or base_o.__class__.__name__ == "Conv1D"
                        or (ow.ndim == 2 and ow.shape[0] < ow.shape[1])
                    ):
                        ow = ow.t().contiguous()
                    bo = getattr(base_o, "bias", getattr(o, "bias", None))
                    extracted["o"] = (ow, bo.data.clone() if bo is not None else None)

        elif hasattr(src, "self") and hasattr(src.self, "query"):
            s = src.self
            for key, sub in (("q", "query"), ("k", "key"), ("v", "value")):
                m = getattr(s, sub, None)
                if m is not None and hasattr(m, "weight"):
                    b = getattr(m, "bias", None)
                    extracted[key] = (
                        m.weight.data.clone(),
                        b.data.clone() if b is not None else None,
                    )
            if hasattr(src, "output") and hasattr(src.output, "dense"):
                d = src.output.dense
                b = getattr(d, "bias", None)
                extracted["o"] = (
                    d.weight.data.clone(),
                    b.data.clone() if b is not None else None,
                )

        else:
            candidates = {
                "q": ("q_lin", "q_proj", "query"),
                "k": ("k_lin", "k_proj", "key"),
                "v": ("v_lin", "v_proj", "value"),
                "o": ("out_lin", "out_proj", "dense", "o_proj"),
            }
            for key, names in candidates.items():
                for n in names:
                    if hasattr(src, n):
                        m = getattr(src, n)
                        if m is not None and hasattr(m, "weight"):
                            w = m.weight.data.clone()
                            if m.__class__.__name__ == "Conv1D" or (
                                key == "o" and w.ndim == 2 and w.shape[0] < w.shape[1]
                            ):
                                w = w.t().contiguous()
                            b = getattr(m, "bias", None)
                            extracted[key] = (
                                w,
                                b.data.clone() if b is not None else None,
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
                logger.debug("UniversalAdapter fallback: %s", e)

        def _orient(w: torch.Tensor, in_dim: int) -> torch.Tensor:
            if w.dim() == 2 and w.shape[1] != in_dim and w.shape[0] == in_dim:
                return w.t().contiguous()
            return w

        def _copy_into(target_mod: LoRALinear, w: torch.Tensor | None, b: torch.Tensor | None) -> None:
            if w is None:
                return
            if w.ndim != 2:
                w = w.reshape(w.size(0), -1)
            if w.shape != target_mod.weight.shape and target_mod.weight.shape == w.t().contiguous().shape:
                w = w.t().contiguous()
            r = min(target_mod.weight.size(0), w.size(0))
            c = min(target_mod.weight.size(1), w.size(1))
            target_mod.weight.data[:r, :c].copy_(
                w[:r, :c].to(device=target_mod.weight.device, dtype=target_mod.weight.dtype)
            )
            if b is not None and target_mod.bias is not None:
                n = min(b.numel(), target_mod.bias.numel())
                b_val = b.data if isinstance(b, nn.Parameter) else b
                target_mod.bias.data[:n].copy_(b_val[:n].to(device=target_mod.bias.device, dtype=target_mod.bias.dtype))

        with torch.no_grad():
            w_q, _ = extracted["q"]
            w_k, _ = extracted["k"]
            w_v, _ = extracted["v"]
            w_o, b_o = extracted["o"]

            if w_q is not None:
                _copy_into(self.W_q1, _orient(w_q, self.hidden_size), None)
                w_q_oriented = _orient(w_q, self.hidden_size)
                noise_q = torch.randn_like(w_q_oriented) * 1e-4
                _copy_into(self.W_q2, w_q_oriented + noise_q, None)
            if w_k is not None:
                _copy_into(self.W_k1, _orient(w_k, self.hidden_size), None)
                w_k_oriented = _orient(w_k, self.hidden_size)
                noise_k = torch.randn_like(w_k_oriented) * 1e-4
                _copy_into(self.W_k2, w_k_oriented + noise_k, None)
            if w_v is not None:
                _copy_into(self.W_v, _orient(w_v, self.hidden_size), None)
            if w_o is not None:
                _copy_into(self.out_proj, _orient(w_o, self.all_head_size), b_o)
            elif self.is_nested_encoder:
                nn.init.eye_(self.out_proj.weight)
                if self.out_proj.bias is not None:
                    nn.init.zeros_(self.out_proj.bias)

        if self.freeze_base:
            for mod in (
                self.W_q1,
                self.W_k1,
                self.W_q2,
                self.W_k2,
                self.W_v,
                self.out_proj,
            ):
                mod.freeze_base_weights()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        output_attentions: bool | None = False,
        *args: Any,
        **kwargs: Any,
    ):
        mask = kwargs.get("mask")
        if attention_mask is None and mask is not None:
            attention_mask = mask

        is_dec = self.is_decoder or kwargs.get("is_decoder", False) or kwargs.get("is_causal", False)

        x = hidden_states
        B, L, D = x.shape
        device = x.device

        past_k1, past_k2, past_v, past_len = None, None, None, 0
        if past_key_value is not None:
            if (
                isinstance(past_key_value, (tuple, list))
                and len(past_key_value) >= 3
                and not isinstance(past_key_value[0], (tuple, list))
            ):
                past_k1, past_k2, past_v = past_key_value[0], past_key_value[1], past_key_value[2]
                past_len = past_k1.shape[-2] if past_k1 is not None else 0
            else:
                pk, pv, past_len, _ = _read_cache(past_key_value, self.layer_idx)
                past_k1, past_k2, past_v = pk, pk, pv

        q1 = self.W_q1(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k1 = self.W_k1(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        q2 = self.W_q2(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k2 = self.W_k2(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.W_v(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        if position_embeddings is None:
            position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None:
            if position_ids is None:
                position_ids = kwargs.get("position_ids")

        if position_embeddings is not None:
            cos, sin = position_embeddings
            if cos.shape[-2] >= past_len + L:
                cos = cos.narrow(-2, past_len, L)
                sin = sin.narrow(-2, past_len, L)
            q1, k1 = apply_rotary_pos_emb(q1, k1, cos, sin)
            q2, k2 = apply_rotary_pos_emb(q2, k2, cos, sin)
        elif position_ids is not None and self.rotary_emb is not None:
            try:
                cos, sin = self.rotary_emb(x, position_ids=position_ids)
                if cos.shape[-2] >= L:
                    cos = cos[..., :L, :]
                    sin = sin[..., :L, :]
                q1, k1 = apply_rotary_pos_emb(q1, k1, cos, sin)
                q2, k2 = apply_rotary_pos_emb(q2, k2, cos, sin)
            except Exception as e:
                logger.debug("rotary_emb fallback failed: %s", e)

        if past_k1 is not None:
            k1 = torch.cat([past_k1, k1], dim=-2)
            k2 = torch.cat([past_k2, k2], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present_key_value = (k1, k2, v)

        if self.kv_repeat > 1:
            k1 = repeat_kv(k1, self.kv_repeat)
            k2 = repeat_kv(k2, self.kv_repeat)
            v = repeat_kv(v, self.kv_repeat)

        scale = 1.0 / math.sqrt(max(int(self.head_dim), 1))
        kv_len = k1.shape[-2]
        lambda_full = (
            torch.exp(self.lambda_q1 * self.lambda_k1) - torch.exp(self.lambda_q2 * self.lambda_k2) + self.lambda_init
        ).view(1, self.num_heads, 1, 1)
        scale_factor = (1.0 - self.lambda_init).view(1, self.num_heads, 1, 1)

        valid_2d = (
            get_token_valid_mask(attention_mask, B, kv_len, device)
            if (attention_mask is not None and attention_mask.dim() == 2)
            else None
        )

        diff_attn = None
        if not output_attentions and L > 64:
            chunk_size = 64
            attn_chunks = []
            for start in range(0, L, chunk_size):
                end = min(start + chunk_size, L)
                q1_c = q1[:, :, start:end]
                q2_c = q2[:, :, start:end]
                k_end = min(kv_len, past_len + end) if is_dec else kv_len
                k1_c = k1[:, :, :k_end]
                k2_c = k2[:, :, :k_end]
                v_c = v[:, :, :k_end]

                s1_c = torch.matmul(q1_c.float(), k1_c.float().transpose(-2, -1)) * scale
                s2_c = torch.matmul(q2_c.float(), k2_c.float().transpose(-2, -1)) * scale

                if is_dec:
                    q_idx = (past_len + torch.arange(start, end, device=device)).unsqueeze(1)
                    k_idx = torch.arange(k_end, device=device).unsqueeze(0)
                    causal = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)
                    s1_c = s1_c.masked_fill(~causal, -1e4)
                    s2_c = s2_c.masked_fill(~causal, -1e4)

                if attention_mask is not None:
                    if attention_mask.dim() == 2 and valid_2d is not None:
                        vm_c = ~valid_2d[:, :k_end].unsqueeze(1).unsqueeze(2)
                        s1_c = s1_c.masked_fill(vm_c, -1e4)
                        s2_c = s2_c.masked_fill(vm_c, -1e4)
                    elif attention_mask.dim() == 3:
                        am3 = (
                            attention_mask[:, :, :k_end]
                            if attention_mask.shape[1] == 1
                            else attention_mask[:, start:end, :k_end]
                        )
                        m3 = (
                            (~am3).unsqueeze(1).float() * -1e4
                            if attention_mask.dtype == torch.bool
                            else am3.unsqueeze(1).float()
                        )
                        s1_c = s1_c + m3
                        s2_c = s2_c + m3
                    elif attention_mask.dim() == 4:
                        am4 = (
                            attention_mask[:, :, :, :k_end]
                            if attention_mask.shape[2] == 1
                            else attention_mask[:, :, start:end, :k_end]
                        )
                        m4 = (~am4).float() * -1e4 if attention_mask.dtype == torch.bool else am4.float()
                        s1_c = s1_c + m4
                        s2_c = s2_c + m4

                s1_c = torch.nan_to_num(s1_c, nan=-1e4, posinf=1e4, neginf=-1e4)
                s2_c = torch.nan_to_num(s2_c, nan=-1e4, posinf=1e4, neginf=-1e4)

                a1_c = F.softmax(s1_c, dim=-1).to(q1.dtype)
                a2_c = F.softmax(s2_c, dim=-1).to(q2.dtype)
                da_c = (a1_c - lambda_full.to(a1_c.dtype) * a2_c) * scale_factor.to(a1_c.dtype)
                da_c = self.dropout(da_c).to(v_c.dtype)
                if head_mask is not None:
                    da_c = self._normalize_head_mask(head_mask, da_c)
                attn_chunks.append(torch.matmul(da_c, v_c))

            attn_out = torch.cat(attn_chunks, dim=2).transpose(1, 2).contiguous().view(B, L, self.all_head_size)
        else:
            scores1 = torch.matmul(q1.float(), k1.float().transpose(-2, -1).contiguous()) * scale
            scores2 = torch.matmul(q2.float(), k2.float().transpose(-2, -1).contiguous()) * scale

            if is_dec and L > 1:
                causal = torch.tril(
                    torch.ones(L, kv_len, device=device, dtype=torch.bool),
                    diagonal=past_len,
                )
                scores1 = scores1.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e4)
                scores2 = scores2.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e4)

            if attention_mask is not None:
                if attention_mask.dim() == 2:
                    if valid_2d is not None:
                        scores1 = scores1.masked_fill(~valid_2d.unsqueeze(1).unsqueeze(2), -1e4)
                        scores2 = scores2.masked_fill(~valid_2d.unsqueeze(1).unsqueeze(2), -1e4)
                elif attention_mask.dim() == 3:
                    m3 = attention_mask.unsqueeze(1).float()
                    if attention_mask.dtype == torch.bool:
                        m3 = (~attention_mask).unsqueeze(1).float() * -1e4
                    scores1 = scores1 + m3
                    scores2 = scores2 + m3
                elif attention_mask.dim() == 4:
                    if attention_mask.dtype == torch.bool:
                        m4 = (~attention_mask).float() * -1e4
                    else:
                        m4 = attention_mask.float()
                    scores1 = scores1 + m4
                    scores2 = scores2 + m4

            scores1 = torch.nan_to_num(scores1, nan=-1e4, posinf=1e4, neginf=-1e4)
            scores2 = torch.nan_to_num(scores2, nan=-1e4, posinf=1e4, neginf=-1e4)

            attn1 = F.softmax(scores1, dim=-1).to(q1.dtype)
            attn2 = F.softmax(scores2, dim=-1).to(q2.dtype)

            diff_attn = (attn1 - lambda_full.to(attn1.dtype) * attn2) * scale_factor.to(attn1.dtype)
            diff_attn = self.dropout(diff_attn).to(v.dtype)

            if head_mask is not None:
                diff_attn = self._normalize_head_mask(head_mask, diff_attn)

            attn_out = torch.matmul(diff_attn, v).transpose(1, 2).contiguous().view(B, L, self.all_head_size)
        attn_out = self.diff_norm(attn_out)

        z = self.bottleneck.down(x)

        def _exec_ssm(ssm_mod: nn.Module | None, inp: torch.Tensor, m: torch.Tensor | None, dec: bool) -> torch.Tensor:
            if self.training and torch.is_grad_enabled() and inp.requires_grad and L > 64 and ssm_mod is not None:
                from torch.utils.checkpoint import checkpoint

                def _fn(h: torch.Tensor) -> torch.Tensor:
                    return self._run_ssm(ssm_mod, h, m, is_decoder=dec)

                return checkpoint(_fn, inp, use_reentrant=False)
            return self._run_ssm(ssm_mod, inp, m, is_decoder=dec)

        if is_dec:
            z_ssm = _exec_ssm(self.ssm_fwd, z, attention_mask, True)
        else:
            if self.ssm_bwd is not None:
                z_rev = torch.flip(z, dims=[1]).contiguous()
                if attention_mask is not None:
                    if attention_mask.dim() == 2:
                        rev_mask = torch.flip(attention_mask, dims=[1]).contiguous()
                    elif attention_mask.dim() == 3:
                        rev_mask = torch.flip(attention_mask, dims=[-1]).contiguous()
                    elif attention_mask.dim() == 4:
                        if attention_mask.shape[-2] == attention_mask.shape[-1]:
                            rev_mask = torch.flip(attention_mask, dims=[-2, -1]).contiguous()
                        else:
                            rev_mask = torch.flip(attention_mask, dims=[-1]).contiguous()
                    else:
                        rev_mask = attention_mask
                else:
                    rev_mask = None

                ssm_fwd = _exec_ssm(self.ssm_fwd, z, attention_mask, False)
                ssm_bwd = _exec_ssm(self.ssm_bwd, z_rev, rev_mask, False)
                z_ssm = 0.5 * (ssm_fwd + torch.flip(ssm_bwd, dims=[1]).contiguous())
            else:
                z_ssm = _exec_ssm(self.ssm_fwd, z, attention_mask, False)

        ssm_branch = self.bottleneck.up(z_ssm)

        ssm_branch = self.ssm_norm(ssm_branch)

        target_dtype = x.dtype

        from neuralops.ops.triton.selective_scan import fused_jamba_hybrid_ssm_attn_gate_triton

        if self.per_head_alpha:
            if self.ssm_adapter is not None:
                ssm_for_blend = self.ssm_adapter(ssm_branch.to(target_dtype))
            else:
                ssm_for_blend = ssm_branch
            combined = fused_jamba_hybrid_ssm_attn_gate_triton(attn_out, ssm_for_blend, self.alpha_raw)
        else:
            if ssm_branch.shape[-1] != attn_out.shape[-1]:
                if self.ssm_adapter is not None:
                    ssm_branch = self.ssm_adapter(ssm_branch.to(target_dtype))
                else:
                    ssm_branch = ssm_branch[..., : attn_out.shape[-1]]
            combined = fused_jamba_hybrid_ssm_attn_gate_triton(attn_out, ssm_branch, self.alpha_raw)

        combined = torch.nan_to_num(combined, nan=0.0, posinf=1e4, neginf=-1e4)

        if self.is_nested_encoder:
            out = combined.to(target_dtype)
        else:
            out = self.out_proj(combined).to(target_dtype)

        attn_weights = diff_attn if output_attentions else None
        return self._format_output(out, attn_weights, present_key_value)


def inject_jamba_info(
    layer: Any = None,
    model: Any = None,
    model_config: Any = None,
    comp_config: Any = None,
    layer_idx: int = 0,
    total_layers: int = 12,
    old_attn: nn.Module | None = None,
    _depth: int = 0,
    **kwargs: Any,
):
    if _depth > 8:
        return None
    target = layer if layer is not None else model
    if target is None:
        target = kwargs.get("model", kwargs.get("layer"))
    if target is None:
        return None
    cfg = model_config if model_config is not None else getattr(target, "config", None)

    layer_list = None
    for path in (
        ("distilbert", "transformer", "layer"),
        ("roberta", "encoder", "layer"),
        ("bert", "encoder", "layer"),
        ("transformer", "h"),
        ("model", "layers"),
        ("encoder", "layer"),
        ("layers",),
        ("h",),
    ):
        obj = target
        ok = True
        for p in path:
            if hasattr(obj, p):
                obj = getattr(obj, p)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)):
            layer_list = obj
            break

    if layer_list is not None:
        num_injected = 0
        for idx, lyr in enumerate(layer_list):
            res = inject_jamba_info(
                layer=lyr,
                model_config=cfg,
                comp_config=comp_config,
                layer_idx=idx,
                total_layers=len(layer_list),
                _depth=_depth + 1,
                **kwargs,
            )
            if res is not None:
                num_injected += 1
        return target if num_injected > 0 else None

    layer = target
    try:
        src_attn = old_attn
        if src_attn is None and layer is not None:
            for attr in ("attention", "self_attn", "attn", "self"):
                if hasattr(layer, attr):
                    cand = getattr(layer, attr)
                    src_attn = getattr(cand, "self", cand)
                    break

        if isinstance(src_attn, JambaInfoBlock) or "JambaInfo" in src_attn.__class__.__name__:
            return None

        new_attn = JambaInfoBlock(config=cfg, comp_config=comp_config, old_attn=src_attn, **kwargs)

        if src_attn is not None:
            p = next(src_attn.parameters(), None)
            if p is not None:
                new_attn.to(device=p.device, dtype=p.dtype)

        if layer is not None:
            spliced = False
            if hasattr(layer, "attention"):
                if hasattr(layer.attention, "self"):
                    new_attn.is_nested_encoder = True
                    layer.attention.self = new_attn
                else:
                    new_attn.is_nested_encoder = False
                    layer.attention = new_attn
                spliced = True
            elif hasattr(layer, "self_attn"):
                new_attn.is_nested_encoder = False
                layer.self_attn = new_attn
                spliced = True
            elif hasattr(layer, "attn"):
                new_attn.is_nested_encoder = False
                layer.attn = new_attn
                spliced = True
            elif hasattr(layer, "self"):
                new_attn.is_nested_encoder = True
                layer.self = new_attn
                spliced = True

            if not spliced:
                return None
            new_attn._return_format = _detect_return_format(src_attn, new_attn.is_nested_encoder)

        return new_attn
    except Exception as e:
        logger.error("inject_jamba_info failed at layer %d: %s", layer_idx, e, exc_info=True)
        return None


__all__ = [
    "JambaInfoBlock",
    "InfoMambaConceptBottleneck",
    "LoRALinear",
    "apply_rotary_pos_emb",
    "inject_jamba_info",
]
