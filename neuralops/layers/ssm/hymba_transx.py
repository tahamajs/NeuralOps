#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
HymbaTransX: Hybrid Differential Transformer and SSM Block

Fuses differential attention mechanisms with state space sequence models and rotary position embeddings.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb
from neuralops.core.base import BaseAttention
from neuralops.core.common import _detect_decoder, _env_flag
from neuralops.core.registry import ATTENTION_REGISTRY
from neuralops.core.utils.gqa import repeat_kv

logger = logging.getLogger(__name__)


class HeadRoPE(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0).unsqueeze(1), persistent=False)
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0).unsqueeze(1), persistent=False)

    def forward(self, x: torch.Tensor, past_len: int = 0) -> torch.Tensor:
        B, H, L, d = x.shape
        if past_len + L > self.max_seq_len:
            self._build_cache(past_len + L)
            self.max_seq_len = past_len + L

        cos = self.cos_cached[:, :, past_len : past_len + L, :d]
        sin = self.sin_cached[:, :, past_len : past_len + L, :d]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos[..., 0::2] - x_odd * sin[..., 0::2]
        rot_odd = x_even * sin[..., 0::2] + x_odd * cos[..., 0::2]
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


def _uses_rope(config: Any, old_attn: nn.Module | None) -> bool:
    """
    Return True ONLY if the model actually uses RoPE.
    HX-FIX-02: GPT-2 uses LEARNED absolute position embeddings, NOT RoPE.
    Do NOT include "gpt2", "gpt_neo", "gpt_neox" here.
    """
    if config is not None:
        mt = str(getattr(config, "model_type", "")).lower()
        if mt.startswith(
            (
                "llama",
                "qwen",
                "mistral",
                "mixtral",
                "gemma",
                "phi",
                "phi3",
                "deepseek",
                "yi",
            )
        ):
            return True
        if getattr(config, "position_embedding_type", "") == "rotary":
            return True
    if old_attn is not None:
        if hasattr(old_attn, "rotary_emb") and getattr(old_attn, "rotary_emb", None) is not None:
            return True
    return False


@ATTENTION_REGISTRY.register("hymba_transx", supports_causal=True, supports_bidirectional=True, supports_gqa=True)
@ATTENTION_REGISTRY.register(
    "transx", is_alias=True, supports_causal=True, supports_bidirectional=True, supports_gqa=True
)
class HymbaTransXBlock(BaseAttention):
    r"""HymbaTransX: Hybrid Differential Transformer & State Space Model Block."""

    is_custom_attention: bool = True

    def __init__(
        self,
        config: Any | None = None,
        rank: int | None = 64,
        num_heads: int | None = None,
        pretrained_attn: nn.Module | None = None,
        old_attn: nn.Module | None = None,
        comp_config: Any | None = None,
        is_decoder: bool | None = None,
        **kwargs: Any,
    ) -> None:
        source_attn = pretrained_attn if pretrained_attn is not None else old_attn
        super().__init__(config, rank)

        hidden_size = kwargs.get("hidden_size")
        num_heads = kwargs.get("num_heads") or kwargs.get("num_attention_heads")
        if hidden_size is None and config is not None:
            hidden_size = getattr(
                config,
                "hidden_size",
                getattr(
                    config,
                    "dim",
                    getattr(config, "d_model", getattr(config, "n_embd", None)),
                ),
            )
        if hidden_size is None and source_attn is not None:
            for attr in ["hidden_size", "embed_dim", "dim", "d_model"]:
                if hasattr(source_attn, attr) and getattr(source_attn, attr) is not None:
                    hidden_size = getattr(source_attn, attr)
                    break
            if hidden_size is None:
                out_layer = getattr(
                    source_attn,
                    "out_lin",
                    getattr(
                        source_attn,
                        "dense",
                        getattr(source_attn, "c_proj", getattr(source_attn, "o_proj", None)),
                    ),
                )
                hidden_size = getattr(out_layer, "out_features", None) if out_layer is not None else None
        hidden_size = int(hidden_size or 768)

        if num_heads is None and config is not None:
            num_heads = getattr(
                config,
                "num_attention_heads",
                getattr(config, "n_heads", getattr(config, "num_heads", None)),
            )
        if num_heads is None and source_attn is not None:
            num_heads = getattr(
                source_attn,
                "num_attention_heads",
                getattr(source_attn, "n_heads", getattr(source_attn, "num_heads", None)),
            )
        num_heads = int(num_heads or (hidden_size // 64 if hidden_size % 64 == 0 else 12))

        self.dim = hidden_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        cfg_kv = getattr(config, "num_key_value_heads", getattr(config, "num_kv_heads", None)) if config else None
        self.num_kv_heads = int(cfg_kv) if cfg_kv is not None else self.num_heads
        self.num_kv_heads = max(1, min(self.num_kv_heads, self.num_heads))

        cfg_head_dim = getattr(config, "head_dim", kwargs.get("head_dim")) if config else kwargs.get("head_dim")
        if cfg_head_dim is None and source_attn is not None:
            for attr in ("q_proj", "query", "q_lin", "W_q1"):
                mod = getattr(source_attn, attr, None)
                if mod is not None and hasattr(mod, "weight"):
                    cfg_head_dim = mod.weight.shape[0] // max(1, self.num_heads)
                    break
        self.head_dim = int(cfg_head_dim) if cfg_head_dim is not None else self.dim // max(1, self.num_heads)
        self.all_head_size = self.num_heads * self.head_dim
        self.all_kv_head_size = self.num_kv_heads * self.head_dim
        self.kv_repeat = max(1, self.num_heads // self.num_kv_heads)
        self.supports_gqa = True

        self.is_decoder = _detect_decoder(config, is_decoder, source_attn)
        self.is_causal = self.is_decoder
        self.is_nested_encoder = False
        self.use_rope = _uses_rope(config, source_attn)

        self.lora_rank = int(
            kwargs.get(
                "lora_rank",
                getattr(
                    comp_config,
                    "lora_rank",
                    getattr(config, "lora_rank", 16) if config else 16,
                ),
            )
        )
        self.lora_alpha = float(
            kwargs.get(
                "lora_alpha",
                getattr(
                    comp_config,
                    "lora_alpha",
                    getattr(config, "lora_alpha", 32.0) if config else 32.0,
                ),
            )
        )
        self.freeze_base = self.lora_rank > 0

        self.rope = HeadRoPE(self.head_dim) if self.use_rope else None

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

        with torch.no_grad():
            self.W_q2.weight.data.copy_(self.W_q1.weight.data)
            self.W_k2.weight.data.copy_(self.W_k1.weight.data)

        self.diff_lambda = nn.Parameter(torch.tensor(-2.0))

        self.mamba = None
        use_ssm = not _env_flag("HYMBA_DISABLE_SSM", False)
        if use_ssm and config is not None:
            mt = str(getattr(config, "model_type", "")).lower()
            if not mt.startswith("gpt"):
                try:
                    from neuralops.layers.ssm.simple_ssm import SimpleSSM

                    self.mamba = SimpleSSM(d_model=self.dim, config=config, is_decoder=self.is_decoder)
                except ImportError:
                    logger.warning("HymbaTransX: SimpleSSM not available; SSM branch disabled.")
        if self.mamba is None:
            logger.info("HymbaTransX: SSM branch disabled (GPT-2 or unavailable).")

        self.alpha = nn.Parameter(torch.tensor(4.0))

        dropout_p = float(
            getattr(config, "dropout", getattr(config, "attention_probs_dropout_prob", 0.1)) if config else 0.1
        )
        self.dropout = nn.Dropout(dropout_p)

        if source_attn is not None:
            self.copy_weights(source_attn)

    @property
    def query(self):
        return self.W_q1

    @property
    def key(self):
        return self.W_k1

    @property
    def value(self):
        return self.W_v

    @property
    def q_proj(self):
        return self.W_q1

    @property
    def k_proj(self):
        return self.W_k1

    @property
    def v_proj(self):
        return self.W_v

    @property
    def out_lin(self):
        return self.out_proj

    @property
    def dense(self):
        return self.out_proj

    @property
    def o_proj(self):
        return self.out_proj

    def copy_weights(self, src: Any) -> None:
        if src is None:
            return

        cls_name = src.__class__.__name__
        has_out_lin = hasattr(src, "out_lin") or hasattr(src, "c_proj") or hasattr(src, "o_proj")
        if hasattr(src, "out_lin") or hasattr(src, "c_proj") or hasattr(src, "o_proj"):
            self.is_nested_encoder = False
        elif (
            (
                hasattr(src, "self")
                and hasattr(src.self, "query")
                and hasattr(src, "output")
                and hasattr(src.output, "dense")
            )
            or cls_name
            in (
                "BertSelfAttention",
                "RobertaSelfAttention",
                "XLMRobertaSelfAttention",
                "ElectraSelfAttention",
                "DebertaSelfAttention",
            )
            or cls_name.endswith("SelfAttention")
            and "distil" not in cls_name.lower()
            and not has_out_lin
        ):
            self.is_nested_encoder = True
        else:
            self.is_nested_encoder = False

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
                cls_c = c_attn_mod.__class__.__name__
                base_cls_c = base_c.__class__.__name__
                if "Conv1D" in cls_c or "Conv1D" in base_cls_c or (c_w.ndim == 2 and c_w.shape[1] == 3 * self.dim):
                    c_w = c_w.t().contiguous()
                split = c_w.size(0) // 3
                bias_mod = getattr(base_c, "bias", getattr(c_attn_mod, "bias", None))
                c_b = bias_mod.data.clone() if bias_mod is not None else None
                extracted["q"] = (
                    c_w[:split, :],
                    c_b[:split] if c_b is not None else None,
                )
                extracted["k"] = (
                    c_w[split : 2 * split, :],
                    c_b[split : 2 * split] if c_b is not None else None,
                )
                extracted["v"] = (
                    c_w[2 * split :, :],
                    c_b[2 * split :] if c_b is not None else None,
                )

            if hasattr(src, "c_proj") and src.c_proj is not None:
                c_proj_mod = src.c_proj
                base_o = getattr(c_proj_mod, "base_layer", c_proj_mod)
                o_w = getattr(base_o, "weight", getattr(c_proj_mod, "weight", None))
                if o_w is not None:
                    o_w = o_w.data.clone()
                    cls_o = c_proj_mod.__class__.__name__
                    base_cls_o = base_o.__class__.__name__
                    if (
                        "Conv1D" in cls_o
                        or "Conv1D" in base_cls_o
                        or (o_w.ndim == 2 and o_w.shape[0] != self.dim and o_w.shape[1] == self.dim)
                    ):
                        o_w = o_w.t().contiguous()
                    bias_o = getattr(base_o, "bias", getattr(c_proj_mod, "bias", None))
                    extracted["o"] = (
                        o_w,
                        bias_o.data.clone() if bias_o is not None else None,
                    )

        elif hasattr(src, "self") and hasattr(src.self, "query"):
            s = src.self
            for key, sub in (("q", "query"), ("k", "key"), ("v", "value")):
                mod = getattr(s, sub, None)
                if mod is not None and hasattr(mod, "weight"):
                    extracted[key] = (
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
            for key, names in proj_candidates.items():
                for name in names:
                    if hasattr(src, name):
                        mod = getattr(src, name)
                        if mod is not None and hasattr(mod, "weight"):
                            extracted[key] = (
                                mod.weight.data.clone(),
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
                logger.debug("UniversalAdapter fallback failed: %s", e)

        with torch.no_grad():
            w_q, _ = extracted["q"]
            w_k, _ = extracted["k"]
            w_v, _ = extracted["v"]
            w_o, b_o = extracted["o"]

            def _adapt(w, target_shape):
                if w is None:
                    return None
                if w.ndim != 2:
                    w = w.reshape(w.shape[0], -1)
                if w.shape == target_shape:
                    return w
                if w.t().contiguous().shape == target_shape:
                    return w.t().contiguous()
                out_d, in_d = target_shape
                s_out, s_in = w.shape
                m_out = min(out_d, s_out)
                m_in = min(in_d, s_in)
                padded = w.new_zeros(target_shape)
                padded[:m_out, :m_in] = w[:m_out, :m_in]
                return padded

            wq = _adapt(w_q, self.W_q1.weight.shape)
            if wq is not None:
                self.W_q1.weight.data.copy_(wq.to(device=self.W_q1.weight.device, dtype=self.W_q1.weight.dtype))

            wk = _adapt(w_k, self.W_k1.weight.shape)
            if wk is not None:
                self.W_k1.weight.data.copy_(wk.to(device=self.W_k1.weight.device, dtype=self.W_k1.weight.dtype))

            wv = _adapt(w_v, self.W_v.weight.shape)
            if wv is not None:
                self.W_v.weight.data.copy_(wv.to(device=self.W_v.weight.device, dtype=self.W_v.weight.dtype))

            if w_o is not None:
                wo = _adapt(w_o, self.out_proj.weight.shape)
                if wo is not None:
                    self.out_proj.weight.data.copy_(
                        wo.to(
                            device=self.out_proj.weight.device,
                            dtype=self.out_proj.weight.dtype,
                        )
                    )
                if b_o is not None and self.out_proj.bias is not None:
                    m = min(self.out_proj.bias.numel(), b_o.numel())
                    self.out_proj.bias.data.zero_()
                    self.out_proj.bias.data[:m].copy_(
                        b_o[:m].to(
                            device=self.out_proj.bias.device,
                            dtype=self.out_proj.bias.dtype,
                        )
                    )

            self.W_q2.weight.data.copy_(self.W_q1.weight.data)
            self.W_k2.weight.data.copy_(self.W_k1.weight.data)

    @staticmethod
    def _prepare_valid_mask(
        attention_mask: torch.Tensor | None,
        B: int,
        N_kv: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None
        if attention_mask.dim() == 2:
            if attention_mask.dtype == torch.bool:
                return attention_mask
            if attention_mask.dtype.is_floating_point:
                return attention_mask > -1e4
            return attention_mask > 0
        if attention_mask.dim() == 3:
            if attention_mask.dtype == torch.bool:
                return attention_mask.any(dim=1)
            elif attention_mask.dtype.is_floating_point:
                return (attention_mask > -1e4).any(dim=1)
            return (attention_mask > 0).any(dim=1)
        if attention_mask.dim() == 4:
            if attention_mask.dtype == torch.bool:
                v = attention_mask
            elif attention_mask.dtype.is_floating_point:
                v = attention_mask > -1e4
            else:
                v = attention_mask > 0
            return v.any(dim=-2).squeeze(1)
        raise ValueError(f"Unsupported attention_mask dim: {attention_mask.dim()}")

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
        layer_idx: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if encoder_hidden_states is not None:
            raise NotImplementedError("HymbaTransXBlock does not support cross-attention.")

        x = hidden_states if hidden_states is not None else kwargs.get("query", kwargs.get("x"))
        if x is None and len(args) > 0:
            x = args[0]
        if x is None:
            raise ValueError("HymbaTransXBlock.forward: no input tensor provided.")

        is_causal = bool(
            kwargs.get("is_causal", False)
            or kwargs.get("causal", False)
            or getattr(self, "is_decoder", False)
            or getattr(self, "is_causal", False)
        )
        if is_causal:
            self.is_decoder = True
            self.is_causal = True
            if hasattr(self, "mamba") and self.mamba is not None and hasattr(self.mamba, "is_decoder"):
                self.mamba.is_decoder = True

        B, L, D = x.shape
        device = x.device

        q1 = self.W_q1(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k1 = self.W_k1(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        q2 = self.W_q2(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k2 = self.W_k2(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.W_v(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        past_k1 = past_v = None
        past_k2 = None
        past_len = 0
        if past_key_value is not None:
            if isinstance(past_key_value, (tuple, list)):
                if len(past_key_value) >= 3:
                    past_k1, past_v, past_k2 = (
                        past_key_value[0],
                        past_key_value[1],
                        past_key_value[2],
                    )
                elif len(past_key_value) >= 2:
                    past_k1, past_v = past_key_value[0], past_key_value[1]
            elif hasattr(past_key_value, "key_cache") and past_key_value.key_cache:
                idx = min(layer_idx, len(past_key_value.key_cache) - 1)
                past_k1 = past_key_value.key_cache[idx]
                past_v = past_key_value.value_cache[idx]

        if past_k1 is not None:
            past_len = past_k1.shape[2]
            k1_cat = torch.cat([past_k1, k1], dim=2)
            v_cat = torch.cat([past_v, v], dim=2)
            k2_cat = torch.cat([past_k2, k2], dim=2) if past_k2 is not None else k2
        else:
            k1_cat = k1
            v_cat = v
            k2_cat = k2

        N_kv = k1_cat.shape[2]

        if self.use_rope:
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos = cos[..., past_len : past_len + L, :]
                sin = sin[..., past_len : past_len + L, :]
                q1, k1_cat = apply_rotary_pos_emb(q1, k1_cat, cos, sin)
                q2, k2_cat = apply_rotary_pos_emb(q2, k2_cat, cos, sin)
            elif self.rope is not None:
                q1 = self.rope(q1, past_len=past_len)
                k1_cat = self.rope(k1_cat, past_len=0)
                q2 = self.rope(q2, past_len=past_len)
                k2_cat = self.rope(k2_cat, past_len=0)

        k1_kv, k2_kv, v_kv = k1_cat, k2_cat, v_cat

        if self.kv_repeat > 1:
            k1_cat = repeat_kv(k1_cat, self.kv_repeat)
            k2_cat = repeat_kv(k2_cat, self.kv_repeat)
            v_cat = repeat_kv(v_cat, self.kv_repeat)

        scale = 1.0 / math.sqrt(max(int(self.head_dim), 1))
        eff_mask = encoder_attention_mask if encoder_hidden_states is not None else attention_mask
        valid_mask = self._prepare_valid_mask(eff_mask, B, N_kv, device)
        lam = torch.sigmoid(self.diff_lambda)

        hm = None
        if head_mask is not None:
            if head_mask.dim() == 1:
                hm = head_mask.view(1, -1, 1, 1)
            elif head_mask.dim() == 2:
                hm = head_mask.unsqueeze(-1).unsqueeze(-1)
            elif head_mask.dim() == 3:
                hm = head_mask[:, :, :1].unsqueeze(-1)
            else:
                hm = head_mask

        diff_attn = None
        if not output_attentions and L > 64:
            chunk_size = 64
            a_chunks = []
            for start in range(0, L, chunk_size):
                end = min(start + chunk_size, L)
                q1_c = q1[:, :, start:end]
                q2_c = q2[:, :, start:end]
                k_end = min(N_kv, past_len + end) if self.is_decoder else N_kv
                k1_c = k1_cat[:, :, :k_end]
                k2_c = k2_cat[:, :, :k_end]
                v_c = v_cat[:, :, :k_end]

                s1_c = torch.matmul(q1_c.float(), k1_c.float().transpose(-2, -1)) * scale
                s2_c = torch.matmul(q2_c.float(), k2_c.float().transpose(-2, -1)) * scale

                if self.is_decoder:
                    abs_q = (past_len + torch.arange(start, end, device=device)).unsqueeze(1)
                    abs_k = torch.arange(k_end, device=device).unsqueeze(0)
                    causal = (abs_k <= abs_q).unsqueeze(0).unsqueeze(0)
                    s1_c = s1_c.masked_fill(~causal, -1e4)
                    s2_c = s2_c.masked_fill(~causal, -1e4)

                if valid_mask is not None:
                    vm_c = ~valid_mask[:, None, None, :k_end].bool()
                    s1_c = s1_c.masked_fill(vm_c, -1e4)
                    s2_c = s2_c.masked_fill(vm_c, -1e4)

                s1_c = torch.nan_to_num(s1_c, nan=-1e4, posinf=1e4, neginf=-1e4)
                s2_c = torch.nan_to_num(s2_c, nan=-1e4, posinf=1e4, neginf=-1e4)

                a1_c = F.softmax(s1_c, dim=-1)
                a2_c = F.softmax(s2_c, dim=-1)

                da_c = F.relu(a1_c - lam * a2_c)
                den_c = da_c.sum(dim=-1, keepdim=True)
                da_c = torch.where(den_c <= 1e-7, a1_c, da_c / (den_c + 1e-7))
                da_c = self.dropout(da_c).to(v_c.dtype)
                if hm is not None:
                    da_c = da_c * hm.to(da_c.dtype)
                a_chunks.append(torch.matmul(da_c, v_c))

            A_out = torch.cat(a_chunks, dim=2).transpose(1, 2).contiguous().view(B, L, self.all_head_size)
        else:
            scores1 = torch.matmul(q1.float(), k1_cat.float().transpose(-2, -1).contiguous()) * scale
            scores2 = torch.matmul(q2.float(), k2_cat.float().transpose(-2, -1).contiguous()) * scale

            if self.is_decoder:
                if past_len > 0:
                    abs_q = (past_len + torch.arange(L, device=device)).unsqueeze(1)
                    abs_k = torch.arange(N_kv, device=device).unsqueeze(0)
                    causal = abs_k <= abs_q
                else:
                    causal = torch.tril(torch.ones(L, N_kv, device=device, dtype=torch.bool))
                scores1 = scores1.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e4)
                scores2 = scores2.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e4)

            if valid_mask is not None:
                scores1 = scores1.masked_fill(~valid_mask[:, None, None, :].bool(), -1e4)
                scores2 = scores2.masked_fill(~valid_mask[:, None, None, :].bool(), -1e4)

            scores1 = torch.nan_to_num(scores1, nan=-1e4, posinf=1e4, neginf=-1e4)
            scores2 = torch.nan_to_num(scores2, nan=-1e4, posinf=1e4, neginf=-1e4)

            attn1 = F.softmax(scores1, dim=-1)
            attn2 = F.softmax(scores2, dim=-1)

            diff_attn = F.relu(attn1 - lam * attn2)
            denom = diff_attn.sum(dim=-1, keepdim=True)
            zero_mask = denom <= 1e-7
            diff_attn = torch.where(zero_mask, attn1, diff_attn / (denom + 1e-7))
            diff_attn = self.dropout(diff_attn).to(v_cat.dtype)

            if hm is not None:
                diff_attn = diff_attn * hm.to(diff_attn.dtype)

            A_out = torch.matmul(diff_attn, v_cat).transpose(1, 2).contiguous().view(B, L, self.all_head_size)

        M_out = None
        if self.mamba is not None:
            if x.requires_grad:
                from torch.utils.checkpoint import checkpoint

                def _run_mamba(h, m):
                    return self.mamba(h, attention_mask=m)[0]

                if self.is_decoder:
                    M_out = checkpoint(_run_mamba, x, attention_mask, use_reentrant=False)
                else:
                    x_rev = torch.flip(x, dims=[1])
                    mf = checkpoint(_run_mamba, x, attention_mask, use_reentrant=False)
                    mb = checkpoint(_run_mamba, x_rev, attention_mask, use_reentrant=False)
                    M_out = 0.5 * (mf + torch.flip(mb, dims=[1]))
            else:
                if self.is_decoder:
                    mamba_res = self.mamba(x, attention_mask=attention_mask)
                    M_out = mamba_res[0] if isinstance(mamba_res, tuple) else mamba_res
                else:
                    x_rev = torch.flip(x, dims=[1])
                    mamba_fwd = self.mamba(x, attention_mask=attention_mask)
                    mamba_bwd = self.mamba(x_rev, attention_mask=attention_mask)
                    mf = mamba_fwd[0] if isinstance(mamba_fwd, tuple) else mamba_fwd
                    mb = mamba_bwd[0] if isinstance(mamba_bwd, tuple) else mamba_bwd
                    M_out = 0.5 * (mf + torch.flip(mb, dims=[1]))

        try:
            from neuralops.ops.triton.sliding_window import fused_hymba_meta_token_mix_triton

            combined = fused_hymba_meta_token_mix_triton(A_out, M_out if self.mamba is not None else None, self.alpha)
        except Exception:
            if M_out is not None:
                alpha = torch.sigmoid(self.alpha).view(1, 1, -1)
                combined = alpha * A_out + (1.0 - alpha) * M_out
            else:
                combined = A_out

        if self.is_nested_encoder:
            out = combined
        else:
            out = self.out_proj(combined)

        out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)

        present_key_value = (k1_kv, v_kv, k2_kv) if self.is_decoder else None

        if self.is_decoder:
            if output_attentions:
                return out, present_key_value, diff_attn
            return out, present_key_value
        else:
            if output_attentions:
                return out, diff_attn
            return out, None


def inject_hymba_transx(
    layer: Any = None,
    model: Any = None,
    model_config: Any = None,
    comp_config: Any = None,
    layer_idx: int = 0,
    total_layers: int = 12,
    old_attn: nn.Module | None = None,
    _depth: int = 0,
    **kwargs: Any,
) -> Any | None:
    if _depth > 8:
        logger.warning("inject_hymba_transx: max recursion depth exceeded, aborting.")
        return None

    target = layer if layer is not None else model
    if target is None:
        return None

    cfg = model_config or getattr(target, "config", None)

    layer_list = None
    if hasattr(target, "distilbert") and hasattr(target.distilbert, "transformer"):
        layer_list = target.distilbert.transformer.layer
    elif hasattr(target, "roberta") and hasattr(target.roberta, "encoder"):
        layer_list = target.roberta.encoder.layer
    elif hasattr(target, "bert") and hasattr(target.bert, "encoder"):
        layer_list = target.bert.encoder.layer
    elif hasattr(target, "transformer") and hasattr(target.transformer, "h"):
        layer_list = target.transformer.h
    elif hasattr(target, "model") and hasattr(target.model, "layers"):
        layer_list = target.model.layers
    elif hasattr(target, "encoder") and hasattr(target.encoder, "layer"):
        layer_list = target.encoder.layer
    elif hasattr(target, "layers") and isinstance(target.layers, (nn.ModuleList, list)):
        layer_list = target.layers

    if layer_list is not None:
        num_injected = 0
        tot = len(layer_list)
        for idx, lyr in enumerate(layer_list):
            res = inject_hymba_transx(
                layer=lyr,
                model_config=cfg,
                comp_config=comp_config,
                layer_idx=idx,
                total_layers=tot,
                _depth=_depth + 1,
                **kwargs,
            )
            if res is not None:
                num_injected += 1
        return target if num_injected > 0 else None

    try:
        src = old_attn
        if src is None:
            for attr in ("attention", "attn", "self_attn", "self"):
                if hasattr(target, attr):
                    cand = getattr(target, attr)
                    if cand is not None:
                        src = getattr(cand, "self", cand)
                        break
        if src is None:
            return None

        if isinstance(src, HymbaTransXBlock):
            return None
        if "HymbaTransX" in src.__class__.__name__:
            return None
        inner = getattr(src, "inner", None)
        if isinstance(inner, HymbaTransXBlock):
            return None
        wrapped = getattr(src, "_wrapped_attention", None)
        if isinstance(wrapped, HymbaTransXBlock):
            return None

        if cfg is None and hasattr(target, "config"):
            cfg = target.config
        if cfg is None and hasattr(src, "config"):
            cfg = src.config

        new_attn = HymbaTransXBlock(
            config=cfg,
            comp_config=comp_config,
            old_attn=src,
            **kwargs,
        )

        if hasattr(target, "attention"):
            if hasattr(target.attention, "self"):
                target.attention.self = new_attn
                new_attn.is_nested_encoder = True
            else:
                target.attention = new_attn
                new_attn.is_nested_encoder = False
        elif hasattr(target, "self"):
            target.self = new_attn
            new_attn.is_nested_encoder = True
        elif hasattr(target, "attn"):
            target.attn = new_attn
            new_attn.is_nested_encoder = False
        elif hasattr(target, "self_attn"):
            target.self_attn = new_attn
            new_attn.is_nested_encoder = False

        return new_attn
    except Exception as e:
        logger.exception("inject_hymba_transx failed at layer %d: %s", layer_idx, e)
        return None
