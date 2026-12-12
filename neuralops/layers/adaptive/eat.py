#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
EAT: Efficient Attention Transformer with Progressive Token Pruning

Combines progressive token pruning with efficient self-attention to reduce quadratic sequence overhead.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb
from neuralops.core.attention_utils import broadcast_cos_sin as _broadcast_cos_sin
from neuralops.core.attention_utils import safe_mask_value as _safe_mask_value
from neuralops.core.base import BaseAttention
from neuralops.core.registry import ATTENTION_REGISTRY
from neuralops.core.utils.gqa import repeat_kv

try:
    from neuralops.layers.adaptive.progressive_token_pruning import ProgressiveTokenPruning
except ImportError:
    ProgressiveTokenPruning = None

logger = logging.getLogger(__name__)


@ATTENTION_REGISTRY.register("eat", supports_causal=True, supports_bidirectional=True, supports_gqa=True)
@ATTENTION_REGISTRY.register(
    "eat_attention", is_alias=True, supports_causal=True, supports_bidirectional=True, supports_gqa=True
)
class EATBlock(BaseAttention):
    """EATBlock neural operator.

    EAT: Efficient Attention Transformer with Progressive Token Pruning.

    Attributes:
        supports_causal (bool): Whether causal autoregressive masking is supported.
        is_custom_attention (bool): Flag indicating specialized non-standard attention mechanics.
    """

    is_custom_attention: bool = True

    def __init__(
        self,
        config: Any | None = None,
        rank: int | None = 64,
        d_model: int | Any = 768,
        n_heads: int = 12,
        prune_layer: Any | None = None,
        pretrained_attn: nn.Module | None = None,
        old_attn: nn.Module | None = None,
        comp_config: Any | None = None,
        layer_id: int | None = None,
        layer_idx: int | None = None,
        **kwargs: Any,
    ) -> None:
        source_attn = pretrained_attn if pretrained_attn is not None else old_attn

        cfg_obj = getattr(config, "text_config", config) if config is not None else None
        hidden_size = getattr(cfg_obj, "hidden_size", None) if cfg_obj is not None else None
        num_heads = getattr(cfg_obj, "num_attention_heads", None) if cfg_obj is not None else None

        if hidden_size is None and source_attn is not None:
            for cand in ("q_lin", "query", "q_proj", "c_attn", "qkv"):
                mod = getattr(source_attn, cand, None)
                if mod is not None and hasattr(mod, "weight"):
                    w = mod.weight
                    hidden_size = w.shape[1] if w.ndim == 2 else None
                    break
                if isinstance(mod, torch.Tensor) and mod.ndim == 2:
                    hidden_size = mod.shape[1]
                    break

        if hidden_size is None:
            hidden_size = kwargs.get(
                "hidden_size",
                kwargs.get("d_model", d_model if isinstance(d_model, int) else 768),
            )
        if num_heads is None:
            num_heads = kwargs.get(
                "num_attention_heads",
                kwargs.get("num_heads", kwargs.get("n_heads", n_heads)),
            )

        try:
            super().__init__(config, rank if rank is not None else 64)
        except TypeError:
            super().__init__(config)

        self.d_model = int(hidden_size)
        self.dim = self.d_model
        self.n_heads = int(num_heads)
        self.num_heads = self.n_heads

        cfg_kv = None
        if config is not None:
            cfg_kv = getattr(
                config,
                "num_key_value_heads",
                getattr(config, "num_kv_heads", None),
            )
        if cfg_kv is None:
            cfg_kv = kwargs.get("num_kv_heads", kwargs.get("num_key_value_heads", None))
        if cfg_kv is None and source_attn is not None:
            cfg_kv = getattr(
                source_attn,
                "num_key_value_heads",
                getattr(source_attn, "num_kv_heads", None),
            )
            if cfg_kv is None:
                for k_name in ("k_proj", "k_lin", "key"):
                    mod = getattr(source_attn, k_name, None)
                    if mod is not None and hasattr(mod, "weight") and getattr(mod.weight, "ndim", 0) == 2:
                        hd_cand = getattr(source_attn, "head_dim", getattr(config, "head_dim", 0)) or (
                            self.dim // max(1, self.num_heads)
                        )
                        if hd_cand > 0:
                            cfg_kv = max(1, mod.weight.shape[0] // hd_cand)
                            break
        if cfg_kv is None:
            cfg_kv = self.num_heads
        self.num_kv_heads = max(1, min(int(cfg_kv), self.num_heads))
        self.kv_repeat = max(1, self.num_heads // self.num_kv_heads)

        cfg_hd = getattr(config, "head_dim", None) if config else None
        self.head_dim = int(cfg_hd or kwargs.get("head_dim") or (self.dim // max(1, self.num_heads)))

        self.all_head_size = self.num_heads * self.head_dim
        self.kv_head_size = self.num_kv_heads * self.head_dim

        resolved_layer_id = (
            layer_id
            if layer_id is not None
            else (layer_idx if layer_idx is not None else kwargs.get("layer_id", kwargs.get("layer_idx", 0)))
        )
        self.layer_idx = int(resolved_layer_id)

        self.lora_rank = int(
            getattr(
                config,
                "lora_rank",
                (
                    getattr(comp_config, "lora_rank", kwargs.get("lora_rank", 16))
                    if comp_config is not None
                    else kwargs.get("lora_rank", 16)
                ),
            )
        )
        self.lora_alpha = float(
            getattr(
                config,
                "lora_alpha",
                (
                    getattr(
                        comp_config,
                        "lora_alpha",
                        kwargs.get("lora_alpha", 32.0),
                    )
                    if comp_config is not None
                    else kwargs.get("lora_alpha", 32.0)
                ),
            )
        )
        self.freeze_base = self.lora_rank > 0

        model_type = str(getattr(config, "model_type", "") if config else "").lower()
        is_dec = False
        if config is not None:
            is_dec = bool(getattr(config, "is_decoder", False) or getattr(config, "is_causal", False))
        if any(
            model_type.startswith(p)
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
        ):
            is_dec = True
        if kwargs.get("is_decoder", False) or kwargs.get("is_causal", False):
            is_dec = True
        if source_attn is not None:
            if getattr(source_attn, "is_decoder", False) or hasattr(source_attn, "c_attn"):
                is_dec = True
        self.is_decoder = bool(is_dec)
        self.is_causal = self.is_decoder

        self.is_nested_encoder = False

        self.q_lin = LoRALinear(
            self.dim,
            self.all_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.k_lin = LoRALinear(
            self.dim,
            self.kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.v_lin = LoRALinear(
            self.dim,
            self.kv_head_size,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )
        self.out_lin = LoRALinear(
            self.all_head_size,
            self.dim,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=self.freeze_base,
        )

        dropout_p = 0.1
        if config is not None:
            dropout_p = float(
                getattr(
                    config,
                    "dropout",
                    getattr(config, "attention_probs_dropout_prob", 0.1),
                )
            )
        elif comp_config is not None:
            dropout_p = float(getattr(comp_config, "dropout", 0.1))
        self.dropout = nn.Dropout(dropout_p)

        self.prune_layer: Any | None = None
        if prune_layer is not None:
            self.prune_layer = prune_layer
        else:
            enable_pruning = False
            keep_ratio = None
            if config is not None:
                enable_pruning = bool(getattr(config, "enable_pruning", False))
                keep_ratio = getattr(config, "keep_ratio", None)
            if comp_config is not None:
                enable_pruning = bool(getattr(comp_config, "enable_pruning", enable_pruning))
                if getattr(comp_config, "keep_ratio", None) is not None:
                    keep_ratio = getattr(comp_config, "keep_ratio", None)
            if kwargs.get("enable_pruning", False):
                enable_pruning = True
            if kwargs.get("keep_ratio") is not None:
                keep_ratio = kwargs["keep_ratio"]

            if enable_pruning and ProgressiveTokenPruning is not None:
                effective_ratio = float(keep_ratio) if keep_ratio is not None else 0.7
                try:
                    self.prune_layer = ProgressiveTokenPruning(
                        config=config,
                        comp_config=comp_config,
                        keep_ratio=effective_ratio,
                        layer_id=self.layer_idx,
                        layer_idx=self.layer_idx,
                    )
                except Exception as e:
                    logger.debug("EAT: ProgressiveTokenPruning not created: %s", e)
                    self.prune_layer = None

        self.rotary_emb = getattr(source_attn, "rotary_emb", None) if source_attn is not None else None
        self.comp_config = comp_config

        self._orig_storage_bytes = 0
        self._comp_storage_bytes = 0

        if source_attn is not None:
            self.copy_weights(source_attn)

    @property
    def query(self):
        return self.q_lin

    @property
    def key(self):
        return self.k_lin

    @property
    def value(self):
        return self.v_lin

    @property
    def dense(self):
        return self.out_lin

    @property
    def o_proj(self):
        return self.out_lin

    @property
    def out_proj(self):
        return self.out_lin

    @property
    def q_proj(self):
        return self.q_lin

    @property
    def k_proj(self):
        return self.k_lin

    @property
    def v_proj(self):
        return self.v_lin

    @property
    def c_proj(self):
        return self.out_lin

    def copy_weights(self, pretrained_attn: nn.Module) -> None:
        if pretrained_attn is None:
            return

        try:
            for p in pretrained_attn.parameters():
                self._orig_storage_bytes += p.numel() * p.element_size()
        except Exception:
            # allowed-swallow: best-effort-telemetry
            pass

        cls_name = pretrained_attn.__class__.__name__
        has_out_lin = any(hasattr(pretrained_attn, a) for a in ("out_lin", "c_proj", "o_proj", "out_proj", "dense"))
        is_nested = False
        if (
            (
                hasattr(pretrained_attn, "self")
                and hasattr(pretrained_attn.self, "query")
                and hasattr(pretrained_attn, "output")
                and hasattr(pretrained_attn.output, "dense")
            )
            or (
                cls_name
                in (
                    "BertSelfAttention",
                    "RobertaSelfAttention",
                    "XLMRobertaSelfAttention",
                    "ElectraSelfAttention",
                    "DebertaSelfAttention",
                )
                or (cls_name.endswith("SelfAttention") and "distil" not in cls_name.lower())
            )
            and not has_out_lin
        ):
            is_nested = True
        self.is_nested_encoder = bool(is_nested)

        if hasattr(pretrained_attn, "rotary_emb") and pretrained_attn.rotary_emb is not None:
            self.rotary_emb = pretrained_attn.rotary_emb

        extracted: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {
            "q": (None, None),
            "k": (None, None),
            "v": (None, None),
            "o": (None, None),
        }

        def _unwrap(m):
            return getattr(m, "base_layer", m)

        if hasattr(pretrained_attn, "c_attn") and pretrained_attn.c_attn is not None:
            c_attn_mod = pretrained_attn.c_attn
            if hasattr(c_attn_mod, "merge") and callable(c_attn_mod.merge) and not getattr(c_attn_mod, "merged", False):
                try:
                    c_attn_mod.merge()
                except Exception as e:
                    logger.debug("c_attn merge skipped: %s", e)
            base_c = _unwrap(c_attn_mod)
            c_w = getattr(base_c, "weight", getattr(c_attn_mod, "weight", None))
            if c_w is not None:
                c_w = c_w.data.clone()
                is_conv = (
                    c_attn_mod.__class__.__name__ == "Conv1D"
                    or base_c.__class__.__name__ == "Conv1D"
                    or hasattr(c_attn_mod, "nf")
                    or hasattr(base_c, "nf")
                    or (c_w.ndim == 2 and c_w.shape[0] < c_w.shape[1])
                )
                if is_conv:
                    c_w = c_w.t().contiguous()
                split = c_w.size(0) // 3
                bias_mod = getattr(base_c, "bias", getattr(c_attn_mod, "bias", None))
                c_b = bias_mod.data.clone() if bias_mod is not None else None
                extracted["q"] = (
                    c_w[:split],
                    c_b[:split] if c_b is not None else None,
                )
                extracted["k"] = (
                    c_w[split : 2 * split],
                    c_b[split : 2 * split] if c_b is not None else None,
                )
                extracted["v"] = (
                    c_w[2 * split :],
                    c_b[2 * split :] if c_b is not None else None,
                )

            if hasattr(pretrained_attn, "c_proj") and pretrained_attn.c_proj is not None:
                c_proj_mod = pretrained_attn.c_proj
                if (
                    hasattr(c_proj_mod, "merge")
                    and callable(c_proj_mod.merge)
                    and not getattr(c_proj_mod, "merged", False)
                ):
                    try:
                        c_proj_mod.merge()
                    except Exception as e:
                        logger.debug("c_proj merge skipped: %s", e)
                base_o = _unwrap(c_proj_mod)
                o_w = getattr(base_o, "weight", getattr(c_proj_mod, "weight", None))
                if o_w is not None:
                    o_w = o_w.data.clone()
                    is_conv_o = (
                        c_proj_mod.__class__.__name__ == "Conv1D"
                        or base_o.__class__.__name__ == "Conv1D"
                        or hasattr(c_proj_mod, "nf")
                        or hasattr(base_o, "nf")
                        or (o_w.ndim == 2 and o_w.shape[0] < o_w.shape[1])
                    )
                    if is_conv_o:
                        o_w = o_w.t().contiguous()
                    bias_o = getattr(base_o, "bias", getattr(c_proj_mod, "bias", None))
                    extracted["o"] = (
                        o_w,
                        bias_o.data.clone() if bias_o is not None else None,
                    )

        elif hasattr(pretrained_attn, "self") and hasattr(pretrained_attn.self, "query"):
            s = pretrained_attn.self
            for key, sub in (("q", "query"), ("k", "key"), ("v", "value")):
                m = getattr(s, sub, None)
                if m is not None and hasattr(m, "weight"):
                    b = getattr(m, "bias", None)
                    extracted[key] = (
                        m.weight.data.clone(),
                        b.data.clone() if b is not None else None,
                    )
            if hasattr(pretrained_attn, "output") and hasattr(pretrained_attn.output, "dense"):
                d = pretrained_attn.output.dense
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
                for name in names:
                    if hasattr(pretrained_attn, name):
                        m = getattr(pretrained_attn, name)
                        if hasattr(m, "weight"):
                            b = getattr(m, "bias", None)
                            extracted[key] = (
                                m.weight.data.clone(),
                                b.data.clone() if b is not None else None,
                            )
                            break

        missing = [k for k, (w, _) in extracted.items() if w is None and (k != "o" or not self.is_nested_encoder)]
        if missing:
            try:
                from neuralops.core.adapters import UniversalAdapter

                adapter = UniversalAdapter()
                for k in missing:
                    w, b = adapter.get_weight_bias(pretrained_attn, k)
                    if w is not None:
                        extracted[k] = (
                            w.clone(),
                            b.clone() if b is not None else None,
                        )
            except Exception as e:
                logger.debug("UniversalAdapter fallback failed: %s", e)

        missing_after = [k for k, (w, _) in extracted.items() if w is None and (k != "o" or not self.is_nested_encoder)]
        if missing_after:
            raise RuntimeError(
                f"EATBlock copy_weights: missing {missing_after} from {pretrained_attn.__class__.__name__}"
            )

        def _orient(w, in_dim):
            if w.dim() == 2 and w.shape[1] != in_dim and w.shape[0] == in_dim:
                return w.t().contiguous()
            return w

        with torch.no_grad():
            for key, target in (
                ("q", self.q_lin),
                ("k", self.k_lin),
                ("v", self.v_lin),
                ("o", self.out_lin),
            ):
                w, b = extracted[key]
                if w is None:
                    if key == "o" and self.is_nested_encoder:
                        nn.init.eye_(target.weight)
                        if target.bias is not None:
                            nn.init.zeros_(target.bias)
                    continue

                if w.ndim != 2:
                    w = w.reshape(w.size(0), -1)
                if w.shape != target.weight.shape and w.t().contiguous().shape == target.weight.shape:
                    w = w.t().contiguous()

                if key in ("k", "v") and w.size(0) < target.weight.size(0) and target.weight.size(0) % w.size(0) == 0:
                    exp_factor = target.weight.size(0) // w.size(0)
                    w = w.repeat_interleave(exp_factor, dim=0)
                    if (
                        b is not None
                        and getattr(target, "bias", None) is not None
                        and target.bias.numel() % b.numel() == 0
                    ):
                        b = b.repeat_interleave(target.bias.numel() // b.numel())

                out_d = min(target.weight.size(0), w.size(0))
                in_d = min(target.weight.size(1), w.size(1))
                with torch.no_grad():
                    target.weight.data.zero_()
                    target.weight.data[:out_d, :in_d].copy_(
                        w[:out_d, :in_d].to(target.weight.device, target.weight.dtype)
                    )

                    if b is not None and target.bias is not None:
                        mb = min(target.bias.numel(), b.numel())
                        target.bias.data.zero_()
                        target.bias.data[:mb].copy_(b[:mb].to(target.bias.device, target.bias.dtype))
                    elif target.bias is not None:
                        nn.init.zeros_(target.bias)

                n = float(torch.linalg.norm(target.weight.data.float()).item())
                if n < 1e-4:
                    logger.warning("EAT: weight for '%s' near-zero norm (%.2e)", key, n)

                if self.freeze_base:
                    target.freeze_base_weights()

        try:
            for m in (self.q_lin, self.k_lin, self.v_lin, self.out_lin):
                for p in m.parameters():
                    self._comp_storage_bytes += p.numel() * p.element_size()
        except Exception:
            # allowed-swallow: best-effort-telemetry
            pass

    @classmethod
    def from_distilbert_pretrained(cls, old_attn, model_config=None, **kwargs):
        return cls(config=model_config, pretrained_attn=old_attn, **kwargs)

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
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()

        B, L, D = hidden_states.shape
        dtype_in = hidden_states.dtype

        is_cross = encoder_hidden_states is not None
        kv_input = encoder_hidden_states if is_cross else hidden_states

        q = self.q_lin(hidden_states).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_lin(kv_input).view(B, kv_input.shape[1], self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_lin(kv_input).view(B, kv_input.shape[1], self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if past_key_value is not None and not is_cross:
            if isinstance(past_key_value, (tuple, list)):
                past_len = past_key_value[0].shape[-2]
            elif hasattr(past_key_value, "get_usable_length"):
                past_len = past_key_value.get_usable_length(L, self.layer_idx)

        if position_embeddings is None:
            position_embeddings = kwargs.get("position_embeddings")

        if position_embeddings is not None and not is_cross:
            cos, sin = position_embeddings
            cos_shifted = cos[..., past_len : past_len + L, :] if cos.shape[-2] >= past_len + L else cos
            sin_shifted = sin[..., past_len : past_len + L, :] if sin.shape[-2] >= past_len + L else sin
            q, k = apply_rotary_pos_emb(q, k, cos_shifted, sin_shifted, position_ids)
        elif self.rotary_emb is not None and not is_cross:
            try:
                cos_, sin_ = self.rotary_emb(k, seq_len=past_len + L)
                if cos_.shape[-2] >= past_len + L:
                    cos_ = cos_[..., past_len : past_len + L, :]
                    sin_ = sin_[..., past_len : past_len + L, :]
                q, k = apply_rotary_pos_emb(q, k, cos_, sin_)
            except Exception as e:
                logger.debug("EAT: rotary apply failed: %s", e)

        if past_key_value is not None and not is_cross:
            if hasattr(past_key_value, "update"):
                k, v = past_key_value.update(k, v, self.layer_idx, {"use_cache": True})
            elif isinstance(past_key_value, (tuple, list)):
                k = torch.cat([past_key_value[0], k], dim=-2)
                v = torch.cat([past_key_value[1], v], dim=-2)

        present_key_value = (k, v) if (not is_cross and kwargs.get("use_cache", True)) else None
        kv_len = k.shape[-2]

        if k.shape[1] != q.shape[1]:
            if q.shape[1] % k.shape[1] == 0:
                rep = q.shape[1] // k.shape[1]
                k = repeat_kv(k, rep)
                v = repeat_kv(v, rep)
            else:
                rep = math.ceil(q.shape[1] / k.shape[1])
                k = repeat_kv(k, rep)[:, : q.shape[1], :, :]
                v = repeat_kv(v, rep)[:, : q.shape[1], :, :]

        eff_mask = (
            encoder_attention_mask
            if is_cross
            else (attention_mask if attention_mask is not None else kwargs.get("mask", kwargs.get("attention_mask")))
        )
        is_causal_mask = False
        if eff_mask is not None and eff_mask.dim() == 4 and eff_mask.shape[-1] > 1:
            if eff_mask.dtype == torch.bool:
                is_causal_mask = bool((~eff_mask[..., 0, -1]).any().item())
            elif eff_mask.is_floating_point():
                is_causal_mask = bool((eff_mask[..., 0, -1] < -1.0).any().item())
        is_causal = bool(
            (
                self.is_decoder
                or getattr(self, "is_causal", False)
                or kwargs.get("is_causal", False)
                or kwargs.get("is_decoder", False)
                or kwargs.get("causal", False)
                or is_causal_mask
            )
            and not is_cross
            and L > 1
        )

        attn_mask_combined: torch.Tensor | None = None
        if eff_mask is not None or is_causal:
            if eff_mask is not None:
                if eff_mask.dim() == 2:
                    attn_mask_combined = (eff_mask > 0)[:, None, None, :]
                elif eff_mask.dim() == 3:
                    attn_mask_combined = (eff_mask > -1e4)[:, None, :, :]
                elif eff_mask.dim() == 4:
                    attn_mask_combined = eff_mask > -1e4

            if is_causal:
                causal = torch.tril(
                    torch.ones(L, kv_len, device=hidden_states.device, dtype=torch.bool), diagonal=kv_len - L
                )[None, None, :, :]

                if attn_mask_combined is not None:
                    attn_mask_combined = attn_mask_combined & causal
                else:
                    attn_mask_combined = causal

        scale = 1.0 / math.sqrt(max(int(self.head_dim), 1))
        mask_val = _safe_mask_value(dtype_in)
        probs, _sdpa_out = None, None

        use_sdpa = (attn_mask_combined is None) and (not output_attentions)

        if use_sdpa:
            _is_causal = is_causal and (L == kv_len)

            _sdpa_out = F.scaled_dot_product_attention(
                q.to(dtype_in),
                k.to(dtype_in),
                v.to(dtype_in),
                is_causal=_is_causal,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            _sdpa_out = _sdpa_out.to(dtype_in)
        else:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale

            if attn_mask_combined is not None:
                mask_tensor = torch.tensor(mask_val, dtype=scores.dtype, device=scores.device)
                scores = scores.masked_fill(~attn_mask_combined, mask_tensor)

            scores = torch.nan_to_num(scores, nan=mask_val, posinf=1e4, neginf=mask_val)

            m = scores.amax(dim=-1, keepdim=True)
            m_safe = torch.where(m < -1e3, torch.zeros_like(m), m)
            exp_s = torch.exp((scores - m_safe).clamp(max=0.0))
            probs = (exp_s / exp_s.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(dtype_in)
            probs = self.dropout(probs)

        if head_mask is not None:
            hm = head_mask.to(dtype_in)
            if hm.dim() == 1:
                hm = hm.view(1, -1, 1, 1)
            elif hm.dim() == 2:
                if hm.shape[-1] != self.num_heads:
                    if hm.shape[-1] > self.num_heads:
                        hm = hm[:, : self.num_heads]
                    else:
                        pad = torch.ones(hm.shape[0], self.num_heads - hm.shape[-1], device=hm.device, dtype=hm.dtype)
                        hm = torch.cat([hm, pad], dim=-1)
                hm = hm.view(hm.shape[0], hm.shape[1], 1, 1)
            elif hm.dim() == 3:
                hm = hm.unsqueeze(1)
            elif hm.dim() == 4:
                if hm.shape[1] != self.num_heads and hm.shape[1] != 1:
                    if hm.shape[1] > self.num_heads:
                        hm = hm[:, : self.num_heads]
                    else:
                        pad = torch.ones(
                            hm.shape[0],
                            self.num_heads - hm.shape[1],
                            *hm.shape[2:],
                            device=hm.device,
                            dtype=hm.dtype,
                        )
                        hm = torch.cat([hm, pad], dim=1)

            if probs is not None:
                probs = probs * hm
                context = torch.matmul(probs.to(v.dtype), v)
            else:
                _sdpa_out = _sdpa_out * hm
                context = _sdpa_out
        else:
            context = torch.matmul(probs.to(v.dtype), v) if probs is not None else _sdpa_out
        context = context.transpose(1, 2).contiguous().view(B, L, self.all_head_size)

        if context.is_cuda and hasattr(self.out_lin, "weight"):
            try:
                from neuralops.ops.triton.low_rank import fused_svd_lora_sparse_attn_triton

                out = self.out_lin(context) if not self.is_nested_encoder else context
            except Exception:
                out = context if self.is_nested_encoder else self.out_lin(context)
        else:
            out = context if self.is_nested_encoder else self.out_lin(context)

        if out.shape[-1] != D:
            raise RuntimeError(f"EATBlock: output dim {out.shape[-1]} != hidden_size {D}")

        if self.prune_layer is not None and not self.training:
            try:
                out, _ = self.prune_layer(out)
            except Exception as e:
                logger.debug("EAT: pruning skipped: %s", e)

        if output_attentions:
            outputs = (out, probs)
        elif kwargs.get("use_cache", past_key_value is not None):
            outputs = (out, present_key_value)
        else:
            outputs = (out, None)

        return outputs


def inject_eat(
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
        logger.warning("inject_eat: max recursion depth exceeded.")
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
        ("transformer", "layer"),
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
        n_injected = 0
        tot = len(layer_list)
        for idx, lyr in enumerate(layer_list):
            res = inject_eat(
                layer=lyr,
                model_config=cfg,
                comp_config=comp_config,
                layer_idx=idx,
                total_layers=tot,
                _depth=_depth + 1,
                **kwargs,
            )
            if res is not None:
                n_injected += 1
        return target if n_injected > 0 else None

    src_attn = old_attn
    if src_attn is None:
        for attr in ("attention", "self_attn", "attn", "self"):
            if hasattr(target, attr):
                cand = getattr(target, attr)
                if isinstance(cand, nn.Module) and cand is not target:
                    src_attn = getattr(cand, "self", cand)
                    break

    if src_attn is not None and (isinstance(src_attn, EATBlock) or "EATBlock" in src_attn.__class__.__name__):
        return None
    if src_attn is not None and (
        "DeltaNet" in src_attn.__class__.__name__ or "LinearAttention" in src_attn.__class__.__name__
    ):
        return None

    try:
        if model_config is None and hasattr(target, "config"):
            model_config = target.config
        if model_config is None and src_attn is not None and hasattr(src_attn, "config"):
            model_config = src_attn.config

        new_attn = EATBlock(
            config=model_config,
            pretrained_attn=src_attn if src_attn is not target else None,
            comp_config=comp_config,
            layer_id=layer_idx,
            layer_idx=layer_idx,
            **kwargs,
        )

        if src_attn is not None and src_attn is not target:
            p = next(src_attn.parameters(), None)
            if p is not None:
                new_attn.to(device=p.device, dtype=p.dtype)

        spliced = False
        if hasattr(target, "attention"):
            if hasattr(target.attention, "self"):
                new_attn.is_nested_encoder = True
                target.attention.self = new_attn
            else:
                new_attn.is_nested_encoder = False
                target.attention = new_attn
            spliced = True
        elif hasattr(target, "self_attn"):
            new_attn.is_nested_encoder = False
            target.self_attn = new_attn
            spliced = True
        elif hasattr(target, "attn"):
            new_attn.is_nested_encoder = False
            target.attn = new_attn
            spliced = True
        elif hasattr(target, "self"):
            new_attn.is_nested_encoder = True
            target.self = new_attn
            spliced = True

        if not spliced:
            logger.error(
                "inject_eat: no writable attention attribute on %s",
                target.__class__.__name__,
            )
            return None

        return new_attn

    except Exception as e:
        logger.exception("inject_eat failed at layer %d: %s", layer_idx, e)
        return None


__all__ = [
    "EATBlock",
    "LoRALinear",
    "apply_rotary_pos_emb",
    "inject_eat",
]
