#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
HGRN-2 Outer-Product Recurrent Linear Attention

Outer-product recurrent linear attention utilizing channel-wise gating and low-rank state updates.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.adapters import UniversalAdapter
from neuralops.core.attention_utils import LoRALinear, apply_rotary_pos_emb
from neuralops.core.base import BaseAttention
from neuralops.core.common import _cfg_get, _env_float
from neuralops.core.registry import ATTENTION_REGISTRY
from neuralops.core.utils.gqa import repeat_kv

logger = logging.getLogger(__name__)


@ATTENTION_REGISTRY.register(
    "hgrn2_gated_outer",
    supports_causal=True,
    supports_bidirectional=True,
    supports_gqa=True,
)
@ATTENTION_REGISTRY.register(
    "hgrn2_outer",
    is_alias=True,
    supports_causal=True,
    supports_bidirectional=True,
    supports_gqa=True,
)
class HGRN2GatedOuterBlock(BaseAttention):
    """
    HGRN-2 outer-product recurrent linear attention.

    Recurrence:
        S_t = f_t · S_{t-1} + k_tᵀ · v_t
        y_t = q_t · S_t
        out = state_norm(y) · output_scale

    where f_t ∈ (0, 1) is a per-head forget gate.
    """

    supports_causal: bool = True
    supports_bidirectional: bool = True
    supports_gqa: bool = True
    is_custom_attention: bool = True

    def __init__(
        self,
        config: Any | None = None,
        rank: int | None = None,
        dim: int | None = None,
        num_heads: int | None = None,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        is_decoder: bool | None = None,
        chunk_size: int = 16,
        **kwargs: Any,
    ) -> None:
        try:
            super().__init__(config, rank if rank is not None else 64)
        except TypeError:
            super().__init__(config)

        if dim is None:
            if isinstance(config, int):
                dim = config
            elif config is not None:
                dim = getattr(
                    config,
                    "hidden_size",
                    getattr(
                        config,
                        "d_model",
                        getattr(config, "n_embd", getattr(config, "dim", None)),
                    ),
                )
        if dim is None:
            dim = kwargs.get("hidden_size", kwargs.get("d_model", 768))
        if hasattr(dim, "hidden_size"):
            dim = dim.hidden_size

        if num_heads is None and config is not None and not isinstance(config, int):
            num_heads = getattr(
                config,
                "num_attention_heads",
                getattr(
                    config,
                    "num_heads",
                    getattr(config, "n_heads", getattr(config, "n_head", None)),
                ),
            )
        if num_heads is None:
            num_heads = kwargs.get("num_attention_heads", kwargs.get("num_heads", 12))

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        while self.num_heads > 1 and (self.dim % self.num_heads != 0):
            self.num_heads -= 1
        self.head_dim = self.dim // max(1, self.num_heads)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.chunk_size = max(16, int(chunk_size))

        cfg_kv = None
        if config is not None and not isinstance(config, int):
            cfg_kv = getattr(config, "num_key_value_heads", getattr(config, "num_kv_heads", None))
        self.num_kv_heads = int(cfg_kv) if cfg_kv is not None else self.num_heads
        self.num_kv_heads = max(1, min(self.num_kv_heads, self.num_heads))
        self.num_key_value_groups = max(1, self.num_heads // max(1, self.num_kv_heads))

        self.q_head_size = self.num_heads * self.head_dim
        self.kv_head_size = self.num_kv_heads * self.head_dim

        _mt = str(_cfg_get(config, "model_type", "") or "").lower()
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

        if is_decoder is not None:
            self.is_decoder = bool(is_decoder)
        else:
            cfg_is_dec = (
                _cfg_get(config, "is_decoder", False)
                or _cfg_get(config, "causal", False)
                or any(_mt.startswith(p) for p in _decoder_prefixes)
                or kwargs.get("is_decoder", False)
                or kwargs.get("is_causal", False)
            )
            old_attn = kwargs.get("old_attn", kwargs.get("pretrained_attn"))
            if old_attn is not None:
                if hasattr(old_attn, "c_attn") or "gpt" in old_attn.__class__.__name__.lower():
                    cfg_is_dec = True
                if getattr(old_attn, "is_decoder", False):
                    cfg_is_dec = True
            if config is None and old_attn is None:
                logger.warning("HGRN2: defaulting to is_decoder=True for causal safety")
                cfg_is_dec = True
            self.is_decoder = bool(cfg_is_dec)

        self.is_nested_encoder: bool = False

        self.q_proj = LoRALinear(
            self.dim,
            self.q_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        self.k_proj = LoRALinear(
            self.dim,
            self.kv_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )
        self.v_proj = LoRALinear(
            self.dim,
            self.kv_head_size,
            bias=False,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )

        self.lora_W_f = nn.Linear(self.dim, self.num_heads, bias=True)

        self.state_norm = nn.LayerNorm(self.head_dim)
        with torch.no_grad():
            self.state_norm.weight.fill_(1.0)
            self.state_norm.bias.zero_()

        self.out_proj = LoRALinear(
            self.q_head_size,
            self.dim,
            bias=True,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            freeze_base=True,
        )

        _wf_bias = _env_float("HGRN2_WF_BIAS", -4.0)
        with torch.no_grad():
            nn.init.normal_(self.lora_W_f.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.lora_W_f.bias, _wf_bias)

        _out_scale = _env_float("HGRN2_OUTPUT_SCALE", 0.1)
        self.lora_output_scale = nn.Parameter(torch.full((1,), _out_scale))

        self._orig_storage_bytes = 0
        self._comp_storage_bytes = 0

        old_attn = kwargs.get("old_attn", kwargs.get("pretrained_attn"))
        if old_attn is not None:
            self.copy_weights(old_attn)

    @property
    def W_f(self) -> nn.Linear:
        return self.lora_W_f

    @property
    def output_scale(self) -> nn.Parameter:
        return self.lora_output_scale

    @property
    def query(self):
        return self.q_proj

    @property
    def key(self):
        return self.k_proj

    @property
    def value(self):
        return self.v_proj

    @property
    def q_lin(self):
        return self.q_proj

    @property
    def k_lin(self):
        return self.k_proj

    @property
    def v_lin(self):
        return self.v_proj

    @property
    def out_lin(self):
        return self.out_proj

    @property
    def dense(self):
        return self.out_proj

    @property
    def c_proj(self):
        return self.out_proj

    @property
    def o_proj(self):
        return self.out_proj

    def copy_weights(self, old_attn: nn.Module) -> None:
        with torch.no_grad():
            w_q = w_k = w_v = w_o = None
            b_q = b_k = b_v = b_o = None

            cls_name = old_attn.__class__.__name__
            if cls_name in ("BertSelfAttention", "RobertaSelfAttention") or (
                hasattr(old_attn, "query") and not hasattr(old_attn, "dense") and not hasattr(old_attn, "out_proj")
            ):
                self.is_nested_encoder = True

            if hasattr(old_attn, "self") and hasattr(old_attn, "output"):
                self.is_nested_encoder = True
                src = old_attn.self
                if hasattr(old_attn.output, "dense"):
                    w_o = old_attn.output.dense.weight
                    b_o = old_attn.output.dense.bias
            else:
                src = old_attn

            if hasattr(src, "c_attn") and hasattr(src, "c_proj"):
                c_attn_w = src.c_attn.weight.detach()
                c_attn_b = src.c_attn.bias.detach() if src.c_attn.bias is not None else None
                cls_c = src.c_attn.__class__.__name__
                if (
                    hasattr(src.c_attn, "nf")
                    or "Conv1D" in cls_c
                    or (c_attn_w.shape[0] == self.dim and c_attn_w.shape[1] != self.dim)
                ):
                    c_attn_w = c_attn_w.t()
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
                cls_p = src.c_proj.__class__.__name__
                if hasattr(src.c_proj, "nf") or "Conv1D" in cls_p or (out_w.ndim == 2 and out_w.shape[0] != self.dim):
                    out_w = out_w.t()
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

            elif hasattr(src, "q_proj") and hasattr(src, "k_proj"):
                w_q = src.q_proj.weight.detach()
                b_q = src.q_proj.bias.detach() if src.q_proj.bias is not None else None
                w_k = src.k_proj.weight.detach()
                b_k = src.k_proj.bias.detach() if src.k_proj.bias is not None else None
                w_v = src.v_proj.weight.detach()
                b_v = src.v_proj.bias.detach() if src.v_proj.bias is not None else None
                if hasattr(src, "o_proj"):
                    w_o = src.o_proj.weight.detach()
                    b_o = src.o_proj.bias.detach() if src.o_proj.bias is not None else None

            elif hasattr(src, "q_lin") and hasattr(src, "k_lin"):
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
                    adapter = UniversalAdapter()
                    w_q, b_q = adapter.get_weight_bias(src, "q")
                    w_k, b_k = adapter.get_weight_bias(src, "k")
                    w_v, b_v = adapter.get_weight_bias(src, "v")
                    if w_o is None:
                        w_o, b_o = adapter.get_weight_bias(src, "o")
                except Exception as e:
                    logger.debug("UniversalAdapter fallback failed: %s", e)

            if w_q is None or w_k is None or w_v is None:
                logger.warning("HGRN2GatedOuterBlock: missing Q/K/V weights")
                return

            try:
                for p in old_attn.parameters():
                    self._orig_storage_bytes += p.numel() * p.element_size()
            except Exception:
                # allowed-swallow: best-effort-telemetry
                pass

            def _copy_to(target_mod: LoRALinear, w_src, b_src, name: str):
                tw = target_mod.weight
                w_cast = w_src.to(tw.dtype)
                if w_cast.shape == tw.shape:
                    tw.data.copy_(w_cast)
                elif w_cast.t().contiguous().shape == tw.shape:
                    tw.data.copy_(w_cast.t().contiguous())
                else:
                    min_r = min(tw.shape[0], w_cast.shape[0])
                    min_c = min(tw.shape[1], w_cast.shape[1])
                    tw.data.zero_()
                    tw.data[:min_r, :min_c].copy_(w_cast[:min_r, :min_c])
                    logger.warning(
                        "HGRN2GatedOuterBlock: partial copy for '%s': %s → %s",
                        name,
                        tuple(w_cast.shape),
                        tuple(tw.shape),
                    )
                if b_src is not None and target_mod.bias is not None:
                    tb = target_mod.bias
                    b_cast = b_src.to(tb.dtype)
                    if b_cast.shape == tb.shape:
                        tb.data.copy_(b_cast)
                    else:
                        min_b = min(tb.numel(), b_cast.numel())
                        tb.data.zero_()
                        tb.data[:min_b].copy_(b_cast[:min_b])

            _copy_to(self.q_proj, w_q, b_q, "q")
            _copy_to(self.k_proj, w_k, b_k, "k")
            _copy_to(self.v_proj, w_v, b_v, "v")
            if w_o is not None:
                _copy_to(self.out_proj, w_o, b_o, "o")

            try:
                for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
                    for p in m.parameters():
                        self._comp_storage_bytes += p.numel() * p.element_size()
            except Exception:
                # allowed-swallow: best-effort-telemetry
                pass

    def _chunked_scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        f: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        chunk_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Chunked scan for pure HGRN2 recurrence.

        Args:
            q, k, v: (B, H, L, d)
            f:       (B, H, L)  — forget gate in (0, 1)
            initial_state: (B, H, d, d) or None
            chunk_size: int

        Returns:
            y: (B, H, L, d)
            S_final: (B, H, d, d)
        """
        B, H, L, d = q.shape
        device = q.device

        if L == 1:
            if initial_state is not None:
                S_prev = initial_state.to(device=device, dtype=torch.float32)
            else:
                S_prev = torch.zeros(B, H, d, d, device=device, dtype=torch.float32)

            f_1 = f.float()[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            k_1 = k.float()[:, :, 0]
            v_1 = v.float()[:, :, 0]
            S_next = f_1 * S_prev + torch.matmul(k_1.unsqueeze(-1), v_1.unsqueeze(-2))

            q_1 = q.float()[:, :, 0].unsqueeze(-2)
            y_1 = torch.matmul(q_1, S_next).squeeze(-2)
            return y_1.unsqueeze(2).to(q.dtype), S_next

        q_f = q.float()
        k_f = k.float()
        v_f = v.float()
        f_f = f.float().clamp(min=1e-6, max=1.0)

        log_f = torch.log(f_f)

        is_pow2_d = d > 0 and (d & (d - 1)) == 0 and d <= 64
        ws_bytes = B * H * L * d * d * 4
        allow_full_ws = (not torch.is_grad_enabled()) or (ws_bytes <= 32 * 1024 * 1024 and B * H * L <= 2048)

        if q.is_cuda and initial_state is None and is_pow2_d and allow_full_ws:
            try:
                from neuralops.ops.triton._types import FORCE_PYTORCH_FALLBACK

                if not FORCE_PYTORCH_FALLBACK:
                    if torch.cuda.is_available() and torch.cuda.get_device_capability(q.device)[0] >= 8:
                        try:
                            from fla.ops.gla import chunk_gla

                            target_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16
                            log_l = torch.log(f.float().clamp(min=1e-4, max=1.0 - 1e-4))
                            g = log_l.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, d).contiguous().to(target_dtype)
                            q_fl = q.to(target_dtype).transpose(1, 2).contiguous()
                            k_fl = k.to(target_dtype).transpose(1, 2).contiguous()
                            v_fl = v.to(target_dtype).transpose(1, 2).contiguous()
                            out, last_state = chunk_gla(q_fl, k_fl, v_fl, g, scale=1.0, output_final_state=True)
                            y_out = out.transpose(1, 2).to(q.dtype)
                            s_final = (
                                last_state.float()
                                if last_state is not None
                                else torch.zeros(B, H, d, d, device=device, dtype=torch.float32)
                            )
                            return y_out, s_final
                        except Exception as exc_fla:
                            logger.warning(
                                "HGRN2GatedOuterBlock: FLA chunk_gla failed (%s); trying Triton gla_scan.",
                                exc_fla,
                            )
                    from neuralops.ops.triton.gla_scan import gla_scan_triton

                    y_triton, s_final = gla_scan_triton(
                        q_f.contiguous(),
                        k_f.contiguous(),
                        v_f.contiguous(),
                        f_f.contiguous(),
                        initial_state=initial_state,
                        return_final_state=True,
                        use_normalizer=False,
                    )
                    return y_triton.to(q.dtype), s_final.float()
            except Exception as e:
                logger.warning(
                    "HGRN2GatedOuterBlock: Triton scan failed (%s); falling back to chunked PyTorch.",
                    e,
                )

        S = (
            torch.zeros(B, H, d, d, device=device, dtype=torch.float32)
            if initial_state is None
            else initial_state.to(device=device, dtype=torch.float32).clone()
        )
        eff_chunk = min(max(16, int(chunk_size)), 32)
        use_cp = torch.is_grad_enabled()
        if use_cp:
            import torch.utils.checkpoint as cp

        def _outer_chunk_step(
            q_c: torch.Tensor,
            k_c: torch.Tensor,
            v_c: torch.Tensor,
            log_f_c: torch.Tensor,
            s_prev: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            c_len = q_c.shape[2]
            A = torch.cumsum(log_f_c, dim=-1)
            tril = torch.tril(torch.ones(c_len, c_len, device=q_c.device, dtype=torch.bool))
            tril_4d = tril.unsqueeze(0).unsqueeze(0)
            A_diff = (A.unsqueeze(-1) - A.unsqueeze(-2)).masked_fill(~tril_4d, -1e4)
            decay_mat = torch.exp(A_diff) * tril_4d.to(q_c.dtype)

            scores = torch.matmul(q_c, k_c.transpose(-1, -2).contiguous()) * decay_mat
            y_intra = torch.matmul(scores, v_c)
            pos_decay = torch.exp(A).unsqueeze(-1)
            y_inter = torch.matmul(q_c, s_prev) * pos_decay
            y_c = y_intra + y_inter

            block_decay = torch.exp(A[:, :, -1]).unsqueeze(-1).unsqueeze(-1)
            update_w = torch.exp((A[:, :, -1:] - A).clamp(max=0.0)).unsqueeze(-1)
            s_next = block_decay * s_prev + torch.matmul((k_c * update_w).transpose(-1, -2).contiguous(), v_c)
            return y_c, s_next

        outputs = []
        for start in range(0, L, eff_chunk):
            end = min(start + eff_chunk, L)
            if use_cp:
                y_c, S = cp.checkpoint(
                    _outer_chunk_step,
                    q_f[:, :, start:end],
                    k_f[:, :, start:end],
                    v_f[:, :, start:end],
                    log_f[:, :, start:end],
                    S,
                    use_reentrant=False,
                )
            else:
                y_c, S = _outer_chunk_step(
                    q_f[:, :, start:end],
                    k_f[:, :, start:end],
                    v_f[:, :, start:end],
                    log_f[:, :, start:end],
                    S,
                )
            outputs.append(y_c)

        y_out = torch.cat(outputs, dim=2)
        return y_out.to(q.dtype), S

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
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Any]:
        if encoder_hidden_states is not None:
            raise NotImplementedError("HGRN2GatedOuterBlock does not support cross-attention.")

        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()

        B, L, D = hidden_states.shape
        H, d = self.num_heads, self.head_dim

        q = self.q_proj(hidden_states.to(self.q_proj.weight.dtype)).view(B, L, H, d).transpose(1, 2).contiguous()
        k = (
            self.k_proj(hidden_states.to(self.k_proj.weight.dtype))
            .view(B, L, self.num_kv_heads, d)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            self.v_proj(hidden_states.to(self.v_proj.weight.dtype))
            .view(B, L, self.num_kv_heads, d)
            .transpose(1, 2)
            .contiguous()
        )

        if self.num_kv_heads != self.num_heads:
            k = repeat_kv(k, self.num_key_value_groups)
            v = repeat_kv(v, self.num_key_value_groups)

        q = q / math.sqrt(d)

        wf_dtype = self.lora_W_f.weight.dtype
        f_logits = -F.softplus(self.lora_W_f(hidden_states.to(wf_dtype)))
        f = torch.exp(f_logits.float().clamp(min=-3.0, max=-1e-4)).transpose(1, 2)

        mask_bool = None
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                if attention_mask.dtype == torch.bool:
                    mask_bool = attention_mask
                elif attention_mask.dtype.is_floating_point:
                    mask_bool = attention_mask > -1e4
                else:
                    mask_bool = attention_mask > 0
            elif attention_mask.dim() == 4:
                if attention_mask.dtype == torch.bool:
                    m = attention_mask
                elif attention_mask.dtype.is_floating_point:
                    m = attention_mask > -1e4
                else:
                    m = attention_mask > 0
                mask_bool = m.any(dim=-2).squeeze(1)
            if mask_bool is not None and mask_bool.shape[-1] != L:
                mask_bool = None

        if mask_bool is not None:
            m_kv = mask_bool.unsqueeze(1).unsqueeze(-1).to(k.dtype)
            k = k * m_kv
            v = v * m_kv
            f = torch.where(
                mask_bool.unsqueeze(1).bool(),
                f,
                torch.ones_like(f),
            )

        past_state = None
        if past_key_value is not None:
            if isinstance(past_key_value, (tuple, list)) and len(past_key_value) >= 1:
                cand = past_key_value[0]
                if isinstance(cand, torch.Tensor) and cand.dim() == 4:
                    past_state = cand
            elif hasattr(past_key_value, "hgrn2_state"):
                past_state = past_key_value.hgrn2_state

        y_fwd, next_state = self._chunked_scan(
            q,
            k,
            v,
            f,
            initial_state=past_state,
            chunk_size=self.chunk_size,
        )

        if self.is_decoder:
            y = y_fwd
        else:
            q_r = torch.flip(q, dims=[2])
            k_r = torch.flip(k, dims=[2])
            v_r = torch.flip(v, dims=[2])
            f_r = torch.flip(f, dims=[2])
            y_bwd_r, _ = self._chunked_scan(
                q_r,
                k_r,
                v_r,
                f_r,
                initial_state=None,
                chunk_size=self.chunk_size,
            )
            y_bwd = torch.flip(y_bwd_r, dims=[2])
            y = 0.5 * (y_fwd + y_bwd)

        y = y.to(hidden_states.dtype)

        sn_dtype = (
            self.state_norm.weight.dtype
            if hasattr(self.state_norm, "weight") and self.state_norm.weight is not None
            else hidden_states.dtype
        )
        y = self.state_norm(y.to(sn_dtype)).to(hidden_states.dtype)
        y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)

        if head_mask is not None:
            hm = head_mask.to(y.dtype)
            if hm.dim() == 1:
                hm = hm.view(1, -1, 1, 1)
            elif hm.dim() == 2:
                hm = hm.view(hm.shape[0], hm.shape[1], 1, 1)
            elif hm.dim() == 3:
                hm = hm.unsqueeze(-1)
            y = y * hm

        y = y.transpose(1, 2).contiguous().view(B, L, H * d)

        if self.is_nested_encoder:
            out = y
        else:
            out_dtype = (
                self.out_proj.weight.dtype
                if hasattr(self.out_proj, "weight") and self.out_proj.weight is not None
                else y.dtype
            )
            out = self.out_proj(y.to(out_dtype))

        out = out.to(hidden_states.dtype) * self.lora_output_scale.to(hidden_states.dtype)

        if mask_bool is not None:
            out = out * mask_bool.unsqueeze(-1).to(out.dtype)

        new_past_key_value: Any = None
        use_cache = kwargs.get("use_cache", False) or (past_key_value is not None and past_key_value is not False)
        if self.is_decoder and use_cache:
            new_past_key_value = (next_state,)

        if output_attentions:
            return (out, new_past_key_value, None)
        else:
            return (out, new_past_key_value)

    def storage_bytes(self) -> dict[str, int]:
        return {
            "orig": int(self._orig_storage_bytes),
            "comp": int(self._comp_storage_bytes),
        }

    def get_ortho_loss(self) -> torch.Tensor:
        p = next(self.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
        return torch.zeros((), device=dev)


def inject_hgrn2_outer(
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
        logger.warning("inject_hgrn2_outer: max recursion depth exceeded.")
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
        n_injected = 0
        tot = len(layer_list)
        for idx, lyr in enumerate(layer_list):
            res = inject_hgrn2_outer(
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

    src = old_attn
    is_nested_target = False
    if src is None and target is not None:
        for attr in ("attention", "self", "attn", "self_attn"):
            if hasattr(target, attr):
                cand = getattr(target, attr)
                if isinstance(cand, nn.Module) and cand is not target:
                    if hasattr(cand, "self") and hasattr(cand.self, "query"):
                        src = cand.self
                        is_nested_target = True
                    else:
                        src = cand
                    break

    if src is None:
        return None

    if isinstance(src, HGRN2GatedOuterBlock) or "HGRN2" in src.__class__.__name__:
        return None

    dim = 768
    num_heads = 12
    if cfg is not None:
        dim = getattr(cfg, "hidden_size", getattr(cfg, "dim", 768))
        num_heads = getattr(cfg, "num_attention_heads", getattr(cfg, "num_heads", 12))

    _mt = str(getattr(cfg, "model_type", "") or "").lower() if cfg else ""
    _dec_pfx = (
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
    is_dec = (
        bool(getattr(cfg, "is_decoder", False) if cfg else False)
        or bool(getattr(cfg, "causal", False) if cfg else False)
        or any(_mt.startswith(p) for p in _dec_pfx)
        or hasattr(src, "c_attn")
    )

    try:
        kwargs.pop("dim", None)
        kwargs.pop("num_heads", None)
        new_block = HGRN2GatedOuterBlock(
            config=cfg,
            dim=dim,
            num_heads=num_heads,
            is_decoder=is_dec,
            **kwargs,
        )
        new_block.copy_weights(src)

        p = next(src.parameters(), None)
        if p is not None:
            new_block.to(device=p.device, dtype=p.dtype)

        spliced = False
        if is_nested_target and hasattr(target, "attention") and hasattr(target.attention, "self"):
            new_block.is_nested_encoder = True
            target.attention.self = new_block
            spliced = True
        elif hasattr(target, "attention"):
            new_block.is_nested_encoder = False
            target.attention = new_block
            spliced = True
        elif hasattr(target, "self"):
            new_block.is_nested_encoder = True
            target.self = new_block
            spliced = True
        elif hasattr(target, "attn"):
            new_block.is_nested_encoder = False
            target.attn = new_block
            spliced = True
        elif hasattr(target, "self_attn"):
            new_block.is_nested_encoder = False
            target.self_attn = new_block
            spliced = True

        if not spliced:
            logger.error(
                "inject_hgrn2_outer: no writable attention attribute on %s",
                type(target).__name__,
            )
            return None

        return new_block

    except Exception as e:
        logger.exception("inject_hgrn2_outer failed at layer %d: %s", layer_idx, e)
        return None


HGRN2OuterBlock = HGRN2GatedOuterBlock

__all__ = [
    "HGRN2GatedOuterBlock",
    "HGRN2OuterBlock",
    "LoRALinear",
    "inject_hgrn2_outer",
    "apply_rotary_pos_emb",
]
