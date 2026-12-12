#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
ROAST: Hardware-Aware Weight Sharing with Tiling

Compresses linear layers through block-strided hash indexing and tiled parameter arrays for memory-efficient forward passes.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralops.core.base import BaseCompressor
from neuralops.core.common import _cfg_get
from neuralops.core.model_utils import replace_module
from neuralops.core.registry import COMPRESSOR_REGISTRY
from neuralops.utils.compat import should_compress_linear

logger = logging.getLogger(__name__)


class ROASTLinear(nn.Module):
    """
    Linear layer with weight sharing based on tiles (blocks) rather than
    individual scalar weights. Each tile of size (tile_size, tile_size) shares
    a single weight from a small table, with optional trainable LoRA adapters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_buckets: int = 1024,
        tile_size: int = 32,
        bias: bool = True,
        lora_r: int = 0,
        lora_alpha: float = 1.0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tile_size = max(1, int(tile_size))
        self.n_buckets = max(1, int(n_buckets))
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = (self.lora_alpha / self.lora_r) if self.lora_r > 0 else 1.0

        self.tiles_out = (out_features + self.tile_size - 1) // self.tile_size
        self.tiles_in = (in_features + self.tile_size - 1) // self.tile_size

        requires_grad = not (self.lora_r > 0)
        self.weight_table = nn.Parameter(
            torch.randn(self.n_buckets, device=device, dtype=dtype),
            requires_grad=requires_grad,
        )

        if bias:
            self.bias = nn.Parameter(
                torch.zeros(out_features, device=device, dtype=dtype),
                requires_grad=requires_grad,
            )
        else:
            self.register_parameter("bias", None)

        tile_idx_i = torch.arange(self.tiles_out, device=device).unsqueeze(1).expand(-1, self.tiles_in)
        tile_idx_j = torch.arange(self.tiles_in, device=device).unsqueeze(0).expand(self.tiles_out, -1)
        h = (tile_idx_i.long() * 0x9E3779B1) ^ (tile_idx_j.long() * 0x85EBCA77)
        h = h ^ (h >> 16)
        h = h * 0x7FEB352D
        h = (h ^ (h >> 15)) & 0x7FFFFFFF
        self.register_buffer(
            "tile_hash_idx",
            (h % self.n_buckets).long(),
            persistent=False,
        )

        self._cached_weight: torch.Tensor | None = None
        self._cache_stale: bool = True
        self.register_buffer("row_scales", torch.ones(out_features, device=device, dtype=dtype), persistent=True)

        if self.lora_r > 0:
            self.lora_A = nn.Parameter(torch.empty((self.lora_r, in_features), dtype=torch.float32, device=device))
            self.lora_B = nn.Parameter(torch.zeros((out_features, self.lora_r), dtype=torch.float32, device=device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def _invalidate_cache(self) -> None:
        self._cached_weight = None
        self._cache_stale = True

    @property
    def weight(self) -> torch.Tensor:
        """Reconstructed effective weight matrix (out_features, in_features) with evaluation caching."""
        if self._cached_weight is not None and not self._cache_stale and not self.training:
            return self._cached_weight
        W_tiles = self.weight_table[self.tile_hash_idx]
        W_full = torch.repeat_interleave(
            torch.repeat_interleave(W_tiles, self.tile_size, dim=0),
            self.tile_size,
            dim=1,
        )
        W_res = W_full[: self.out_features, : self.in_features]
        if hasattr(self, "row_scales") and self.row_scales is not None:
            W_res = W_res * self.row_scales.unsqueeze(1).to(device=W_res.device, dtype=W_res.dtype)
        if not self.training:
            self._cached_weight = W_res
            self._cache_stale = False
        return W_res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Vectorized forward pass without per-element python loops, with Triton GPU fast path."""
        has_scales = getattr(self, "row_scales", None) is not None
        if (
            x.is_cuda
            and not self.training
            and self.tile_size == 1
            and not has_scales
            and self.tile_hash_idx.shape == (self.out_features, self.in_features)
        ):
            try:
                from neuralops.ops.triton.low_rank import fused_roast_hashed_gather_gemm_triton

                h_idx_2d = self.tile_hash_idx.to(device=x.device)
                signs = torch.ones_like(h_idx_2d, dtype=x.dtype, device=x.device)
                out = fused_roast_hashed_gather_gemm_triton(
                    x, self.weight_table.to(x.dtype), h_idx_2d, signs, bias=self.bias
                )
                if self.lora_r > 0 and self.lora_A is not None and self.lora_B is not None:
                    lora_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
                    out = out + lora_out.to(out.dtype)
                return out
            except Exception as exc:
                logger.debug("ROAST Triton fast path fallback: %s", exc)

        W = self.weight.to(device=x.device, dtype=x.dtype)
        out = F.linear(x, W, self.bias.to(dtype=x.dtype) if self.bias is not None else None)
        if self.lora_r > 0 and self.lora_A is not None and self.lora_B is not None:
            lora_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
            out = out + lora_out.to(out.dtype)
        return out

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        n_buckets: int = 1024,
        tile_size: int = 32,
        lora_r: int = 0,
        lora_alpha: float = 1.0,
    ) -> ROASTLinear:
        """Initialize from a pretrained nn.Linear, Conv1D, or LoRALinear base_layer."""
        base_mod = getattr(linear, "base_layer", linear)
        raw_w = base_mod.weight.data
        cls_name = base_mod.__class__.__name__
        is_conv1d = "conv1d" in cls_name.lower() or hasattr(base_mod, "nf")

        if is_conv1d:
            W = raw_w.t().contiguous().float()
            out_f, in_f = W.shape
        else:
            W = raw_w.contiguous().float()
            out_f, in_f = W.shape

        bias = getattr(base_mod, "bias", None) is not None
        roast = cls(
            in_features=in_f,
            out_features=out_f,
            n_buckets=n_buckets,
            tile_size=tile_size,
            bias=bias,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            device=raw_w.device,
            dtype=raw_w.dtype,
        )
        if bias and base_mod.bias is not None:
            roast.bias.data.copy_(base_mod.bias.data)

        if (
            hasattr(linear, "lora_A")
            and hasattr(linear, "lora_B")
            and linear.lora_A is not None
            and linear.lora_B is not None
        ):
            src_A = getattr(linear.lora_A, "weight", linear.lora_A)
            src_B = getattr(linear.lora_B, "weight", linear.lora_B)
            if roast.lora_A is not None and roast.lora_B is not None:
                if src_A.shape == roast.lora_A.shape:
                    roast.lora_A.data.copy_(src_A.data)
                if src_B.shape == roast.lora_B.shape:
                    roast.lora_B.data.copy_(src_B.data)

        ts = max(1, tile_size)
        tiles_out = (out_f + ts - 1) // ts
        tiles_in = (in_f + ts - 1) // ts

        with torch.no_grad():
            pad_out = tiles_out * ts - out_f
            pad_in = tiles_in * ts - in_f
            if pad_out > 0 or pad_in > 0:
                W_padded = F.pad(W, (0, pad_in, 0, pad_out), mode="constant", value=0.0)
                mask = F.pad(
                    torch.ones_like(W),
                    (0, pad_in, 0, pad_out),
                    mode="constant",
                    value=0.0,
                )
                W_blocks = (
                    W_padded.view(tiles_out, ts, tiles_in, ts)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(tiles_out, tiles_in, -1)
                )
                mask_blocks = (
                    mask.view(tiles_out, ts, tiles_in, ts)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(tiles_out, tiles_in, -1)
                )
                tile_means = W_blocks.sum(dim=-1) / mask_blocks.sum(dim=-1).clamp(min=1.0)
            else:
                tile_means = (
                    W.view(tiles_out, ts, tiles_in, ts)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(tiles_out, tiles_in, -1)
                    .mean(dim=-1)
                )

            flat_idx = roast.tile_hash_idx.view(-1).to(device=roast.weight_table.device)
            flat_means = tile_means.view(-1).to(device=roast.weight_table.device, dtype=roast.weight_table.dtype)
            bin_sums = torch.zeros(roast.n_buckets, device=roast.weight_table.device, dtype=roast.weight_table.dtype)
            bin_counts = torch.zeros(roast.n_buckets, device=roast.weight_table.device, dtype=roast.weight_table.dtype)
            bin_sums.scatter_add_(0, flat_idx, flat_means)
            bin_counts.scatter_add_(0, flat_idx, torch.ones_like(flat_means))
            roast.weight_table.data.copy_(bin_sums / bin_counts.clamp(min=1.0))

            W_recon_unscaled = roast.weight.detach().float()
            orig_row_norms = torch.norm(W, p=2, dim=1)
            recon_row_norms = torch.norm(W_recon_unscaled, p=2, dim=1).clamp(min=1e-8)
            g = orig_row_norms / recon_row_norms
            roast.row_scales.copy_(g.to(dtype=roast.row_scales.dtype, device=roast.row_scales.device))
            roast._invalidate_cache()

        return roast


@COMPRESSOR_REGISTRY.register("roast_hashed_linear")
class ROASTCompressor(BaseCompressor):
    """
    Replace eligible linear and Conv1D layers with ROASTLinear (hardware-aware weight sharing).
    """

    def __init__(
        self,
        model: nn.Module,
        n_buckets: int = 1024,
        tile_size: int = 32,
        skip_attention_qkv: bool = False,
        use_lora: bool = False,
        lora_r: int = 0,
        lora_alpha: float = 1.0,
        target_modules: list[str] | None = None,
        target_attention_only: bool = False,
        max_error: float = 2.0,
        fallback_to_original: bool = True,
        min_numel: int = 16,
        device: str | torch.device | None = None,
        cfg: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, name="roast", **kwargs)
        self._compressed_params: int | None = None
        self.stats: dict[str, Any] = {}
        cfg_obj = cfg or kwargs.get("comp_config")

        self.n_buckets = max(
            1,
            int(n_buckets if n_buckets is not None else _cfg_get(cfg_obj, "n_buckets", 1024)),
        )
        self.tile_size = max(
            1,
            int(tile_size if tile_size is not None else _cfg_get(cfg_obj, "tile_size", 32)),
        )
        self.target_attention_only = bool(
            target_attention_only
            or _cfg_get(
                cfg_obj,
                "target_attention_only",
                kwargs.get("target_attention_only", False),
            )
        )
        self.skip_attention_qkv = (
            bool(
                skip_attention_qkv if skip_attention_qkv is not None else _cfg_get(cfg_obj, "skip_attention_qkv", True)
            )
            and not self.target_attention_only
        )
        self.use_lora = bool(use_lora or _cfg_get(cfg_obj, "use_lora", False) or (lora_r > 0))
        self.lora_r = int(lora_r or _cfg_get(cfg_obj, "lora_r", 0))
        self.lora_alpha = float(lora_alpha or _cfg_get(cfg_obj, "lora_alpha", 1.0))
        self.target_modules = target_modules
        self.max_error = float(max_error if max_error is not None else _cfg_get(cfg_obj, "max_error", 2.0))
        self.fallback_to_original = bool(
            fallback_to_original
            if fallback_to_original is not None
            else _cfg_get(cfg_obj, "fallback_to_original", False)
        )
        self.min_numel = max(
            1,
            int(min_numel if min_numel is not None else _cfg_get(cfg_obj, "min_numel", 16)),
        )

        if device is not None:
            try:
                self.target_device = torch.device(device)
            except Exception:
                self.target_device = (
                    next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")
                )
        else:
            self.target_device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")

        self.visited_modules: set[int] = set()
        self.compressed_layers: list[str] = []
        self.protected_layers: list[str] = []
        self.skipped_layers: list[str] = []
        self.fallback_layers: list[str] = []
        self.failed_layers: list[str] = []
        self.layer_errors: dict[str, float] = {}

    def _is_gqa_asymmetric(self, name: str, module: nn.Module) -> bool:
        """Check if layer belongs to an attention projection in a GQA architecture."""
        if self.target_attention_only:
            return False
        cfg = getattr(self.model, "config", None)
        num_heads = getattr(cfg, "num_attention_heads", None)
        num_kv_heads = getattr(cfg, "num_key_value_heads", None)
        is_gqa = num_heads is not None and num_kv_heads is not None and num_kv_heads < num_heads

        name_l = name.lower()
        is_attn_qkv = any(
            p in name_l
            for p in [
                "q_proj",
                "k_proj",
                "v_proj",
                "c_attn",
                "query",
                "key",
                "value",
                "q_lin",
                "k_lin",
                "v_lin",
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
            ]
        )
        return (is_gqa or self.skip_attention_qkv) and is_attn_qkv

    def _is_target_module(self, name: str, module: nn.Module) -> bool:
        name_l = name.lower()
        if any(
            k in name_l
            for k in [
                "classifier",
                "score",
                "lm_head",
                "pooler",
                "embed",
                "embedding",
                "cls_head",
                "head",
                "logits_processor",
            ]
        ):
            self.protected_layers.append(name)
            return False

        if self.target_attention_only:
            attn_keywords = [
                "attn",
                "attention",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "c_attn",
                "c_proj",
                "query",
                "key",
                "value",
                "dense",
            ]
            if not any(k in name_l for k in attn_keywords):
                self.skipped_layers.append(name)
                return False

        if self._is_gqa_asymmetric(name, module):
            self.skipped_layers.append(name)
            return False

        base_mod = getattr(module, "base_layer", module)
        cls_name = base_mod.__class__.__name__
        raw_w = getattr(base_mod, "weight", None)
        if raw_w is None or not isinstance(raw_w, torch.Tensor):
            return False

        is_conv1d = "conv1d" in cls_name.lower() or hasattr(base_mod, "nf")
        is_linear_like = isinstance(base_mod, nn.Linear) or is_conv1d
        if not is_linear_like or isinstance(module, ROASTLinear):
            return False

        if raw_w.numel() < self.min_numel:
            self.skipped_layers.append(name)
            return False

        if not should_compress_linear(self.model, name):
            self.protected_layers.append(name)
            return False

        if self.target_modules is not None:
            return any(t in name for t in self.target_modules)
        return True

    def compress(self, **kwargs: Any) -> tuple[nn.Module, dict[str, Any]]:
        """Compress the target modules using ROAST tiling with LoRA support."""
        self.compressed_layers.clear()
        self.visited_modules.clear()
        self.protected_layers.clear()
        self.skipped_layers.clear()
        self.fallback_layers.clear()
        self.failed_layers.clear()
        self.layer_errors.clear()

        for name, module in list(self.model.named_modules()):
            if self._is_target_module(name, module):
                mod_id = id(module)
                if mod_id in self.visited_modules:
                    logger.debug("ROAST: Skipping tied module %s", name)
                    self.skipped_layers.append(name)
                    continue
                self.visited_modules.add(mod_id)

                try:
                    base_mod = getattr(module, "base_layer", module)
                    raw_w = base_mod.weight.data
                    cls_name = base_mod.__class__.__name__
                    is_conv1d = "conv1d" in cls_name.lower() or hasattr(base_mod, "nf")
                    W_orig = raw_w.t().contiguous().float() if is_conv1d else raw_w.contiguous().float()

                    new_layer = ROASTLinear.from_linear(
                        module,
                        n_buckets=self.n_buckets,
                        tile_size=self.tile_size,
                        lora_r=self.lora_r if self.use_lora else 0,
                        lora_alpha=self.lora_alpha,
                    )
                    W_rec = new_layer.weight.float()
                    norm_orig = torch.norm(W_orig, p="fro").clamp_min(1e-8)
                    err = (torch.norm(W_orig - W_rec, p="fro") / norm_orig).item()
                    self.layer_errors[name] = float(err)

                    from neuralops.core.pruning_utils import adaptive_max_error

                    fam = getattr(getattr(self.model, "config", None), "model_type", None)
                    d_out, d_in = W_orig.shape
                    eff_max_err = max(self.max_error, 2.0, adaptive_max_error(None, d_in, d_out, family=fam))

                    is_invalid = torch.isnan(W_rec).any() or torch.isinf(W_rec).any()
                    if err > eff_max_err:
                        logger.warning(
                            "ROAST: reconstruction error %.4f on %s exceeded threshold %.4f (base=%.4f).",
                            err,
                            name,
                            eff_max_err,
                            self.max_error,
                        )
                        is_invalid = True

                    if is_invalid and self.fallback_to_original:
                        self.fallback_layers.append(name)
                        for p in module.parameters():
                            p.requires_grad = False
                        continue

                    replace_module(self.model, name, new_layer)
                    self.compressed_layers.append(name)

                except Exception as e_roast:
                    logger.warning("ROAST: Failed to process %s: %s", name, e_roast)
                    self.failed_layers.append(name)
                    for p in module.parameters():
                        p.requires_grad = False

        forward_check_success = True
        try:
            with torch.no_grad():
                dev = self.target_device
                if hasattr(self.model, "config") and hasattr(self.model.config, "vocab_size"):
                    dummy = torch.randint(
                        0, min(100, self.model.config.vocab_size), (1, 8), device=dev, dtype=torch.long
                    )
                    try:
                        self.model(input_ids=dummy)
                    except Exception:
                        self.model(dummy)
                else:
                    in_dim = 8
                    for m in self.model.modules():
                        if hasattr(m, "in_features"):
                            in_dim = m.in_features
                            break
                    param_dtype = next(self.model.parameters(), torch.tensor(0.0)).dtype
                    if not param_dtype.is_floating_point:
                        param_dtype = torch.float32
                    dummy_feat = torch.randn(1, in_dim, device=dev, dtype=param_dtype)
                    try:
                        self.model(dummy_feat)
                    except Exception:
                        self.model(input_ids=torch.randint(0, 100, (1, 8), device=dev, dtype=torch.long))
        except Exception as ex_sanity:
            logger.warning("ROAST post-compression forward sanity check warning: %s", ex_sanity)
            forward_check_success = False

        self._compressed_params = self._count_params(self.model)
        avg_err = (sum(self.layer_errors.values()) / len(self.layer_errors)) if self.layer_errors else 0.0
        stats = self.get_compression_stats()
        stats.update(
            {
                "compressed_layers": self.compressed_layers,
                "compressed_layer_count": len(self.compressed_layers),
                "protected_layers": self.protected_layers,
                "protected_layer_count": len(self.protected_layers),
                "skipped_layers": self.skipped_layers,
                "skipped_layer_count": len(self.skipped_layers),
                "fallback_layers": self.fallback_layers,
                "fallback_layer_count": len(self.fallback_layers),
                "failed_layers": self.failed_layers,
                "failed_layer_count": len(self.failed_layers),
                "layer_errors": self.layer_errors,
                "avg_reconstruction_error": avg_err,
                "forward_check_success": forward_check_success,
                "target_attention_only": self.target_attention_only,
                "n_buckets": self.n_buckets,
                "tile_size": self.tile_size,
                "skip_attention_qkv": self.skip_attention_qkv,
                "use_lora": self.use_lora,
                "lora_r": self.lora_r,
                "method": "roast",
            }
        )
        self.stats = stats
        return self.model, stats


def roast_factory(
    model: Any,
    comp_config: Any = None,
    return_stats: bool = False,
    return_tuple: bool = False,
    **kwargs: Any,
) -> nn.Module | tuple[nn.Module, dict[str, Any]]:
    """ROAST compressor factory function returning (compressed_model, stats) when requested."""
    n_buckets = kwargs.pop("n_buckets", _cfg_get(comp_config, "n_buckets", 1024))
    tile_size = kwargs.pop("tile_size", _cfg_get(comp_config, "tile_size", 32))
    target_attention_only = kwargs.pop("target_attention_only", _cfg_get(comp_config, "target_attention_only", False))
    skip_attention_qkv = kwargs.pop("skip_attention_qkv", _cfg_get(comp_config, "skip_attention_qkv", False))
    use_lora = kwargs.pop("use_lora", _cfg_get(comp_config, "use_lora", False))
    lora_r = kwargs.pop("lora_r", _cfg_get(comp_config, "lora_r", 0))
    lora_alpha = kwargs.pop("lora_alpha", _cfg_get(comp_config, "lora_alpha", 1.0))
    max_error = kwargs.pop("max_error", _cfg_get(comp_config, "max_error", 1.0))
    fallback = kwargs.pop("fallback_to_original", _cfg_get(comp_config, "fallback_to_original", True))

    compressor = ROASTCompressor(
        model,
        n_buckets=n_buckets,
        tile_size=tile_size,
        target_attention_only=target_attention_only,
        skip_attention_qkv=skip_attention_qkv,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_error=max_error,
        fallback_to_original=fallback,
        cfg=comp_config,
        **kwargs,
    )
    compressed_model, stats = compressor.compress()
    if return_stats or return_tuple or kwargs.pop("return_both", False):
        return compressed_model, stats
    return compressed_model


__all__ = [
    "ROASTLinear",
    "ROASTCompressor",
    "roast_factory",
]
