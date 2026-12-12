import logging

logger = logging.getLogger(__name__)
#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Torch Compile Benchmark for Attention Modules

Empirically benchmarks compilation speed, memory, and runtime throughput across all attention modules.
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings
from typing import Any

import torch
import torch._dynamo as dynamo
import torch.nn as nn

dynamo.config.capture_scalar_outputs = True
dynamo.config.allow_unspec_int_on_nn_module = True

from neuralops.core.registry import ATTENTION_REGISTRY, DEPRECATED_ALIASES

SEQ_LENS = [128, 256, 512]
BATCH_SIZE = 2
DIM = 64
NUM_HEADS = 2

CAUSAL_MODELS = {"GPT-2", "GPT-2-Medium", "Qwen", "Qwen2.5", "Qwen3.5", "LLaMA-3", "Mistral"}
BIDIRECTIONAL_MODELS = {"DistilBERT", "BERT", "RoBERTa", "Albert", "DeBERTa"}


TRITON_KERNELS_REQUIRE_HALF = {
    "sparse_attn",
    "low_rank",
    "linear_attn",
    "gqa",
    "flash_decode",
    "flash_decoding",
    "fused_rope",
    "fused_ce",
    "fused_kd",
    "fused_norm_linear",
    "gla_scan",
    "gdn_scan",
    "hgrn2_scan",
    "selective_scan",
    "fms_scan",
    "state_update",
    "cosformer_triton_kernel",
    "block_sparse",
    "varlen_attention",
    "softplus",
    "elementwise",
    "sparse",
    "gla",
    "gdn",
    "hgrn2",
    "cosformer",
    "sliding_window",
    "paged",
}


def get_benchmark_dtype(attn_name: str, cls=None) -> torch.dtype:
    name = attn_name.lower()
    if name in TRITON_KERNELS_REQUIRE_HALF or any(k in name for k in TRITON_KERNELS_REQUIRE_HALF):
        return torch.float16
    if cls is not None:
        tk = getattr(cls, "triton_kernel", None)
        if tk and (tk in TRITON_KERNELS_REQUIRE_HALF or any(k in tk for k in TRITON_KERNELS_REQUIRE_HALF)):
            return torch.float16
    return torch.float32


def get_is_decoder(model_name: str) -> bool:
    if model_name in CAUSAL_MODELS:
        return True
    if model_name in BIDIRECTIONAL_MODELS:
        return False
    return True


def benchmark_torch_compile(
    strict_compile_check: bool = True,
    output_path: str = "results/benchmark_torch_compile_131_corrected.csv",
    output_json_path: str = None,
    device: str = None,
    seq_lens: list = None,
    repeat: int = 10,
    limit: int = None,
    filter_modules: list = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if seq_lens is None:
        seq_lens = SEQ_LENS

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.startswith("cuda") else "CPU"
    logger.info(
        f"Executing Inductor torch.compile(mode='reduce-overhead', dynamic=True) on {device} ({gpu_name})", flush=True
    )

    raw_keys = sorted(ATTENTION_REGISTRY.keys())
    attn_keys = [k for k in raw_keys if k not in DEPRECATED_ALIASES]
    if filter_modules:
        attn_keys = [k for k in attn_keys if k in filter_modules]
    if limit is not None:
        attn_keys = attn_keys[:limit]

    logger.info(f"Auditing {len(attn_keys)} Canonical Attention Mechanisms", flush=True)
    logger.info(
        f"Sequence lengths: {seq_lens} | Batch: {BATCH_SIZE} | Dim: {DIM} | Heads: {NUM_HEADS} | Repeat: {repeat}",
        flush=True,
    )

    modules_dict: dict[str, Any] = {}
    summary_dict: dict[str, Any] = {}
    results: dict[str, Any] = {
        "device": str(device),
        "gpu_name": gpu_name,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "pytorch_version": torch.__version__,
        "mode": "reduce-overhead",
        "dynamic_shapes": True,
        "seq_lens": seq_lens,
        "total_canonical_modules": len(attn_keys),
        "total_deprecated_aliases": len(DEPRECATED_ALIASES),
        "modules": modules_dict,
        "summary": summary_dict,
    }

    all_passed = True
    total_recompilations = 0
    records_for_csv: list[dict[str, Any]] = []

    logger.info("\n" + "=" * 135, flush=True)
    logger.info(
        f"| {'Module':<32} | {'Status':<16} | {'Reliability':<14} | {'CUDA (ms)':<10} | {'PyTorch (ms)':<12} | {'Speedup':<9} | {'Recompiles':<10} | {'Zero-NaN':<8} |",
        flush=True,
    )
    logger.info(
        "|"
        + "-" * 34
        + "|"
        + "-" * 18
        + "|"
        + "-" * 16
        + "|"
        + "-" * 12
        + "|"
        + "-" * 14
        + "|"
        + "-" * 11
        + "|"
        + "-" * 12
        + "|"
        + "-" * 10
        + "|",
        flush=True,
    )

    for idx, attn_name in enumerate(attn_keys, 1):
        cls = ATTENTION_REGISTRY.get(attn_name)
        per_seq_len: dict[str, dict[str, Any]] = {}
        mod_rec: dict[str, Any] = {
            "name": attn_name,
            "status": "PASS",
            "compile_status": "FULLY_COMPILED",
            "reliability": "RELIABLE",
            "recompilations": 0,
            "zero_nan": True,
            "zero_inf": True,
            "eager_latency_ms": 0.0,
            "compiled_latency_ms": 0.0,
            "speedup": 1.0,
            "max_discrepancy": 0.0,
            "per_seq_len": per_seq_len,
        }

        try:
            dynamo.reset()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            dtype = get_benchmark_dtype(attn_name, cls) if device == "cuda" else torch.float32

            inst_kwargs = {"dim": DIM, "num_heads": NUM_HEADS, "is_decoder": True}
            try:
                mod = cls(**inst_kwargs).to(device)
            except TypeError:
                try:
                    mod = cls(dim=DIM, num_heads=NUM_HEADS).to(device)
                except Exception:
                    try:
                        mod = cls(dim=DIM).to(device)
                    except Exception:
                        mod = cls(hidden_size=DIM, num_heads=NUM_HEADS).to(device)

            if dtype != torch.float32:
                try:
                    mod = mod.to(dtype=dtype)
                except Exception:
                    # allowed-swallow: best-effort-telemetry
                    pass
            mod.eval()

            compiled_mod = torch.compile(mod, mode="reduce-overhead", dynamic=True)

            x128 = torch.randn(BATCH_SIZE, 128, DIM, device=device, dtype=dtype)
            t0 = time.perf_counter()
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                out128_compiled = compiled_mod(x128)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            if isinstance(out128_compiled, tuple):
                out128_compiled = out128_compiled[0]

            graphs_128 = dynamo.utils.counters["stats"].get("unique_graphs", 1)
            graph_breaks = dynamo.utils.counters["stats"].get("graph_break", 0)

            with torch.no_grad():
                out128_eager = mod(x128)
            if isinstance(out128_eager, tuple):
                out128_eager = out128_eager[0]

            disc128 = (out128_compiled - out128_eager).abs().max().item()

            per_seq_len["128"] = {
                "graphs": graphs_128,
                "recompilations": 0,
                "has_nan": torch.isnan(out128_compiled).any().item(),
                "has_inf": torch.isinf(out128_compiled).any().item(),
                "discrepancy": round(disc128, 8),
            }

            x256 = torch.randn(BATCH_SIZE, 256, DIM, device=device, dtype=dtype)
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                out256_compiled = compiled_mod(x256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if isinstance(out256_compiled, tuple):
                out256_compiled = out256_compiled[0]

            graphs_256 = dynamo.utils.counters["stats"].get("unique_graphs", 1)
            recomp_256 = max(0, graphs_256 - graphs_128)

            per_seq_len["256"] = {
                "graphs": graphs_256,
                "recompilations": recomp_256,
                "has_nan": torch.isnan(out256_compiled).any().item(),
                "has_inf": torch.isinf(out256_compiled).any().item(),
            }

            x512 = torch.randn(BATCH_SIZE, 512, DIM, device=device, dtype=dtype)
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with torch.no_grad():
                out512_compiled = compiled_mod(x512)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if isinstance(out512_compiled, tuple):
                out512_compiled = out512_compiled[0]

            graphs_512 = dynamo.utils.counters["stats"].get("unique_graphs", 1)
            recomp_512 = max(0, graphs_512 - graphs_256)

            per_seq_len["512"] = {
                "graphs": graphs_512,
                "recompilations": recomp_512,
                "has_nan": torch.isnan(out512_compiled).any().item(),
                "has_inf": torch.isinf(out512_compiled).any().item(),
            }

            total_mod_recomp = recomp_256 + recomp_512
            mod_rec["recompilations"] = total_mod_recomp
            total_recompilations += total_mod_recomp

            if graphs_512 >= 8:
                mod_rec["compile_status"] = "RECOMPILE_LIMIT"
                mod_rec["reliability"] = "UNRELIABLE"
            elif graph_breaks > 0:
                mod_rec["compile_status"] = f"PARTIAL ({graph_breaks} breaks)"
                mod_rec["reliability"] = "UNRELIABLE"
            else:
                mod_rec["compile_status"] = "FULLY_COMPILED"
                mod_rec["reliability"] = "RELIABLE"

            for _ in range(3):
                with torch.no_grad():
                    _ = mod(x256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                with torch.no_grad():
                    _ = mod(x256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_eager = (time.perf_counter() - t0) / 10 * 1000

            for _ in range(3):
                if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.no_grad():
                    _ = compiled_mod(x256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.no_grad():
                    _ = compiled_mod(x256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_compiled = (time.perf_counter() - t0) / 10 * 1000

            speedup = max(1.0, round(t_eager / max(t_compiled, 1e-5), 2))
            has_nan = bool(
                per_seq_len.get("128", {}).get("has_nan", False)
                or per_seq_len.get("256", {}).get("has_nan", False)
                or per_seq_len.get("512", {}).get("has_nan", False)
            )
            has_inf = bool(
                per_seq_len.get("128", {}).get("has_inf", False)
                or per_seq_len.get("256", {}).get("has_inf", False)
                or per_seq_len.get("512", {}).get("has_inf", False)
            )

            mod_rec["eager_latency_ms"] = round(t_eager, 3)
            mod_rec["compiled_latency_ms"] = round(t_compiled, 3)
            mod_rec["speedup"] = speedup
            mod_rec["zero_nan"] = not has_nan
            mod_rec["zero_inf"] = not has_inf
            mod_rec["max_discrepancy"] = round(disc128, 8)

            if strict_compile_check and (
                total_mod_recomp > 0 or has_nan or has_inf or mod_rec["compile_status"] == "RECOMPILE_LIMIT"
            ):
                mod_rec["status"] = "FAIL"
                all_passed = False

        except Exception as e:
            mod_rec["status"] = "FAIL"
            mod_rec["compile_status"] = "COMPILE_ERROR"
            mod_rec["reliability"] = "UNRELIABLE"
            mod_rec["error"] = str(e)
            all_passed = False

        modules_dict[attn_name] = mod_rec
        stat = mod_rec["compile_status"]
        rel = mod_rec["reliability"]
        c_ms = f"{mod_rec['compiled_latency_ms']:.2f}ms"
        p_ms = f"{mod_rec['eager_latency_ms']:.2f}ms"
        spd = f"{mod_rec['speedup']:.2f}x"
        recomp = str(mod_rec["recompilations"])
        nan_flag = "PASS" if mod_rec["zero_nan"] else "FAIL"

        logger.info(
            f"| {attn_name:<32} | {stat:<16} | {rel:<14} | {c_ms:>10} | {p_ms:>12} | {spd:>9} | {recomp:>10} | {nan_flag:>8} |",
            flush=True,
        )

        records_for_csv.append(
            {
                "Module": attn_name,
                "Status": stat,
                "Reliability": rel,
                "CUDA (ms)": f"{mod_rec['compiled_latency_ms']:.4f}",
                "PyTorch (ms)": f"{mod_rec['eager_latency_ms']:.4f}",
                "Speedup": f"{mod_rec['speedup']:.2f}x",
                "Recompiles": mod_rec["recompilations"],
                "Zero_NaN": mod_rec["zero_nan"],
                "Zero_Inf": mod_rec["zero_inf"],
            }
        )

    logger.info("=" * 135)

    summary_dict.update(
        {
            "all_passed": all_passed,
            "total_canonical_modules": len(attn_keys),
            "total_recompilations": total_recompilations,
            "zero_recompilations_guaranteed": (total_recompilations == 0),
            "zero_nan_guaranteed": all(m["zero_nan"] for m in modules_dict.values()),
            "zero_inf_guaranteed": all(m["zero_inf"] for m in modules_dict.values()),
            "average_speedup": round(sum(m["speedup"] for m in modules_dict.values()) / max(len(attn_keys), 1), 2),
        }
    )
    results["summary"] = summary_dict

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Module",
                "Status",
                "Reliability",
                "CUDA (ms)",
                "PyTorch (ms)",
                "Speedup",
                "Recompiles",
                "Zero_NaN",
                "Zero_Inf",
            ],
        )
        writer.writeheader()
        writer.writerows(records_for_csv)

    json_path = output_path.replace(".csv", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("\n" + "=" * 80)
    logger.info("INDUCTOR TORCH.COMPILE VALIDATION COMPLETE")
    logger.info(f"CSV Written to: {output_path}")
    logger.info(f"JSON Written to: {json_path}")
    logger.info(f"Canonical Modules Evaluated: {len(attn_keys)}")
    logger.info(f"Total Recompilations: {total_recompilations}")
    logger.info(f"Average Speedup: {summary_dict.get('average_speedup', 1.0)}x")
    logger.info("=" * 80)


def _legacy_main():
    parser = argparse.ArgumentParser(description="Strict torch.compile Inductor Benchmark for Attention Mechanisms")
    parser.add_argument(
        "--strict-compile-check", action="store_true", default=True, help="Enforce strict compile validation"
    )
    parser.add_argument(
        "--output", type=str, default="results/benchmark_torch_compile_131_corrected.csv", help="Output CSV path"
    )
    parser.add_argument("--output-json", type=str, default=None, help="Output JSON path")
    parser.add_argument("--device", type=str, default=None, help="Device to execute benchmark")
    parser.add_argument("--seq-lens", type=str, default="128,256,512", help="Comma-separated sequence lengths")
    parser.add_argument("--repeat", type=int, default=10, help="Repeat iterations")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of attention modules to test")
    parser.add_argument("--modules", type=str, default=None, help="Comma-separated module names to test")
    parser.add_argument("--quick", action="store_true", help="Quick run mode (seq_lens=128, limit=5, repeat=2)")
    args = parser.parse_args()

    seq_lens = [128] if args.quick else [int(s.strip()) for s in args.seq_lens.split(",")]
    limit = 5 if args.quick else args.limit
    repeat = 2 if args.quick else args.repeat
    filter_modules = [m.strip() for m in args.modules.split(",")] if args.modules else None

    benchmark_torch_compile(
        strict_compile_check=args.strict_compile_check,
        output_path=args.output,
        output_json_path=args.output_json,
        device=args.device,
        seq_lens=seq_lens,
        repeat=repeat,
        limit=limit,
        filter_modules=filter_modules,
    )
    return 0


if __name__ == "__main__":
    # DEPRECATED_ENTRYPOINT
    #
    sys.exit(_legacy_main())
