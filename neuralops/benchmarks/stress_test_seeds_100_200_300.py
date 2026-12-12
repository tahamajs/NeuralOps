#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Multi-Seed Cross-Validation & Statistical Variance Stress Test for Seeds 100, 200, 300

Implements stress test seeds 100 200 300 functionality for NeuralOps.
"""

import argparse
import sys

import torch

from neuralops.benchmarks.multi_seed_stress_test_131_72 import run_stress_test

DEFAULT_SEEDS = [100, 200, 300]


def _legacy_main():
    parser = argparse.ArgumentParser(description="Multi-Seed Stress Test for Seeds 100, 200, 300")
    parser.add_argument(
        "--output",
        type=str,
        default="results/multi_seed_stress_test_seeds_100_200_300.csv",
        help="Path to save CSV output",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="results/multi_seed_stress_test_seeds_100_200_300.json",
        help="Path to save JSON output",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to execute benchmark",
    )
    parser.add_argument("--seeds", type=str, default="100,200,300", help="Comma-separated random seeds")
    parser.add_argument("--limit-attentions", type=int, default=None, help="Limit number of attention modules")
    parser.add_argument("--limit-compressors", type=int, default=None, help="Limit number of compressor modules")
    parser.add_argument("--quick", action="store_true", help="Quick mode (1 seed, 5 attentions, 5 compressors)")
    args = parser.parse_args()

    seeds = [100] if args.quick else [int(s.strip()) for s in args.seeds.split(",")]
    lim_attn = 5 if args.quick else args.limit_attentions
    lim_comp = 5 if args.quick else args.limit_compressors

    run_stress_test(
        device_str=args.device,
        seeds=seeds,
        limit_attentions=lim_attn,
        limit_compressors=lim_comp,
        output_csv=args.output,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    # DEPRECATED_ENTRYPOINT
    #
    sys.exit(_legacy_main())
