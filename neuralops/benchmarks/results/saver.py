#!/usr/bin/env python3
# Copyright (c) 2024-2026, Taha Majlesi
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/tahamajs/NeuralOps/graphs/contributors
"""
Multi-format saver (JSON, JSONL, CSV, Markdown, Parquet) for benchmark results

Implements saver functionality for NeuralOps.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from neuralops.benchmarks.results.schema import BenchmarkResult

LOG = logging.getLogger(__name__)

CATEGORY_MAP = {
    "unified": "01_unified_runs",
    "sweeps": "02_rank_sweeps",
    "zeroshot": "03_zeroshot_evals",
    "baseline": "04_baselines",
    "glue": "05_glue_finetuning",
    "adhoc": "06_adhoc_experiments",
    "misc": "07_misc_tests",
}


def resolve_category(module_type: str, dataset_name: str, task: str = "") -> str:
    """Determine structured results directory category."""
    ds = dataset_name.lower()
    if module_type == "baseline" or "baseline" in ds:
        return "04_baselines"
    if any(k in ds for k in ("arc", "hellaswag", "mmlu", "gsm8k")):
        return "03_zeroshot_evals"
    if any(k in ds for k in ("sst2", "mrpc", "qqp", "mnli", "qnli", "rte", "cola", "stsb", "wnli")):
        return "05_glue_finetuning"
    return "01_unified_runs"


def compute_result_path(result: BenchmarkResult, base_dir: Path | str = "results") -> Path:
    """
    Compute structured canonical path:
    results/<category>/<module>/<model>/<dataset>/rank_<rank>/<run_id>.json
    """
    mod_name = result.module.get("name", "baseline") if isinstance(result.module, dict) else str(result.module)
    mod_type = result.module.get("type", "attention") if isinstance(result.module, dict) else "attention"
    mdl_name = (
        result.model.get("name", "distilbert-base-uncased") if isinstance(result.model, dict) else str(result.model)
    )
    mdl_safe = mdl_name.replace("/", "_")
    ds_name = result.dataset.get("name", "sst2") if isinstance(result.dataset, dict) else str(result.dataset)
    rk = result.config.get("rank", 0) if isinstance(result.config, dict) else 0

    cat = resolve_category(mod_type, ds_name)
    target_dir = Path(base_dir) / cat / mod_name / mdl_safe / ds_name / f"rank_{rk}"
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{result.run_id}.json"


def save_json(result: BenchmarkResult, target_path: Path | str) -> Path:
    """Save canonical pretty-printed self-contained JSON with atomic write."""
    p = Path(target_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_suffix(f".tmp.{os.getpid()}_{uuid.uuid4().hex[:6]}")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(result.to_dict(), fp, indent=2, default=str)
    tmp_path.replace(p)
    return p


def save_jsonl_index(result: BenchmarkResult, index_path: Path | str) -> Path:
    """Append key summary row to rolling JSONL index concurrently and safely."""
    p = Path(index_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    summary_entry = {
        "run_id": result.run_id,
        "run_key": result.compute_run_key(),
        "timestamp": result.timestamp_end or result.timestamp_start,
        "status": result.status,
        "module": result.module.get("name", "") if isinstance(result.module, dict) else str(result.module),
        "module_type": result.module.get("type", "") if isinstance(result.module, dict) else "",
        "model": result.model.get("name", "") if isinstance(result.model, dict) else str(result.model),
        "dataset": result.dataset.get("name", "") if isinstance(result.dataset, dict) else str(result.dataset),
        "rank": result.config.get("rank", 0) if isinstance(result.config, dict) else 0,
        "training_type": getattr(result, "training_type", "finetune"),
        "accuracy": (result.metrics or {}).get("accuracy"),
        "f1": (result.metrics or {}).get("f1"),
        "loss": (result.metrics or {}).get("loss"),
        "perplexity": (result.metrics or {}).get("post_ppl") or (result.metrics or {}).get("perplexity"),
        "kd_gain": (result.metrics or {}).get("kd_gain"),
        "recovery_pct": (result.metrics or {}).get("recovery_pct"),
        "duration_s": (result.resources or {}).get("duration_s", 0.0),
        "peak_vram_mb": (result.resources or {}).get("peak_vram_mb", 0.0),
        "checksum": getattr(result, "checksum", ""),
    }
    with open(p, "a", encoding="utf-8") as fp:
        try:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        except (
            OSError,
            ImportError,
            AttributeError,
        ):  # allowed-swallow: file locking fallback on platforms without fcntl
            pass
        try:
            fp.write(json.dumps(summary_entry) + "\n")
            fp.flush()
        finally:
            try:
                import fcntl

                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            except (
                OSError,
                ImportError,
                AttributeError,
            ):  # allowed-swallow: file locking fallback on platforms without fcntl
                pass
    return p


def save_csv_index(result: BenchmarkResult, csv_path: Path | str) -> Path:
    """Append key summary row to rolling CSV index."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = not p.exists() or p.stat().st_size == 0

    row = {
        "run_id": result.run_id,
        "run_key": result.compute_run_key(),
        "timestamp": result.timestamp_end or result.timestamp_start,
        "status": result.status,
        "module": result.module.get("name", "") if isinstance(result.module, dict) else str(result.module),
        "module_type": result.module.get("type", "") if isinstance(result.module, dict) else "",
        "model": result.model.get("name", "") if isinstance(result.model, dict) else str(result.model),
        "dataset": result.dataset.get("name", "") if isinstance(result.dataset, dict) else str(result.dataset),
        "rank": result.config.get("rank", 0) if isinstance(result.config, dict) else 0,
        "training_type": getattr(result, "training_type", "finetune"),
        "pre_ppl": (result.metrics or {}).get("pre_ppl", ""),
        "post_ppl": (result.metrics or {}).get("post_ppl", ""),
        "post_ppl_stage1": (result.metrics or {}).get("post_ppl_stage1", ""),
        "post_ppl_stage2": (result.metrics or {}).get("post_ppl_stage2", ""),
        "accuracy": (result.metrics or {}).get("accuracy", ""),
        "f1": (result.metrics or {}).get("f1", ""),
        "loss": (result.metrics or {}).get("loss", ""),
        "perplexity": (result.metrics or {}).get("post_ppl") or (result.metrics or {}).get("perplexity", ""),
        "kd_gain": (result.metrics or {}).get("kd_gain", ""),
        "recovery_pct": (result.metrics or {}).get("recovery_pct", ""),
        "duration_s": (result.resources or {}).get("duration_s", "")
        or (result.resources or {}).get("train_duration_s", ""),
        "peak_vram_mb": (result.resources or {}).get("peak_vram_mb", ""),
        "checksum": getattr(result, "checksum", ""),
    }

    with open(p, "a", newline="", encoding="utf-8") as fp:
        try:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        except (
            OSError,
            ImportError,
            AttributeError,
        ):  # allowed-swallow: file locking fallback on platforms without fcntl
            pass
        try:
            writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            fp.flush()
        finally:
            try:
                import fcntl

                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            except (
                OSError,
                ImportError,
                AttributeError,
            ):  # allowed-swallow: file locking fallback on platforms without fcntl
                pass
    return p


def save_markdown_summary(result: BenchmarkResult, md_path: Path | str) -> Path:
    """Generate and write human-readable publication summary in Markdown."""
    p = Path(md_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    mod_name = result.module.get("name", "baseline") if isinstance(result.module, dict) else str(result.module)
    mdl_name = result.model.get("name", "") if isinstance(result.model, dict) else str(result.model)
    ds_name = result.dataset.get("name", "") if isinstance(result.dataset, dict) else str(result.dataset)
    rk = result.config.get("rank", 0) if isinstance(result.config, dict) else 0

    acc = (result.metrics or {}).get("accuracy")
    acc_str = f"{acc:.4f}" if isinstance(acc, (int, float)) else "N/A"
    f1 = (result.metrics or {}).get("f1")
    f1_str = f"{f1:.4f}" if isinstance(f1, (int, float)) else "N/A"
    loss = (result.metrics or {}).get("loss")
    loss_str = f"{loss:.4f}" if isinstance(loss, (int, float)) else "N/A"
    pre_ppl = (result.metrics or {}).get("pre_ppl")
    pre_ppl_str = f"{pre_ppl:.2f}" if isinstance(pre_ppl, (int, float)) else "N/A"
    post_ppl = (result.metrics or {}).get("post_ppl")
    post_ppl_str = f"{post_ppl:.2f}" if isinstance(post_ppl, (int, float)) else "N/A"
    rec_pct = (result.metrics or {}).get("recovery_pct")
    rec_pct_str = f"{rec_pct:.2f}%" if isinstance(rec_pct, (int, float)) else "N/A"
    kd_gain = (result.metrics or {}).get("kd_gain")
    kd_gain_str = f"{kd_gain:+.2f}" if isinstance(kd_gain, (int, float)) else "N/A"

    dur = (result.resources or {}).get("duration_s", 0.0) or (result.resources or {}).get("train_duration_s", 0.0)
    vram = (result.resources or {}).get("peak_vram_mb", 0.0)

    content = f"""# Benchmark Run Summary: {mod_name}

- **Run ID**: `{result.run_id}`
- **Status**: **{result.status.upper()}**
- **Timestamp**: {result.timestamp_start}
- **Git Commit**: `{result.git_commit[:10]}` (dirty={result.git_dirty})

| Field | Value |
|---|---|
| **Module** | `{mod_name}` |
| **Model** | `{mdl_name}` |
| **Dataset** | `{ds_name}` |
| **Rank** | `{rk}` |
| **Training Type** | `{getattr(result, "training_type", "finetune")}` |
| **Batch Size** | `{result.config.get("batch_size", 32)}` |

| Metric | Value |
|---|---|
| **Pre-KD Perplexity** | {pre_ppl_str} |
| **Post-KD Perplexity** | {post_ppl_str} |
| **Recovery %** | {rec_pct_str} |
| **KD Gain** | {kd_gain_str} |
| **Accuracy** | {acc_str} |
| **F1 Score** | {f1_str} |
| **Loss** | {loss_str} |
| **Duration (s)** | {dur}s |
| **Peak VRAM** | {vram} MB |

```bash
{result.reproducibility.reproduction_command or f"python -m neuralops.benchmarks run --module {mod_name} --model {mdl_name} --dataset {ds_name} --rank {rk}"}
```
"""
    with open(p, "w", encoding="utf-8") as fp:
        fp.write(content)
    return p


def save_parquet_index(result: BenchmarkResult, parquet_path: Path | str) -> Path:
    """Update columnar Parquet storage index for fast querying with pandas/dask."""
    p = Path(parquet_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    new_row = {
        "run_id": str(result.run_id),
        "run_key": str(result.compute_run_key()),
        "timestamp": str(result.timestamp_end or result.timestamp_start),
        "status": str(result.status),
        "module": str(result.module.get("name", "") if isinstance(result.module, dict) else result.module),
        "module_type": str(result.module.get("type", "") if isinstance(result.module, dict) else ""),
        "model": str(result.model.get("name", "") if isinstance(result.model, dict) else result.model),
        "dataset": str(result.dataset.get("name", "") if isinstance(result.dataset, dict) else result.dataset),
        "rank": int(result.config.get("rank", 0) if isinstance(result.config, dict) else 0),
        "training_type": str(getattr(result, "training_type", "finetune")),
        "pre_ppl": float((result.metrics or {}).get("pre_ppl") or 0.0),
        "post_ppl": float((result.metrics or {}).get("post_ppl") or 0.0),
        "post_ppl_stage1": float((result.metrics or {}).get("post_ppl_stage1") or 0.0),
        "post_ppl_stage2": float((result.metrics or {}).get("post_ppl_stage2") or 0.0),
        "recovery_pct": float((result.metrics or {}).get("recovery_pct") or 0.0),
        "kd_gain": float((result.metrics or {}).get("kd_gain") or 0.0),
        "accuracy": float((result.metrics or {}).get("accuracy") or 0.0),
        "f1": float((result.metrics or {}).get("f1") or 0.0),
        "loss": float((result.metrics or {}).get("loss") or 0.0),
        "duration_s": float(
            (result.resources or {}).get("duration_s") or (result.resources or {}).get("train_duration_s") or 0.0
        ),
        "peak_vram_mb": float((result.resources or {}).get("peak_vram_mb") or 0.0),
    }

    df_new = pd.DataFrame([new_row])
    if p.exists() and p.stat().st_size > 0:
        try:
            df_existing = pd.read_parquet(p)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined.to_parquet(p, index=False)
            return p
        except Exception as e:
            LOG.warning("Could not append to existing parquet index, creating new: %s", e)

    df_new.to_parquet(p, index=False)
    return p


def save_all_formats(
    result: BenchmarkResult,
    output_dir: Path | str = "results",
    require_parquet: bool = False,
) -> Dict[str, Path]:
    """Save the benchmark result across formats.

    .. deprecated::
        save_all_formats is deprecated; use MultiFormatSaver instead.
    """
    import warnings

    warnings.warn(
        "save_all_formats is deprecated; use MultiFormatSaver",
        DeprecationWarning,
        stacklevel=2,
    )
    out_dir = Path(output_dir)
    json_path = compute_result_path(result, base_dir=out_dir)
    md_path = json_path.with_suffix(".md")

    save_json(result, json_path)
    save_markdown_summary(result, md_path)

    jsonl_path = out_dir / "results.jsonl"
    save_jsonl_index(result, jsonl_path)

    csv_path = out_dir / "results.csv"
    save_csv_index(result, csv_path)

    saved: Dict[str, Path] = {
        "json": json_path,
        "markdown": md_path,
        "jsonl": jsonl_path,
        "csv": csv_path,
    }

    parquet_saved = False
    parquet_path = out_dir / "results.parquet"
    try:
        save_parquet_index(result, parquet_path)
        parquet_saved = parquet_path.exists()
    except Exception as exc:
        if require_parquet:
            raise RuntimeError(f"Parquet export failed: {exc}") from exc
        LOG.warning("Optional Parquet index export failed (%s); omitting from saved artifacts.", exc)

    if parquet_saved:
        saved["parquet"] = parquet_path

    # Record saved paths into result artifact metadata
    if hasattr(result, "artifacts") and result.artifacts is not None:
        result.artifacts.json_file = str(
            json_path.relative_to(out_dir) if json_path.is_relative_to(out_dir) else json_path
        )

    multi_saved = MultiFormatSaver(output_dir).save(result)
    saved.update(multi_saved)
    return saved


_SQLITE_LOCK = threading.Lock()


class MultiFormatSaver:
    """Unified multi-format persistence engine with atomic WAL guarantees and SQLite ledger.

    Writes simultaneously to:
      1. raw_results/<run_id>.json (canonical pretty JSON via atomic rename)
      2. .journal.jsonl (with os.fsync for write-ahead logging)
      3. summary_matrix.csv (rolling flattened tabular view)
      4. master_ledger.db (indexed SQLite relational storage)
    """

    def __init__(self, output_dir: Path | str = "results") -> None:
        self.output_dir = Path(output_dir)
        self.raw_results_dir = self.output_dir / "raw_results"
        self.journal_path = self.output_dir / ".journal.jsonl"
        self.summary_csv_path = self.output_dir / "summary_matrix.csv"
        self.ledger_db_path = self.output_dir / "master_ledger.db"
        self._lock = _SQLITE_LOCK

        # Initialize directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raw_results_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite ledger table with schemas, multi-column and single indices."""
        conn = sqlite3.connect(str(self.ledger_db_path), timeout=30.0)
        try:
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=30000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    transplanted_attention TEXT NOT NULL,
                    pre_train_steps INTEGER NOT NULL,
                    benchmark_suite TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    git_commit TEXT,
                    environment_json TEXT,
                    metrics_json TEXT,
                    metadata_json TEXT,
                    raw_result_json TEXT NOT NULL
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_bm_model ON benchmark_runs (model_name)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_bm_attn ON benchmark_runs (transplanted_attention)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_bm_suite ON benchmark_runs (benchmark_suite)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_bm_status ON benchmark_runs (status)")
            # Multi-column indices per Phase 50
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_model_attn ON benchmark_runs (model_name, transplanted_attention)"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_suite_time ON benchmark_runs (benchmark_suite, timestamp)")
            conn.commit()
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        """Backward-compatible alias for _init_db."""
        self._init_db()

    def _save_json(self, result: BenchmarkResult) -> Path:
        """Write canonical pretty JSON with atomic temporary file rename."""
        raw_json_path = self.raw_results_dir / f"{result.run_id}.json"
        tmp_json = raw_json_path.with_suffix(f".tmp.{os.getpid()}_{uuid.uuid4().hex[:6]}")
        with open(tmp_json, "w", encoding="utf-8") as fp:
            json.dump(result.to_dict(), fp, indent=2, default=str)
        tmp_json.replace(raw_json_path)
        return raw_json_path

    def _save_journal(self, result: BenchmarkResult) -> Path:
        """Append to write-ahead log with explicit buffer flush and os.fsync."""
        journal_entry = {
            "timestamp": result.timestamp or result.timestamp_end or result.timestamp_start,
            "event": "CASE_SUCCESS" if result.status == "success" else "CASE_FAILED",
            "run_id": result.run_id,
            "run_key": result.compute_run_key(),
            "model_name": result.model_name,
            "transplanted_attention": result.transplanted_attention,
            "pre_train_steps": result.pre_train_steps,
            "benchmark_suite": result.benchmark_suite,
            "device_type": result.device_type,
            "status": result.status,
            "metrics": result.metrics,
            "metadata": result.metadata,
        }
        line = json.dumps(journal_entry, default=str) + "\n"
        with open(self.journal_path, "a", encoding="utf-8") as f_wal:
            try:
                import fcntl

                fcntl.flock(f_wal.fileno(), fcntl.LOCK_EX)
            except (
                OSError,
                ImportError,
                AttributeError,
            ):  # allowed-swallow: file locking fallback on platforms without fcntl
                pass
            try:
                f_wal.write(line)
                f_wal.flush()
                try:
                    os.fsync(f_wal.fileno())
                except OSError:  # allowed-swallow: fsync unsupported on filesystem
                    pass
            finally:
                try:
                    import fcntl

                    fcntl.flock(f_wal.fileno(), fcntl.LOCK_UN)
                except (
                    OSError,
                    ImportError,
                    AttributeError,
                ):  # allowed-swallow: file locking fallback on platforms without fcntl
                    pass
        return self.journal_path

    def _save_csv(self, result: BenchmarkResult) -> Path:
        """Append flattened metric summary row to summary_matrix.csv."""
        write_header = not self.summary_csv_path.exists() or self.summary_csv_path.stat().st_size == 0
        csv_row = {
            "run_id": result.run_id,
            "timestamp": result.timestamp or result.timestamp_end or result.timestamp_start,
            "model_name": result.model_name,
            "transplanted_attention": result.transplanted_attention,
            "pre_train_steps": result.pre_train_steps,
            "benchmark_suite": result.benchmark_suite,
            "device_type": result.device_type,
            "status": result.status,
            "git_commit": result.git_commit,
        }
        if isinstance(result.metrics, dict):
            for m_key, m_val in result.metrics.items():
                if isinstance(m_val, (int, float, str, bool)):
                    csv_row[f"metric_{m_key}"] = m_val

        if not write_header:
            try:
                with open(self.summary_csv_path, "r", encoding="utf-8") as fp_in:
                    reader = csv.reader(fp_in)
                    existing_fields = next(reader, [])
                for ef in existing_fields:
                    if ef not in csv_row:
                        csv_row[ef] = ""
                fieldnames = existing_fields
                for k in csv_row.keys():
                    if k not in fieldnames:
                        fieldnames.append(k)
            except Exception:  # allowed-swallow: corrupted or unreadable existing csv header fallback
                fieldnames = list(csv_row.keys())
        else:
            fieldnames = list(csv_row.keys())

        with open(self.summary_csv_path, "a", newline="", encoding="utf-8") as fp_csv:
            try:
                import fcntl

                fcntl.flock(fp_csv.fileno(), fcntl.LOCK_EX)
            except (
                OSError,
                ImportError,
                AttributeError,
            ):  # allowed-swallow: file locking fallback on platforms without fcntl
                pass
            try:
                writer = csv.DictWriter(fp_csv, fieldnames=fieldnames, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow(csv_row)
                fp_csv.flush()
            finally:
                try:
                    import fcntl

                    fcntl.flock(fp_csv.fileno(), fcntl.LOCK_UN)
                except (
                    OSError,
                    ImportError,
                    AttributeError,
                ):  # allowed-swallow: file locking fallback on platforms without fcntl
                    pass
        return self.summary_csv_path

    def _save_sqlite(self, result: BenchmarkResult) -> Path:
        """Persist structured record to master_ledger.db with mutex and connection timeout."""
        env_json = json.dumps(
            result.environment.to_dict() if hasattr(result.environment, "to_dict") else result.environment, default=str
        )
        metrics_json = json.dumps(result.metrics or {}, default=str)
        metadata_json = json.dumps(result.metadata or {}, default=str)
        raw_result_str = json.dumps(result.to_dict(), default=str)

        with self._lock:
            conn = sqlite3.connect(str(self.ledger_db_path), timeout=30.0)
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    INSERT OR REPLACE INTO benchmark_runs (
                        run_id, timestamp, model_name, transplanted_attention,
                        pre_train_steps, benchmark_suite, device_type, status,
                        git_commit, environment_json, metrics_json, metadata_json,
                        raw_result_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.run_id,
                        result.timestamp or result.timestamp_end or result.timestamp_start,
                        result.model_name,
                        result.transplanted_attention,
                        result.pre_train_steps,
                        result.benchmark_suite,
                        result.device_type,
                        result.status,
                        result.git_commit,
                        env_json,
                        metrics_json,
                        metadata_json,
                        raw_result_str,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return self.ledger_db_path

    def save(self, result: BenchmarkResult) -> Dict[str, Path]:
        """Save a single BenchmarkResult synchronously across all 4 targets."""
        # 1. Raw JSON: raw_results/<run_id>.json
        raw_json_path = self._save_json(result)

        # 2. Write-Ahead Log: .journal.jsonl (with immediate flush & os.fsync)
        journal_path = self._save_journal(result)

        # 3. Flat CSV: summary_matrix.csv
        csv_path = self._save_csv(result)

        # 4. Relational Database: master_ledger.db (SQLite)
        ledger_path = self._save_sqlite(result)

        # Update result artifact path references
        result.artifacts.json_file = str(raw_json_path)

        return {
            "raw_json": raw_json_path,
            "journal": journal_path,
            "summary_csv": csv_path,
            "ledger_db": ledger_path,
        }


__all__ = [
    "CATEGORY_MAP",
    "resolve_category",
    "compute_result_path",
    "save_json",
    "save_jsonl_index",
    "save_csv_index",
    "save_markdown_summary",
    "save_parquet_index",
    "save_all_formats",
    "MultiFormatSaver",
]
