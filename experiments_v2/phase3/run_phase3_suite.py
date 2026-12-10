"""Run the prespecified Phase 3 matrix and append auditable outcomes."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ["E1", "E2", "R0", "R1", "R2", "R3", "E3", "E5"]
FOLDS = [f"fold_{i:02d}" for i in range(1, 7)]


def jobs():
    # Six folds cover all 18 participants. The three-seed subset is folds 1-3.
    out = []
    for fold in FOLDS:
        out.extend((fold, model, 42) for model in MODELS)
    for fold in FOLDS[:3]:
        for seed in (43, 44):
            out.extend((fold, model, seed) for model in MODELS)
    # Separate subject-disjoint sentence holdout; one seed under the compute fallback.
    out.extend(("unseen_sentence", model, 42) for model in MODELS)
    out.extend((fold, "ridge", 42) for fold in FOLDS)
    out.append(("unseen_sentence", "ridge", 42))
    return out


def main():
    log_dir = HERE / "launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_path = HERE / "suite_progress.json"
    rows = []
    all_jobs = jobs()
    for n, (split, model, seed) in enumerate(all_jobs, 1):
        result_dir = HERE / "runs" / split / model / f"seed_{seed}"
        metrics_path = result_dir / "metrics.json"
        if metrics_path.exists():
            metric = json.loads(metrics_path.read_text(encoding="utf-8"))
            test_metrics = metric["test_metrics"]["test"]
            row = {"split": split, "model": model, "seed": seed, "status": "already_complete", "metrics_path": str(metrics_path.relative_to(ROOT)), "best_epoch": metric.get("best_epoch"), "validation_mrr": metric.get("validation_mrr"), "test_metrics": test_metrics}
            rows.append(row)
            with (ROOT / "reports_v2" / "experiment_log.md").open("a", encoding="utf-8") as f:
                f.write(f"\n### Phase 3 {split}/{model}/seed {seed} (previously completed)\n\n- Status: complete; existing metrics retained.\n- Validation MRR: {row['validation_mrr']:.6f}; best epoch {row['best_epoch']}. Test top-1/top-5/MRR: {test_metrics['top1']:.6f}/{test_metrics['top5']:.6f}/{test_metrics['mrr']:.6f}; unique predictions {test_metrics['unique_predictions']}; most-common prediction share {test_metrics['most_common_prediction_share']:.6f}.\n- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.\n")
            print(f"[{n}/{len(all_jobs)}] skip completed {split}/{model}/s{seed}", flush=True)
            continue
        if result_dir.exists():
            row = {"split": split, "model": model, "seed": seed, "status": "blocked_partial_output", "run_dir": str(result_dir.relative_to(ROOT))}
            rows.append(row)
            progress_path.write_text(json.dumps({"jobs_total": len(all_jobs), "jobs_finished": len(rows), "rows": rows}, indent=2), encoding="utf-8")
            print(f"Partial output exists; stopping at {split}/{model}/s{seed}", flush=True)
            raise SystemExit(2)
        cmd = [sys.executable, str(HERE / "train_cv_model.py"), "--split", split, "--model", model, "--seed", str(seed), "--epochs", "8"]
        log_path = log_dir / f"{n:03d}_{split}_{model}_s{seed}.txt"
        print(f"[{n}/{len(all_jobs)}] start {split}/{model}/s{seed}", flush=True)
        started = time.time()
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
            return_code = proc.wait()
        elapsed = time.time() - started
        row = {"split": split, "model": model, "seed": seed, "status": "complete" if return_code == 0 else "failed", "return_code": return_code, "runtime_seconds": elapsed, "stdout_log": str(log_path.relative_to(ROOT))}
        if metrics_path.exists():
            try:
                metric = json.loads(metrics_path.read_text(encoding="utf-8"))
                row.update({"best_epoch": metric.get("best_epoch"), "validation_mrr": metric.get("validation_mrr"), "test_metrics": metric.get("test_metrics", {}).get("test")})
            except Exception as exc:
                row["metrics_read_error"] = repr(exc)
        rows.append(row)
        progress_path.write_text(json.dumps({"jobs_total": len(all_jobs), "jobs_finished": len(rows), "last_updated_utc": datetime.now(timezone.utc).isoformat(), "rows": rows}, indent=2), encoding="utf-8")
        log_path_report = ROOT / "reports_v2" / "experiment_log.md"
        with log_path_report.open("a", encoding="utf-8") as f:
            f.write(f"\n### Phase 3 {split}/{model}/seed {seed}\n\n- Status: {row['status']} (exit {return_code}); runtime {elapsed:.1f}s.\n- Command: `{sys.executable} experiments_v2/phase3/train_cv_model.py --split {split} --model {model} --seed {seed} --epochs 8`\n- Launcher output: `{log_path.relative_to(ROOT)}`.\n")
            if "validation_mrr" in row:
                f.write(f"- Validation MRR: {row['validation_mrr']:.6f}; best epoch {row['best_epoch']}. Test top-1/top-5/MRR: {row['test_metrics']['top1']:.6f}/{row['test_metrics']['top5']:.6f}/{row['test_metrics']['mrr']:.6f}; unique predictions {row['test_metrics']['unique_predictions']}.\n")
            f.write("- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.\n")
        if return_code != 0:
            print(f"Stopping on failed job {split}/{model}/s{seed}", flush=True)
            raise SystemExit(return_code)
    print(json.dumps({"jobs_total": len(all_jobs), "jobs_finished": len(rows), "progress_path": str(progress_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
