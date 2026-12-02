"""Multi-GPU parallel runner (no artificial VRAM cap) for the Double-GP Bridge ablation study.

Usage examples:
  # Preview planned jobs and current GPU status:
  .pixi/envs/default/bin/python scripts/run_double_gp_experiments.py --gpus 1,2,3 --dry-run

  # Run all 15 experiments on GPUs 1, 2, 3 (3 workers/GPU = 9 parallel) + auto-eval & package:
  .pixi/envs/default/bin/python -u scripts/run_double_gp_experiments.py --gpus 1,2,3 --workers-per-gpu 3 --auto-eval
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue
from typing import Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "configs_double_gp" / "config_manifest.json"
LOG_ROOT = REPO_ROOT / "logs_double_gp"
PYTHON_BIN = REPO_ROOT / ".pixi" / "envs" / "default" / "bin" / "python"


def query_gpus() -> List[Dict]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    gpus = []
    for line in res.stdout.strip().splitlines():
        if not line.strip():
            continue
        idx_s, name, used_s, total_s, util_s = [p.strip() for p in line.split(",")]
        used, total = float(used_s), float(total_s)
        gpus.append({
            "id": int(idx_s),
            "name": name,
            "used_mb": used,
            "total_mb": total,
            "free_mb": total - used,
            "ratio": used / total,
            "util": float(util_s),
        })
    return gpus


def print_gpu_table(gpus: List[Dict]):
    print("=" * 80, flush=True)
    print(" [GPU Status] No VRAM limit enforced (OOM-free scheduling across requested GPUs)", flush=True)
    print("-" * 80, flush=True)
    for g in gpus:
        print(
            f"  GPU {g['id']} [{g['name']}]: "
            f"{g['used_mb']:7.0f} / {g['total_mb']:7.0f} MB (free {g['free_mb']:7.0f} MB) | "
            f"Util {g['util']:4.0f}%",
            flush=True,
        )
    print("=" * 80, flush=True)


def find_existing_ok_run(logdir: Path) -> Optional[Path]:
    if not logdir.exists():
        return None
    for res_file in sorted(logdir.glob("*/results.yaml")):
        try:
            text = res_file.read_text(encoding="utf-8")
            if "status: ok" in text:
                return res_file.parent
        except OSError:
            continue
    return None


def build_cuda_env(gpu_id: int) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cuda_lib = "/usr/local/cuda-12.9/lib64"
    if os.path.isdir(cuda_lib):
        env["LIBRARY_PATH"] = f"{cuda_lib}:{env.get('LIBRARY_PATH', '')}".rstrip(":")
        env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_tsflow")
    return env


def run_single_job(job: Dict, gpu_id: int, log_root: Path) -> Dict:
    ds_key = job["dataset_key"]
    group = job["group"]
    cfg_path = REPO_ROOT / job["config_path"]
    logdir = log_root / ds_key / group
    logdir.mkdir(parents=True, exist_ok=True)
    stdout_log = logdir / "launcher_stdout.log"

    cmd = [
        str(PYTHON_BIN),
        str(REPO_ROOT / "bin" / "train_model.py"),
        "-c",
        str(cfg_path),
        "--logdir",
        str(logdir),
    ]
    t0 = time.time()
    print(f"[START] GPU {gpu_id} | {ds_key} / {group} -> {logdir}", flush=True)
    with open(stdout_log, "w", encoding="utf-8") as lf:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=build_cuda_env(gpu_id),
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - t0
    ok = proc.returncode == 0 and find_existing_ok_run(logdir) is not None
    status = "OK" if ok else f"FAIL(rc={proc.returncode})"
    print(f"[DONE ] GPU {gpu_id} | {ds_key} / {group} | {status} | {elapsed:.1f}s", flush=True)
    return {
        "dataset_key": ds_key,
        "group": group,
        "gpu_id": gpu_id,
        "returncode": proc.returncode,
        "ok": ok,
        "elapsed_s": round(elapsed, 1),
        "log_file": str(stdout_log),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Double-GP Bridge ablation experiments (no VRAM cap).")
    parser.add_argument("--suite", choices=["custom", "official"], default="custom", help="Experiment suite: custom (ETTh1/Jena/Exchange) or official (Solar/Electricity/Traffic 400ep)")
    parser.add_argument("--datasets", nargs="*", default=None, help="Filter dataset keys")
    parser.add_argument("--groups", nargs="*", default=None, help="Filter groups: G0_TSFlow_Original ...")
    parser.add_argument("--gpus", type=str, default="1,2,3", help="Comma-separated GPU IDs to use (default: 1,2,3)")
    parser.add_argument("--workers-per-gpu", type=int, default=3, help="Concurrent jobs per GPU (default: 3)")
    parser.add_argument("--force", action="store_true", help="Re-run even if a completed results.yaml exists")
    parser.add_argument("--auto-eval", action="store_true", help="Automatically run unified evaluation, CSV export, plotting, and packaging after training")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & GPU status without launching")
    args = parser.parse_args()

    if args.suite == "official":
        manifest_path = REPO_ROOT / "configs_double_gp_official" / "config_manifest.json"
        log_root = REPO_ROOT / "logs_double_gp_official"
    else:
        manifest_path = MANIFEST_PATH
        log_root = LOG_ROOT

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = []
    for entry in manifest:
        if args.datasets and entry["dataset_key"] not in args.datasets:
            continue
        if args.groups and entry["group"] not in args.groups:
            continue
        logdir = log_root / entry["dataset_key"] / entry["group"]
        existing = find_existing_ok_run(logdir)
        if existing is not None and not args.force:
            print(f"[SKIP ] Already completed: {entry['dataset_key']} / {entry['group']} ({existing.name})", flush=True)
            continue
        jobs.append(entry)

    gpus = query_gpus()
    print_gpu_table(gpus)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids:
        raise ValueError("No GPU IDs specified!")

    total_workers = len(gpu_ids) * args.workers_per_gpu
    print(f"Suite: {args.suite} | Planned jobs: {len(jobs)} | GPUs: {gpu_ids} | Workers/GPU: {args.workers_per_gpu} (Total parallel: {total_workers})", flush=True)
    for i, j in enumerate(jobs, 1):
        print(
            f"  {i:2d}. {j['dataset_key']:11s} | {j['group']:26s} | "
            f"solver={j['solver']}({j['num_steps']}) | GP={j['flow_gp_enabled']} "
            f"l={j['l']} alpha={j['alpha']} noise={j['noise_scheme']}(beta={j['beta']}) corr={j['use_series_corr']}",
            flush=True,
        )

    if args.dry_run:
        print("\n[DRY-RUN] No experiments were launched.", flush=True)
        return

    if jobs:
        slot_queue: Queue = Queue()
        # Round-robin fill so initial wave distributes evenly across GPUs
        for _ in range(args.workers_per_gpu):
            for gid in gpu_ids:
                slot_queue.put(gid)

        def _worker(idx_job) -> Dict:
            idx, job = idx_job
            if idx < total_workers:
                time.sleep(idx * 3.0)
            gid = slot_queue.get()
            try:
                return run_single_job(job, gid, log_root)
            finally:
                slot_queue.put(gid)

        t_all = time.time()
        summary = []
        with ThreadPoolExecutor(max_workers=total_workers) as pool:
            futs = [pool.submit(_worker, (i, job)) for i, job in enumerate(jobs)]
            for fut in as_completed(futs):
                summary.append(fut.result())

        log_root.mkdir(parents=True, exist_ok=True)
        (log_root / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        n_ok = sum(1 for r in summary if r["ok"])
        print(f"\n[TRAIN COMPLETE] Elapsed {(time.time() - t_all) / 60:.1f} min | {n_ok}/{len(summary)} succeeded.", flush=True)

    if args.auto_eval:
        eval_gpu = gpu_ids[0]
        print(f"\n[AUTO-EVAL] Running unified evaluation, CSV export, plotting & packaging on GPU {eval_gpu}...", flush=True)
        eval_cmd = [
            str(PYTHON_BIN),
            str(REPO_ROOT / "scripts" / "eval_and_report_double_gp.py"),
            "--suite",
            args.suite,
            "--device",
            "cuda:0",
            "--package",
        ]
        if args.suite == "official":
            eval_cmd.extend(["--eval-seed", "6432"])
        if args.datasets:
            eval_cmd.extend(["--datasets", *args.datasets])
        res = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=build_cuda_env(eval_gpu))
        if res.returncode != 0:
            raise RuntimeError(f"Auto-evaluation failed with return code {res.returncode}")
        print("[AUTO-EVAL] Completed successfully!", flush=True)


if __name__ == "__main__":
    main()
