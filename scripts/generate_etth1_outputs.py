import os
import sys
import glob
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

def extract_results():
    print("=== 1. Extracting etth1_results_summary.csv ===")
    records = []
    log_dirs = sorted(glob.glob("logs_custom/etth1_*/*"))
    for d in log_dirs:
        res_file = os.path.join(d, "results.yaml")
        metrics_file = os.path.join(d, "metrics.jsonl")
        if not os.path.exists(res_file):
            print(f"Skipping {d}: results.yaml not found")
            continue
        with open(res_file, "r") as f:
            res = yaml.safe_load(f)
        
        best_val_crps = None
        if os.path.exists(metrics_file):
            val_crps_list = []
            with open(metrics_file, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    m = json.loads(line)
                    if m.get("val_CRPS") is not None:
                        val_crps_list.append(float(m["val_CRPS"]))
            if val_crps_list:
                best_val_crps = min(val_crps_list)
        
        cfg = res.get("config", {})
        if isinstance(cfg, str) or not isinstance(cfg, dict):
            cfg_path = os.path.join(d, "config.yaml")
            if os.path.exists(cfg_path):
                with open(cfg_path, "r") as fp:
                    cfg = yaml.safe_load(fp)
            elif isinstance(cfg, str) and os.path.exists(cfg):
                with open(cfg, "r") as fp:
                    cfg = yaml.safe_load(fp)
            else:
                cfg = {}
        
        metrics = res.get("metrics", {})
        if isinstance(metrics, dict) and "test" in metrics and isinstance(metrics["test"], dict):
            metrics = metrics["test"]
        if not isinstance(metrics, dict):
            print(f"Skipping {d}: metrics is not dict ({metrics})")
            continue
        
        parent_name = Path(d).parent.name
        model_cfg = cfg.get("table7_row") or parent_name
        dataset = cfg.get("dataset_params", {}).get("dataset", "unknown")
        seed = cfg.get("seed", 1234)
        
        test_crps = metrics.get("CRPS")
        test_nd = metrics.get("ND")
        test_nrmse = metrics.get("NRMSE")
        
        records.append({
            "dataset": dataset,
            "model_config": model_cfg,
            "seed": seed,
            "test_CRPS": test_crps,
            "test_ND": test_nd,
            "test_NRMSE": test_nrmse,
            "best_val_CRPS": best_val_crps
        })
    
    df = pd.DataFrame(records)
    df.to_csv("etth1_results_summary.csv", index=False)
    print("etth1_results_summary.csv generated successfully:")
    print(df.to_string())
    return df

def extract_training_loss():
    print("=== 2. Extracting etth1_training_loss.csv ===")
    t1_dirs = sorted(glob.glob("logs_custom/etth1_T1/*"))
    t2_dirs = sorted(glob.glob("logs_custom/etth1_T2/*"))
    
    t1_metrics = {}
    if t1_dirs:
        mfile = os.path.join(t1_dirs[-1], "metrics.jsonl")
        if os.path.exists(mfile):
            with open(mfile, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    m = json.loads(line)
                    t1_metrics[m["epoch"]] = {
                        "loss": m.get("train_loss"),
                        "val_CRPS": m.get("val_CRPS")
                    }
    
    t2_metrics = {}
    if t2_dirs:
        mfile = os.path.join(t2_dirs[-1], "metrics.jsonl")
        if os.path.exists(mfile):
            with open(mfile, "r") as f:
                for line in f:
                    if not line.strip(): continue
                    m = json.loads(line)
                    t2_metrics[m["epoch"]] = {
                        "loss": m.get("train_loss"),
                        "val_CRPS": m.get("val_CRPS")
                    }
    
    all_epochs = sorted(set(list(t1_metrics.keys()) + list(t2_metrics.keys())))
    rows = []
    for ep in all_epochs:
        rows.append({
            "epoch": ep,
            "etth1_T1_loss": t1_metrics.get(ep, {}).get("loss"),
            "etth1_T2_loss": t2_metrics.get(ep, {}).get("loss"),
            "etth1_T1_val_CRPS": t1_metrics.get(ep, {}).get("val_CRPS"),
            "etth1_T2_val_CRPS": t2_metrics.get(ep, {}).get("val_CRPS"),
        })
    
    df = pd.DataFrame(rows)
    df.to_csv("etth1_training_loss.csv", index=False)
    print(f"etth1_training_loss.csv generated successfully ({len(df)} epochs).")
    return df

def generate_prediction_trajectories():
    print("=== 3. Generating etth1_prediction_trajectories.png ===")
    import torch
    from tsflow.dataset import get_gts_dataset
    from bin.train_model import create_model
    from gluonts.evaluation.backtest import make_evaluation_predictions
    from gluonts.time_feature import time_features_from_frequency_str
    from tsflow.utils import create_transforms
    from tsflow.utils.variables import get_season_length
    from tsflow.utils.util import create_splitter

    t2_dirs = sorted(glob.glob("logs_custom/etth1_T2/*"))
    if not t2_dirs:
        print("No etth1_T2 dir found!")
        return
    run_dir = t2_dirs[-1]
    cfg_file = os.path.join(run_dir, "config.yaml")
    ckpt_file = os.path.join(run_dir, "checkpoints", "best.ckpt")
    if not os.path.exists(ckpt_file):
        ckpt_file = os.path.join(run_dir, "best_checkpoint.ckpt")
    
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)
    
    model_params = config["model_params"]
    dataset = get_gts_dataset("etth1")
    target_dim = min(2000, int(dataset.metadata.feat_static_cat[0].cardinality))
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_params["device"] = device
    model = create_model(config["setting"], target_dim, model_params)
    state_dict = torch.load(ckpt_file, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    freq = model_params["freq"]
    prediction_length = model_params["prediction_length"]
    context_length = model_params["context_length"]

    time_features = time_features_from_frequency_str(freq)
    transformation = create_transforms(
        time_features=time_features,
        prediction_length=prediction_length,
        freq=get_season_length(freq),
        train_length=len(dataset.train),
    )
    
    # Fit transformation on train
    for _ in transformation.apply(dataset.train, is_train=True):
        pass

    test_splitter = create_splitter(
        past_length=max(
            context_length + max(model.lags_seq),
            model.prior_context_length,
        ),
        future_length=prediction_length,
        mode="test",
    )
    
    eval_num_samples = 100
    batch_size = max(1, 1024 * 64 // eval_num_samples)
    predictor = model.get_predictor(
        test_splitter,
        batch_size=batch_size,
        device=device,
    )

    transformed_testdata = transformation.apply(dataset.test, is_train=False)
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=transformed_testdata,
        predictor=predictor,
        num_samples=eval_num_samples,
    )
    forecasts = list(forecast_it)
    tss = list(ts_it)

    # Plot first 3 windows
    num_windows = min(3, len(forecasts))
    fig, axes = plt.subplots(num_windows, 1, figsize=(14, 4.2 * num_windows), dpi=300)
    if num_windows == 1:
        axes = [axes]

    for idx in range(num_windows):
        ax = axes[idx]
        fc = forecasts[idx]
        ts = tss[idx]
        
        target_vals = np.asarray(ts.values).squeeze()
        full_window = target_vals[-(context_length + prediction_length):]
        x_ctx = np.arange(context_length)
        x_pred = np.arange(context_length, context_length + prediction_length)
        
        samples = np.asarray(fc.samples).squeeze()
        median = np.median(samples, axis=0)
        p25 = np.percentile(samples, 25, axis=0)
        p75 = np.percentile(samples, 75, axis=0)
        p5 = np.percentile(samples, 5, axis=0)
        p95 = np.percentile(samples, 95, axis=0)
        
        # Historical context
        ax.plot(x_ctx, full_window[:context_length], color="#2c3e50", linewidth=2.0, label="Historical Context (24h)", marker=".", markersize=4)
        # Ground Truth future
        ax.plot(x_pred, full_window[context_length:], color="#27ae60", linewidth=2.4, label="Ground Truth Target (24h)", marker="o", markersize=4)
        # TSFlow Median forecast
        ax.plot(x_pred, median, color="#c0392b", linewidth=2.2, linestyle="--", label="TSFlow Median Prediction", marker="s", markersize=4)
        # 50% Confidence band
        ax.fill_between(x_pred, p25, p75, color="#e67e22", alpha=0.45, label="50% Confidence Interval [p25, p75]")
        # 90% Confidence band
        ax.fill_between(x_pred, p5, p95, color="#f39c12", alpha=0.25, label="90% Confidence Interval [p5, p95]")
        
        # Vertical boundary line
        ax.axvline(x=context_length - 0.5, color="#7f8c8d", linestyle=":", linewidth=1.8, label="Forecast Horizon Start (t=0)")
        
        item_id = getattr(fc, "item_id", f"Series_{idx+1}")
        ax.set_title(f"TSFlow Probabilistic Forecast: ETTh1 - Window {idx+1} ({item_id})", fontsize=13, fontweight="bold", pad=8)
        ax.set_xlabel("Relative Time Steps (Hours) [0..23 Context | 24..47 Prediction Horizon]", fontsize=11)
        ax.set_ylabel("Standardized Value", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left", framealpha=0.92, facecolor="white", fontsize=9.5)
    
    plt.tight_layout()
    out_png = "etth1_prediction_trajectories.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{out_png} saved successfully (300 DPI).")

def package_delivery():
    print("=== 4. Packaging ETTh1 delivery archive ===")
    import subprocess
    cmd = """
    mkdir -p /mnt/sdb/home/liuqr/Project/2026-10/TSFlow/server_delivery_etth1_20261122
    cp etth1_results_summary.csv etth1_prediction_trajectories.png etth1_training_loss.csv server_delivery_etth1_20261122/
    tar -czvf tsflow_etth1_server_outputs.tar.gz server_delivery_etth1_20261122/
    echo "=== ETTh1 交付归档完成：tsflow_etth1_server_outputs.tar.gz ==="
    """
    res = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    print(res.stdout)

if __name__ == "__main__":
    extract_results()
    extract_training_loss()
    try:
        generate_prediction_trajectories()
    except Exception as e:
        import traceback
        traceback.print_exc()
    package_delivery()
