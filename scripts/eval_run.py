import os
import sys
import yaml
import json
import hashlib
import numpy as np
import torch
from pathlib import Path
from gluonts.time_feature import time_features_from_frequency_str
from gluonts.evaluation import Evaluator, make_evaluation_predictions
from tsflow.dataset import get_gts_dataset
from tsflow.utils import create_transforms
from tsflow.utils.variables import get_season_length
from tsflow.utils.util import create_splitter
from bin.train_model import create_model

def evaluate_run(run_dir):
    run_dir = Path(run_dir)
    cfg_file = run_dir / "config.yaml"
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)
    
    model_params = config["model_params"]
    dataset_params = config["dataset_params"]
    evaluation_params = config["evaluation_params"]
    trainer_params = config["trainer_params"]
    dataset_name = dataset_params["dataset"]
    freq = model_params["freq"]
    prediction_length = model_params["prediction_length"]
    
    dataset = get_gts_dataset(dataset_name)
    target_dim = min(2000, int(dataset.metadata.feat_static_cat[0].cardinality))
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_params["device"] = device
    model = create_model(config["setting"], target_dim, model_params)
    best_ckpt_path = run_dir / "checkpoints" / "best.ckpt"
    print(f"Loading {best_ckpt_path} on {device}...")
    best_state_dict = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_state_dict, strict=True)
    model.eval()
    
    time_features = time_features_from_frequency_str(freq)
    transformation = create_transforms(
        time_features=time_features,
        prediction_length=prediction_length,
        freq=get_season_length(freq),
        train_length=len(dataset.train),
    )
    
    test_splitter = create_splitter(
        past_length=max(
            model_params["context_length"] + max(model.lags_seq),
            model.prior_context_length,
        ),
        future_length=prediction_length,
        mode="test",
    )
    
    eval_num_samples = evaluation_params.get("num_samples", 100)
    batch_size = max(1, 1024 * 64 // eval_num_samples)
    predictor = model.get_predictor(
        test_splitter,
        batch_size=batch_size,
        device=device,
    )
    
    print(f"Fitting transformation on train data ({len(dataset.train)} series)...")
    for _ in transformation.apply(dataset.train, is_train=True):
        pass
    print(f"Evaluating {dataset_name} with {eval_num_samples} samples...")
    transformed_testdata = transformation.apply(dataset.test, is_train=False)
    forecast_it, ts_it = make_evaluation_predictions(
        dataset=transformed_testdata,
        predictor=predictor,
        num_samples=eval_num_samples,
    )
    forecasts = list(forecast_it)
    tss = list(ts_it)
    
    evaluator = Evaluator(num_workers=1)
    metrics, _ = evaluator(tss, forecasts)
    metrics["CRPS"] = float(metrics["mean_wQuantileLoss"])
    select = ["CRPS", "ND", "NRMSE"]
    metrics_filtered = {k: float(metrics[k]) for k in select if k in metrics}
    print("Metrics evaluated:", metrics_filtered)
    
    cfg_hash = hashlib.sha256(cfg_file.read_bytes()).hexdigest()[:12]
    result = {
        "config": config,
        "config_hash": cfg_hash,
        "version": run_dir.name,
        "metrics": {"test": metrics_filtered},
        "checkpoint": "checkpoints/best.ckpt",
        "eval_num_samples": eval_num_samples,
        "epochs": trainer_params["max_epochs"],
        "status": "ok",
    }
    with open(run_dir / "results.json", "w") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)
    with open(run_dir / "results.yaml", "w") as fp:
        yaml.dump(result, fp)
    print(f"Saved results to {run_dir / 'results.yaml'}")

if __name__ == "__main__":
    run_dir = sys.argv[1]
    evaluate_run(run_dir)
