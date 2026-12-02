"""Generate controlled official-benchmark YAML configs (400 epochs) for TSFlow Double-GP study.

Creates 3 official TSFlow benchmarks (traffic_nips, electricity_nips, solar_nips) x
3 groups (G0_TSFlow_Original, G2_DoubleGP_NoNoise_l1.5, G3_DoubleGP_NoNoise_l2.0) = 9 configs
in configs_double_gp_official/, strictly aligned with TSFlow's official 400-epoch settings.

Manifest order is Longest-Job-First (traffic -> electricity -> solar) so that on 2 GPUs x 4 workers
(8 parallel slots), all slow jobs start immediately in Wave 1 and the 9th job (solar G3) fills the
first freed solar slot with minimal total wall-clock time.
"""

import copy
import hashlib
import json
from pathlib import Path

import yaml


OUT_DIR = Path("configs_double_gp_official")

# Ordered Longest-Job-First (963 -> 370 -> 137 series) for optimal multi-GPU scheduling
DATASET_SPECS = {
    "traffic": {
        "dataset": "traffic_nips",
        "freq": "H",
        "context_length": 24,
        "prediction_length": 24,
        "alpha": 1.0,
    },
    "electricity": {
        "dataset": "electricity_nips",
        "freq": "H",
        "context_length": 24,
        "prediction_length": 24,
        "alpha": 1.0,
    },
    "solar": {
        "dataset": "solar_nips",
        "freq": "H",
        "context_length": 24,
        "prediction_length": 24,
        "alpha": 1.0,
    },
}


def make_base_config(spec: dict, seed: int = 6432) -> dict:
    """Matches TSFlow official configs_local/train_{solar,traffic}.yaml (400 epochs, seed 6432)."""
    return {
        "model": "conditional",
        "setting": "univariate",
        "model_params": {
            "backbone_params": {
                "input_dim": 1,
                "output_dim": 1,
                "step_emb": 64,
                "num_residual_blocks": 3,
                "residual_block": "s4",
                "hidden_dim": 64,
                "dropout": 0.0,
                "init_skip": False,
                "feature_skip": True,
                "bidirectional": True,
            },
            "freq": spec["freq"],
            "normalization": "longmean",
            "context_length": spec["context_length"],
            "prediction_length": spec["prediction_length"],
            "use_ema": True,
            "use_lags": True,
            "num_steps": 32,
            "solver": "euler",
            "matching": "random",
            "device": "cuda:0",
            "optimizer_params": {
                "lr": 0.001,
                "weight_decay": 0.0,
            },
            "prior_params": {
                "kernel": "ou",
                "gamma": 1,
                "context_freqs": 14,
            },
            "ema_params": {
                "beta": 0.9999,
                "update_after_step": 128,
                "update_every": 1,
            },
            "flow_gp_params": {
                "enabled": False,
                "l": 2.0,
                "alpha": spec["alpha"],
                "beta": 0.0,
                "noise_scheme": "none",
                "use_series_corr": True,
                "prior_mean": "linear",
                "series_cov_mode": "prior_kernel",
            },
        },
        "dataset_params": {
            "dataset": spec["dataset"],
            "num_batches_per_epoch": 128,
            "batch_size": 64,
        },
        "trainer_params": {
            "gradient_clip_val": 0.5,
            "max_epochs": 400,
            "num_sanity_val_steps": 0,
        },
        "evaluation_params": {
            "num_samples": 16,
            "use_validation_set": True,
            "eval_every": 20,
            "do_final_eval": True,
        },
        "seed": seed,
        "table7_row": "",
    }


def build_groups(spec: dict) -> dict:
    alpha = spec["alpha"]
    groups = {}

    # G0: Official TSFlow Original baseline (Euler 32 steps = 32 NFE, linear path)
    g0 = make_base_config(spec)
    g0["table7_row"] = "G0_TSFlow_Original"
    g0["model_params"]["solver"] = "euler"
    g0["model_params"]["num_steps"] = 32
    g0["model_params"]["flow_gp_params"]["enabled"] = False
    groups["G0_TSFlow_Original"] = g0

    # G2: Spatio-Temporal Kronecker Double-GP Bridge, NO NOISE, l=1.5 (Midpoint 16 steps = 32 NFE)
    g2 = make_base_config(spec)
    g2["table7_row"] = "G2_DoubleGP_NoNoise_l1.5"
    g2["model_params"]["solver"] = "midpoint"
    g2["model_params"]["num_steps"] = 16
    g2["model_params"]["flow_gp_params"].update({
        "enabled": True,
        "l": 1.5,
        "alpha": alpha,
        "beta": 0.0,
        "noise_scheme": "none",
        "use_series_corr": True,
        "prior_mean": "linear",
    })
    groups["G2_DoubleGP_NoNoise_l1.5"] = g2

    # G3: Spatio-Temporal Kronecker Double-GP Bridge, NO NOISE, l=2.0 (Midpoint 16 steps = 32 NFE)
    g3 = make_base_config(spec)
    g3["table7_row"] = "G3_DoubleGP_NoNoise_l2.0"
    g3["model_params"]["solver"] = "midpoint"
    g3["model_params"]["num_steps"] = 16
    g3["model_params"]["flow_gp_params"].update({
        "enabled": True,
        "l": 2.0,
        "alpha": alpha,
        "beta": 0.0,
        "noise_scheme": "none",
        "use_series_corr": True,
        "prior_mean": "linear",
    })
    groups["G3_DoubleGP_NoNoise_l2.0"] = g3

    return groups


def verify_controlled_invariants(groups: dict):
    """Assert that non-ablation hyperparameters remain strictly locked across G0, G2, G3."""
    ref = copy.deepcopy(groups["G0_TSFlow_Original"])
    ref_mp = copy.deepcopy(ref["model_params"])
    for k in ("flow_gp_params", "solver", "num_steps"):
        ref_mp.pop(k)
    for name, cfg in groups.items():
        mp = copy.deepcopy(cfg["model_params"])
        solver = mp.pop("solver")
        steps = mp.pop("num_steps")
        mp.pop("flow_gp_params")
        nfe = steps * (2 if solver == "midpoint" else 1)
        assert nfe == 32, f"Equal-compute 32 NFE violated in {name}: {nfe}"
        assert mp == ref_mp, f"Non-ablation model_params drift in {name}!"
        assert cfg["dataset_params"] == ref["dataset_params"], f"dataset_params drift in {name}!"
        assert cfg["trainer_params"] == ref["trainer_params"], f"trainer_params drift in {name}!"
        assert cfg["evaluation_params"] == ref["evaluation_params"], f"evaluation_params drift in {name}!"
        assert cfg["seed"] == ref["seed"], f"seed drift in {name}!"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for ds_key, spec in DATASET_SPECS.items():
        groups = build_groups(spec)
        verify_controlled_invariants(groups)
        for group_name, cfg in groups.items():
            fname = f"{ds_key}__{group_name}.yaml"
            fpath = OUT_DIR / fname
            content = yaml.safe_dump(cfg, sort_keys=False)
            fpath.write_text(content, encoding="utf-8")
            cfg_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
            fgp = cfg["model_params"]["flow_gp_params"]
            manifest.append({
                "dataset_key": ds_key,
                "dataset": spec["dataset"],
                "group": group_name,
                "config_path": str(fpath),
                "config_hash": cfg_hash,
                "solver": cfg["model_params"]["solver"],
                "num_steps": cfg["model_params"]["num_steps"],
                "nfe": cfg["model_params"]["num_steps"] * (2 if cfg["model_params"]["solver"] == "midpoint" else 1),
                "flow_gp_enabled": fgp["enabled"],
                "l": fgp["l"],
                "alpha": fgp["alpha"],
                "beta": fgp["beta"],
                "noise_scheme": fgp["noise_scheme"],
                "use_series_corr": fgp["use_series_corr"],
                "prior_mean": fgp["prior_mean"],
                "max_epochs": cfg["trainer_params"]["max_epochs"],
                "seed": cfg["seed"],
            })

    manifest_path = OUT_DIR / "config_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(manifest)} official 400-epoch configs in {OUT_DIR}/")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
