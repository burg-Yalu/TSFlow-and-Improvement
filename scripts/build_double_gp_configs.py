"""Generate controlled-ablation YAML configs for the Spatio-Temporal Double-GP Bridge study.

Creates 3 datasets x 5 new groups (G1-G5) = 15 configs in configs_double_gp/,
strictly aligned with the existing G0 (TSFlow_Original) baselines in configs_custom/.
"""

import copy
import hashlib
import json
from pathlib import Path

import yaml


OUT_DIR = Path("configs_double_gp")

DATASET_SPECS = {
    "etth1": {
        "dataset": "etth1",
        "freq": "H",
        "context_length": 24,
        "prediction_length": 24,
        "alpha": 1.0,
        "beta": 0.005,
        "g0_config": "configs_custom/etth1_T2_TSFlow_Original.yaml",
    },
    "jena": {
        "dataset": "jena_climate",
        "freq": "H",
        "context_length": 24,
        "prediction_length": 24,
        "alpha": 1.0,
        "beta": 0.005,
        "g0_config": "configs_custom/jena_T2_TSFlow_Original.yaml",
    },
    "exchange": {
        "dataset": "exchange_rate_nips",
        "freq": "B",
        "context_length": 30,
        "prediction_length": 30,
        "alpha": 0.3,
        "beta": 0.0005,
        "g0_config": "configs_custom/exchange_T7e_TSFlow.yaml",
    },
}


def make_base_config(spec: dict, seed: int = 1234) -> dict:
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
            "num_steps": 16,
            "solver": "midpoint",
            "matching": "random",
            "device": "cuda:0",
            "optimizer_params": {
                "lr": 0.001,
                "weight_decay": 0.0001,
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
            "max_epochs": 200,
            "num_sanity_val_steps": 0,
        },
        "evaluation_params": {
            "num_samples": 100,
            "use_validation_set": True,
            "eval_every": 20,
            "do_final_eval": True,
        },
        "seed": seed,
        "table7_row": "",
    }


def build_groups(spec: dict) -> dict:
    alpha = spec["alpha"]
    beta = spec["beta"]
    groups = {}

    # G1: Pure solver control (midpoint 16 steps = 32 NFE, identical linear path to G0)
    g1 = make_base_config(spec)
    g1["table7_row"] = "G1_Midpoint_Ctrl"
    g1["model_params"]["flow_gp_params"]["enabled"] = False
    groups["G1_Midpoint_Ctrl"] = g1

    # G2: Spatio-temporal Kronecker Double-GP Bridge, NO NOISE, l=1.5
    g2 = make_base_config(spec)
    g2["table7_row"] = "G2_DoubleGP_NoNoise_l1.5"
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

    # G3: Spatio-temporal Kronecker Double-GP Bridge, NO NOISE, l=2.0
    g3 = make_base_config(spec)
    g3["table7_row"] = "G3_DoubleGP_NoNoise_l2.0"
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

    # G4: Spatio-temporal Kronecker Double-GP Bridge, INCREASING NOISE (Table 2), l=2.0
    g4 = make_base_config(spec)
    g4["table7_row"] = "G4_DoubleGP_IncNoise_l2.0"
    g4["model_params"]["flow_gp_params"].update({
        "enabled": True,
        "l": 2.0,
        "alpha": alpha,
        "beta": beta,
        "noise_scheme": "increasing",
        "use_series_corr": True,
        "prior_mean": "linear",
    })
    groups["G4_DoubleGP_IncNoise_l2.0"] = g4

    # G5: Negative ablation — naive dimension-independent GP bridge (no L_series^T coupling), l=1.5
    g5 = make_base_config(spec)
    g5["table7_row"] = "G5_IndepGP_NoCorr_l1.5"
    g5["model_params"]["flow_gp_params"].update({
        "enabled": True,
        "l": 1.5,
        "alpha": alpha,
        "beta": 0.0,
        "noise_scheme": "none",
        "use_series_corr": False,
        "prior_mean": "linear",
    })
    groups["G5_IndepGP_NoCorr_l1.5"] = g5

    return groups


def verify_controlled_invariants(groups: dict):
    """Assert that non-ablation hyperparameters remain strictly locked across G1-G5."""
    ref = copy.deepcopy(groups["G1_Midpoint_Ctrl"])
    ref_mp = copy.deepcopy(ref["model_params"])
    ref_mp.pop("flow_gp_params")
    for name, cfg in groups.items():
        mp = copy.deepcopy(cfg["model_params"])
        mp.pop("flow_gp_params")
        assert mp == ref_mp, f"Non-flow_gp model_params drift in {name}!"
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
                "seed": cfg["seed"],
            })

    manifest_path = OUT_DIR / "config_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(manifest)} controlled ablation configs in {OUT_DIR}/")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
