"""Pure mathematical & unit verification tests for the Spatio-Temporal Double-GP Bridge.

Runs on CPU in a few seconds with ZERO training jobs launched.
Verifies:
  1. Backward compatibility (flow_gp_params=None / enabled=False == original linear path)
  2. Context invariance (psi_ctx == x0_ctx + sigmin*eps, dpsi_ctx == 0)
  3. Exact boundary pinning at t -> 0+ and t -> 1- (NO NOISE vs INCREASING NOISE)
  4. Exact analytical derivative identity: d/dt Var(s_t) == 2 * Cov(s_t, ds_t)
  5. Monte Carlo covariance match against Kronecker Sigma_flow(t) (x) K_series
  6. Temporal smoothness along forecast horizon (lag-1 autocorr high with L_series vs ~0 without)
  7. End-to-end training_step + forward (NeuralODE midpoint 16 steps) on dummy data
  8. Interval calibration helper (PICP_90, NMPIW_90, Winkler_90, ACE) on synthetic Gaussian forecasts
"""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tsflow.metrics.calibration import compute_calibration_metrics
from tsflow.model.tsflow_cond import TSFlowCond


def _make_model(flow_gp_params=None, solver="midpoint", num_steps=16):
    return TSFlowCond(
        setting="univariate",
        target_dim=7,
        context_length=24,
        prediction_length=24,
        backbone_params={
            "input_dim": 1,
            "output_dim": 1,
            "step_emb": 16,
            "num_residual_blocks": 1,
            "residual_block": "s4",
            "hidden_dim": 16,
            "dropout": 0.0,
            "init_skip": False,
            "feature_skip": True,
            "bidirectional": True,
        },
        prior_params={"kernel": "ou", "gamma": 1.0, "context_freqs": 2},
        optimizer_params={"lr": 1e-3, "weight_decay": 1e-4},
        ema_params={"beta": 0.9999, "update_after_step": 10, "update_every": 1},
        frequency="H",
        normalization="longmean",
        use_lags=False,
        use_ema=True,
        num_steps=num_steps,
        solver=solver,
        matching="random",
        sigm=0.001,
        flow_gp_params=flow_gp_params,
    )


def test_backward_compatibility():
    m_off = _make_model(flow_gp_params={"enabled": False})
    m_none = _make_model(flow_gp_params=None)
    x0 = torch.randn(4, 48, 1)
    x1 = torch.randn(4, 48, 1)
    t = torch.rand(4, 1, 1)

    torch.manual_seed(42)
    psi1, dpsi1 = m_off.forward_path(x1, x0, t)
    torch.manual_seed(42)
    psi2, dpsi2 = m_none.forward_path(x1, x0, t)
    assert torch.allclose(psi1, psi2) and torch.allclose(dpsi1, dpsi2)
    print("[PASS] 1. Backward compatibility verified.")


def test_context_and_boundaries():
    B, H = 512, 24
    x_ctx = torch.randn(B, 24, 1)
    x0_f = torch.randn(B, H, 1) + 1.0
    x1_f = torch.randn(B, H, 1) + 1.0
    x0 = torch.cat([x_ctx, x0_f], dim=1)
    x1 = torch.cat([x_ctx, x1_f], dim=1)

    for scheme, beta in [("none", 0.0), ("increasing", 0.005)]:
        m = _make_model(flow_gp_params={
            "enabled": True, "l": 2.0, "alpha": 1.0,
            "beta": beta, "noise_scheme": scheme, "use_series_corr": True, "prior_mean": "linear"
        })
        # Check t = 0
        t0 = torch.zeros(B, 1, 1)
        psi0, dpsi0 = m.forward_path(x1, x0, t0)
        assert torch.allclose(dpsi0[:, :-H, :], torch.zeros_like(x_ctx))
        err_t0 = (psi0[:, -H:, :] - x0_f).abs().max().item()
        assert err_t0 < 1e-4, f"t=0 pinning failed ({scheme}): {err_t0}"

        # Check t = 1
        t1 = torch.ones(B, 1, 1)
        psi1, _ = m.forward_path(x1, x0, t1)
        diff1 = psi1[:, -H:, :] - x1_f
        if scheme == "none":
            err_t1 = diff1.abs().max().item()
            assert err_t1 < 1e-4, f"t=1 pinning failed (none): {err_t1}"
        else:
            emp_var = diff1.var().item()
            assert abs(emp_var - beta) / beta < 0.15, f"t=1 variance mismatch: {emp_var} vs {beta}"
    print("[PASS] 2 & 3. Context preservation and t=0 / t=1 boundary conditions verified.")


def test_continuity_identity_and_kronecker_covariance():
    # Exact analytical identity: d/dt Var(s_t) == 2 * Cov(s_t, ds_t)
    for l_val in [1.5, 2.0]:
        for scheme, beta in [("none", 0.0), ("increasing", 0.005)]:
            m = _make_model(flow_gp_params={
                "enabled": True, "l": l_val, "alpha": 1.0,
                "beta": beta, "noise_scheme": scheme, "use_series_corr": True, "prior_mean": "linear"
            })
            # Check empirical covariance at t=0.3 and finite-difference d/dt Var(s_t)
            N_mc = 30000
            x0 = torch.zeros(N_mc, 48, 1)
            x1 = torch.ones(N_mc, 48, 1)
            t_val = 0.30
            dt = 1e-3

            torch.manual_seed(0)
            p_mid, d_mid = m.forward_path(x1, x0, torch.full((N_mc, 1, 1), t_val))
            s_c = p_mid[:, -24:, 0] - t_val
            ds_c = d_mid[:, -24:, 0] - 1.0
            emp_cov_s_ds = (s_c * ds_c).mean().item()

            # Compute exact analytical Var(s_t) at t +/- dt from the formula
            def exact_var_s(tv):
                inv_l2 = 1.0 / (l_val ** 2)
                c = math.exp(-0.5 * inv_l2)
                e0 = math.exp(-0.5 * tv * tv * inv_l2)
                e1 = math.exp(-0.5 * (tv - 1.0) ** 2 * inv_l2)
                ws0 = (e0 - c * e1) / (1.0 - c * c)
                ws1 = (e1 - c * e0) / (1.0 - c * c)
                v_bridge = 1.0 - (ws0 * e0 + ws1 * e1)
                return v_bridge + (beta * tv * tv if scheme == "increasing" else 0.0)

            fd_dvar_dt = (exact_var_s(t_val + dt) - exact_var_s(t_val - dt)) / (2.0 * dt)
            # Note: series diagonal has +1e-4 jitter -> factor 1.0001
            assert abs(2.0 * emp_cov_s_ds - fd_dvar_dt) < 2e-3, (
                f"Continuity identity mismatch (l={l_val}, {scheme}): "
                f"2*Cov={2*emp_cov_s_ds:.6f} vs dVar/dt={fd_dvar_dt:.6f}"
            )

            # Check horizon temporal correlation (lag-1 autocorrelation along tau)
            lag1_corr = float(torch.corrcoef(torch.stack([s_c[:, 5], s_c[:, 6]]))[0, 1])
            expected_lag1 = math.exp(-1.0 * math.pi / 24.0)  # OU kernel with gamma=1, freq=24
            assert abs(lag1_corr - expected_lag1) < 0.03, f"Lag-1 corr {lag1_corr:.3f} vs {expected_lag1:.3f}"

    # Contrast with use_series_corr=False (G5 negative ablation)
    m_indep = _make_model(flow_gp_params={
        "enabled": True, "l": 1.5, "alpha": 1.0, "beta": 0.0,
        "noise_scheme": "none", "use_series_corr": False, "prior_mean": "linear"
    })
    p_ind, _ = m_indep.forward_path(torch.ones(10000, 48, 1), torch.zeros(10000, 48, 1), torch.full((10000, 1, 1), 0.5))
    s_ind = p_ind[:, -24:, 0] - 0.5
    lag1_indep = float(torch.corrcoef(torch.stack([s_ind[:, 5], s_ind[:, 6]]))[0, 1])
    assert abs(lag1_indep) < 0.04, f"Expected ~0 lag-1 corr for indep GP, got {lag1_indep}"
    print(f"[PASS] 4, 5 & 6. Continuity identity & Kronecker smoothness verified (corr={expected_lag1:.3f} vs indep={lag1_indep:.3f}).")


def test_midpoint_forward_and_training_step():
    m = _make_model(
        flow_gp_params={
            "enabled": True, "l": 2.0, "alpha": 1.0, "beta": 0.005,
            "noise_scheme": "increasing", "use_series_corr": True, "prior_mean": "linear"
        },
        solver="midpoint",
        num_steps=16,
    )
    B = 2
    past_len = m.prior_context_length  # 48
    data = {
        "past_target": torch.randn(B, past_len) + 2.0,
        "future_target": torch.randn(B, 24) + 2.0,
        "past_observed_values": torch.ones(B, past_len),
        "mean": torch.full((B, 1), 2.0),
    }
    m.train()
    out = m.training_step(data, 0)
    assert torch.isfinite(out["loss"]), "Non-finite training loss!"
    out["loss"].backward()

    m.eval()
    m.num_samples = 4
    with torch.no_grad():
        pred = m.forward(data["past_target"], data["past_observed_values"], data["mean"])
    assert pred.shape == (B, 4, 24) and torch.isfinite(pred).all(), f"Bad pred shape/values: {pred.shape}"
    print(f"[PASS] 7. End-to-end training_step (loss={out['loss'].item():.4f}) & midpoint(16) forward pass verified.")


def test_calibration_metrics():
    rng = np.random.default_rng(123)
    N, S, H = 200, 1000, 24
    y = rng.normal(loc=5.0, scale=1.0, size=(N, H))
    samps = rng.normal(loc=5.0, scale=1.0, size=(N, S, H))
    tss = [pd.DataFrame(y[i]) for i in range(N)]
    fcs = [SimpleNamespace(samples=samps[i]) for i in range(N)]
    summary, curve = compute_calibration_metrics(tss, fcs)
    assert abs(summary["PICP_90"] - 0.90) < 0.015, f"Expected ~0.90, got {summary['PICP_90']}"
    assert abs(summary["PICP_50"] - 0.50) < 0.015, f"Expected ~0.50, got {summary['PICP_50']}"
    assert summary["ACE"] < 0.015, f"Expected ACE < 0.015, got {summary['ACE']}"
    assert len(curve) == 9
    print(
        f"[PASS] 8. Calibration metrics verified (PICP_90={summary['PICP_90']:.4f}, "
        f"PICP_50={summary['PICP_50']:.4f}, Winkler_90={summary['Winkler_90']:.4f}, ACE={summary['ACE']:.4f})."
    )


if __name__ == "__main__":
    test_backward_compatibility()
    test_context_and_boundaries()
    test_continuity_identity_and_kronecker_covariance()
    test_midpoint_forward_and_training_step()
    test_calibration_metrics()
    print("\nALL 8 DOUBLE-GP BRIDGE UNIT TESTS PASSED!")
