from typing import Tuple

import torch
from einops import rearrange
from ema_pytorch import EMA
from gluonts.torch.model.predictor import PyTorchPredictor
from gluonts.torch.util import lagged_sequence_values
from gluonts.transform.split import InstanceSplitter
from torchtyping import TensorType, patch_typeguard
from typeguard import typechecked

from tsflow.arch import BackboneModel
from tsflow.model._base import PREDICTION_INPUT_NAMES, TSFlowBase
from tsflow.utils.gaussian_process import Q0Dist, get_gp
from tsflow.utils.util import LongScaler
from tsflow.utils.variables import Prior, Setting

patch_typeguard()


class TSFlowCond(TSFlowBase):
    def __init__(
        self,
        setting: str,
        target_dim: int,
        context_length: int,
        prediction_length: int,
        backbone_params: dict,
        prior_params: dict,
        optimizer_params: dict,
        ema_params: dict,
        frequency: str,
        normalization: str | None = None,
        use_lags: bool = True,
        use_ema: bool = False,
        num_steps: int = 16,
        solver: str = "euler",
        matching: str = "random",
        sigm: float = 0.001,
        flow_gp_params: dict | None = None,
    ):
        super().__init__(
            context_length=context_length,
            prediction_length=prediction_length,
            prior_params=prior_params,
            optimizer_params=optimizer_params,
            frequency=frequency,
            normalization=normalization,
            use_lags=use_lags,
            use_ema=use_ema,
            num_steps=num_steps,
            solver=solver,
            matching=matching,
            sigm=sigm,
        )
        num_features = 2 + (len(self.lags_seq) if use_lags else 0)

        target_dim = target_dim if setting == Setting.MULTIVARIATE else 1

        if setting == Setting.UNIVARIATE:
            self.backbone = BackboneModel(
                **backbone_params,
                num_features=num_features,
                target_dim=target_dim,
            )
        else:
            self.backbone = BackboneModel(
                **backbone_params,
                num_features=num_features,
                target_dim=target_dim,
            )
        self.ema_backbone = EMA(self.backbone, **ema_params)
        self.setting = setting
        self.guidance_scale = 0
        self.sigmax = self.sigmin
        prior_kwargs = dict(prior_params)
        prior_kwargs.pop("iso", None)
        self.q0 = Q0Dist(
            **prior_kwargs,
            prediction_length=prediction_length,
            freq=self.freq,
            iso=prior_params.get("iso", 1e-1 if self.prior != Prior.ISO else 0),
        )

        # Optional Spatio-Temporal Kronecker Double-GP Flow Bridge (flow-time GP x series-time GP)
        self.flow_gp_params = dict(flow_gp_params) if flow_gp_params else {}
        self.use_flow_gp = bool(self.flow_gp_params.get("enabled", False))
        if self.use_flow_gp:
            gamma_val = float(prior_params.get("gamma", 1.0))
            series_mode = self.flow_gp_params.get("series_cov_mode", "prior_kernel")
            if series_mode == "posterior_corr":
                cov_s = self.q0.cov_reg.double()
            else:
                cov_s = get_gp(
                    self.prior,
                    torch.tensor(gamma_val, dtype=torch.float64),
                    prediction_length,
                    self.freq,
                )
            # Normalize to unit-diagonal correlation matrix so amplitude is controlled purely by (alpha, beta)
            std_s = torch.sqrt(torch.clamp(torch.diagonal(cov_s), min=1e-8))
            corr_s = cov_s / (std_s[:, None] * std_s[None, :])
            corr_s = corr_s + 1e-4 * torch.eye(prediction_length, dtype=torch.float64)
            L_series = torch.linalg.cholesky(corr_s).float()
            self.register_buffer("L_series", L_series, persistent=False)

    @typechecked
    def forward_path(
        self,
        x1: TensorType[float, "batch", "length", "num_series"],
        x0: TensorType[float, "batch", "length", "num_series"],
        t: TensorType[float],
    ) -> Tuple[
        TensorType[float, "batch", "length", "num_series"],
        TensorType[float, "batch", "length", "num_series"],
    ]:
        if not self.use_flow_gp:
            return super().forward_path(x1, x0, t)

        H = self.prediction_length
        # Keep observed historical context clean (x0_ctx == x1_ctx -> zero velocity target)
        psi_ctx = x0[:, :-H, :] + self.sigmin * torch.randn_like(x0[:, :-H, :])
        dpsi_ctx = torch.zeros_like(psi_ctx)

        x0_f, x1_f = x0[:, -H:, :], x1[:, -H:, :]
        B, _, C = x0_f.shape
        device, dtype = x0.device, x0.dtype

        l_val = float(self.flow_gp_params.get("l", 2.0))
        alpha_val = float(self.flow_gp_params.get("alpha", 1.0))
        beta_val = float(self.flow_gp_params.get("beta", 0.0))
        noise_scheme = str(self.flow_gp_params.get("noise_scheme", "none")).lower()
        use_series_corr = bool(self.flow_gp_params.get("use_series_corr", True))
        prior_mean_mode = str(self.flow_gp_params.get("prior_mean", "linear")).lower()

        # Closed-form 2x2 conditional GP bridge along flow time t in float64 (zero cancellation error)
        t_f64 = t.reshape(B).to(torch.float64)
        inv_l2 = 1.0 / (l_val * l_val)
        a2 = alpha_val * alpha_val
        c = torch.exp(torch.tensor(-0.5 * inv_l2, device=device, dtype=torch.float64))
        denom = a2 * (1.0 - c * c)

        e0 = torch.exp(-0.5 * (t_f64 * t_f64) * inv_l2)
        e1 = torch.exp(-0.5 * ((t_f64 - 1.0) ** 2) * inv_l2)
        k11_0, k11_1 = a2 * e0, a2 * e1
        k21_0 = -a2 * inv_l2 * t_f64 * e0
        k21_1 = -a2 * inv_l2 * (t_f64 - 1.0) * e1

        # Conditional mean weights A(t) = Sigma_12(t) @ Sigma_obs^{-1}, shape [B, 2, 2]
        w_s0 = (k11_0 - c * k11_1) / denom
        w_s1 = (k11_1 - c * k11_0) / denom
        w_d0 = (k21_0 - c * k21_1) / denom
        w_d1 = (k21_1 - c * k21_0) / denom

        # Conditional 2x2 flow covariance Sigma_flow(t) and analytical Cholesky L_flow(t)
        sig11 = torch.clamp(a2 - (w_s0 * k11_0 + w_s1 * k11_1), min=0.0)
        sig12 = -(w_s0 * k21_0 + w_s1 * k21_1)
        sig22 = torch.clamp(a2 * inv_l2 - (w_d0 * k21_0 + w_d1 * k21_1), min=0.0)

        eps_var = 1e-12
        L11 = torch.sqrt(sig11 + eps_var)
        L21 = torch.where(sig11 > eps_var, sig12 / L11, torch.zeros_like(sig12))
        L22 = torch.sqrt(torch.clamp(sig22 - L21 * L21, min=0.0))

        # Mean path: shift-equivariant linear prior mean (exact for LongScaler) or zero-mean SE GP
        t_bc = t_f64.to(dtype).view(B, 1, 1)
        if prior_mean_mode == "linear":
            mu_s = (1.0 - t_bc) * x0_f + t_bc * x1_f
            mu_d = x1_f - x0_f
        elif prior_mean_mode == "zero":
            mu_s = w_s0.to(dtype).view(B, 1, 1) * x0_f + w_s1.to(dtype).view(B, 1, 1) * x1_f
            mu_d = w_d0.to(dtype).view(B, 1, 1) * x0_f + w_d1.to(dtype).view(B, 1, 1) * x1_f
        else:
            raise ValueError(f"Unknown prior_mean mode: {prior_mean_mode}")

        # Kronecker spatio-temporal noise: L_flow(t) @ Z @ L_series^T
        Z = torch.randn((B, 2, H, C), device=device, dtype=dtype)
        if use_series_corr:
            Z = torch.einsum("bkhc,lh->bklc", Z, self.L_series.to(dtype))

        z0, z1 = Z[:, 0], Z[:, 1]
        psi_f = mu_s + L11.to(dtype).view(B, 1, 1) * z0
        dpsi_f = mu_d + L21.to(dtype).view(B, 1, 1) * z0 + L22.to(dtype).view(B, 1, 1) * z1

        # Optional Table-2 INCREASING NOISE: e(t) = sqrt(beta) * t * eta, de/dt = sqrt(beta) * eta
        if noise_scheme == "increasing" and beta_val > 0.0:
            eta = torch.randn((B, H, C), device=device, dtype=dtype)
            if use_series_corr:
                eta = torch.einsum("bhc,lh->blc", eta, self.L_series.to(dtype))
            sb = beta_val ** 0.5
            psi_f = psi_f + (sb * t_bc) * eta
            dpsi_f = dpsi_f + sb * eta
        elif noise_scheme not in ("none", "increasing"):
            raise ValueError(f"Unknown flow_gp noise_scheme: {noise_scheme}")

        psi = torch.cat([psi_ctx, psi_f], dim=-2)
        dpsi = torch.cat([dpsi_ctx, dpsi_f], dim=-2)
        return psi, dpsi

    @typechecked
    def _extract_features(
        self, data: dict
    ) -> Tuple[
        TensorType[float, "batch", "length", "num_series"],
        TensorType[float, "batch", "length", "num_series"],
        TensorType[float, "batch", "length", "num_series"],
        TensorType[float, "batch", 1, "num_series"],
        TensorType[float, "batch", 1, "num_series"],
        TensorType[float, "batch", "length", "num_series", "num_features"],
    ]:
        past = data["past_target"]
        future = data["future_target"]
        context_observed = data["past_observed_values"]
        mean = data["mean"]
        # id = data["id"]
        if self.setting == Setting.UNIVARIATE:
            past = rearrange(past, "... -> ... 1")
            future = rearrange(future, "... -> ... 1")
            context_observed = rearrange(context_observed, "... -> ... 1")
            mean = rearrange(data["mean"], "... -> ... 1")

        context = past[:, -self.context_length :]
        long_context = past[:, : -self.context_length]
        prior_context = past[:, -self.prior_context_length :]

        if isinstance(self.scaler, LongScaler):
            scaled_context, loc, scale = self.scaler(context, scale=mean)
        else:
            _, loc, scale = self.scaler(past, context_observed)
            scaled_context = context / scale
        scaled_long_context = (long_context - loc) / scale
        scaled_prior_context = (prior_context - loc) / scale
        scaled_future = (future - loc) / scale

        x1 = torch.cat([scaled_context, scaled_future], dim=-2)
        batch_size, length, c = x1.shape

        observation_mask = torch.zeros_like(x1)
        observation_mask[:, : -self.prediction_length] = context_observed[:, -self.context_length :]

        features = []
        if self.use_lags:
            lags = lagged_sequence_values(
                self.lags_seq,
                scaled_long_context,
                x1,
                dim=1,
            )
            features.append(lags)

        dist = self.q0.gp_regression(rearrange(scaled_prior_context, "b l c -> (b c) l"), self.prediction_length)

        fut = rearrange(dist.sample(), "(b c) l -> b l c", c=c)
        fut_mean = rearrange(dist.mean, "(b c) l -> b l c", c=c)
        fut_std = torch.diagonal(dist.covariance_matrix, dim1=-2, dim2=-1)
        fut_std = rearrange(fut_std, "(b c) ... -> b ... c", c=c)
        features.append(torch.cat([scaled_context, fut_mean], dim=-2).unsqueeze(-1))
        features.append(observation_mask.unsqueeze(-1))
        x0 = torch.cat([scaled_context, fut], dim=-2)

        features = torch.cat(features, dim=-1)
        return x1, x0, observation_mask, loc, scale, features

    @typechecked
    def training_step(self, data: dict, idx: int) -> dict:
        assert self.training is True
        x1, x0, _, _, _, features = self._extract_features(data)
        t = torch.rand((x1.shape[0], 1), device=self.device)
        loss = self.p_losses(x1, x0, t, features)
        self.log(
            "train_loss",
            loss,
            on_step=False,
            batch_size=x1.shape[0],
            on_epoch=True,
            logger=True,
        )
        return {"loss": loss}

    @typechecked
    def forward(
        self,
        past_target: TensorType[float, "batch", "length"] | TensorType[float, "batch", "length", "num_series"],
        past_observed_values: TensorType[float, "batch", "length"] | TensorType[float, "batch", "length", "num_series"],
        mean: TensorType[float, "batch", 1] | TensorType[float, "batch", 1, "num_series"] = None,
    ) -> (
        TensorType[float, "batch", "num_samples", "prediction_length"]
        | TensorType[float, "batch", "num_samples", "prediction_length", "num_series"]
    ):
        # This is only used during prediction
        past_target = past_target.to(self.device).repeat_interleave(self.num_samples, dim=0)
        past_observed_values = past_observed_values.to(self.device).repeat_interleave(self.num_samples, dim=0)
        mean = mean.to(self.device).repeat_interleave(self.num_samples, dim=0)
        future_target = torch.zeros_like(past_target[:, -self.prediction_length :])
        data = dict(
            past_target=past_target,
            past_observed_values=past_observed_values,
            mean=mean,
            future_target=future_target,
        )
        observation, x0, observation_mask, loc, scale, features = self._extract_features(data)
        x0 = x0 + self.sigmax * torch.randn_like(x0)
        pred = self.sample(
            x0.to(self.device),
            features=features,
            observation=observation,
            observation_mask=observation_mask,
            guidance_scale=self.guidance_scale,
        )
        if self.setting == Setting.UNIVARIATE:
            pred = rearrange(pred * scale + loc, "(b n) l 1 -> b n l", n=self.num_samples)
        else:
            pred = rearrange(pred * scale + loc, "(b n) l k -> b n l k", n=self.num_samples)
        return pred[:, :, observation.shape[1] - self.prediction_length :]

    @typechecked
    def get_predictor(self, input_transform: InstanceSplitter, batch_size: int = 40, device: str | torch.device = None):
        return PyTorchPredictor(
            prediction_length=self.prediction_length,
            input_names=PREDICTION_INPUT_NAMES,
            prediction_net=self,
            batch_size=batch_size,
            input_transform=input_transform,
            device=device,
        )
