"""Causal Sequence-to-MultiHorizon PyTorch LSTM Forecaster with Symmetric Tuning & Multi-Seed Audit.

Design properties:
1. Strict 10:00 AM dispatch causality:
   - Encoder reads ONLY the 168-hour sequence ending at `load_avail_idx` (07:00 local on D-1).
   - Historical weather in the encoder sequence is shifted by `era5_pub_lag_hours` (120h = 5 days)
     so zero short-lag ERA5 reanalysis leaks into the encoder!
   - Target-day covariates (calendar + optional dispatch-valid GFS weather) are fused per horizon
     step `h = 0..23` without any target-load leakage.
2. Recurrent seasonal-state readout: reads the LSTM hidden trajectory at the final step (`t_avail`),
   the latest causal same-hour step (`t_target - 24/48h`), and the 1-week same-hour step
   (`t_target - 168h`), fused with target-hour covariates via a 2-layer GELU MLP head.
3. Masked training loss excludes any missing raw ground-truth hours (`y_valid_mask == False`).
4. Symmetric `K = 12` hyperparameter budget + multi-seed (`[42, 102, 202]`) mean ± std evaluation.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import mae
from src.features.pipeline import (
    AuxWeatherMode,
    FoldFeaturePipeline,
    WeatherFeatureSpec,
    WeatherInfoMode,
    latest_causal_same_hour_indices,
)
from src.splits.rolling_origin import DayAheadDispatchSchedule

# Cap intra-op CPU threads for small mini-batch LSTM efficiency (avoids 20-thread sync overhead)
torch.set_num_threads(2)

LSTM_CANDIDATES_12: tuple[dict[str, Any], ...] = (
    {"hidden_size": 48, "num_layers": 1, "dropout": 0.0, "lr": 2.5e-3, "weight_decay": 1e-4, "loss": "l1", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 1, "dropout": 0.0, "lr": 2.0e-3, "weight_decay": 1e-4, "loss": "l1", "batch_size": 64},
    {"hidden_size": 96, "num_layers": 1, "dropout": 0.0, "lr": 1.5e-3, "weight_decay": 3e-4, "loss": "l1", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 2, "dropout": 0.15, "lr": 2.0e-3, "weight_decay": 1e-4, "loss": "l1", "batch_size": 64},
    {"hidden_size": 96, "num_layers": 2, "dropout": 0.20, "lr": 1.5e-3, "weight_decay": 3e-4, "loss": "l1", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 1, "dropout": 0.0, "lr": 3.0e-3, "weight_decay": 1e-3, "loss": "l1", "batch_size": 32},
    {"hidden_size": 48, "num_layers": 1, "dropout": 0.0, "lr": 2.5e-3, "weight_decay": 1e-4, "loss": "huber", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 1, "dropout": 0.0, "lr": 2.0e-3, "weight_decay": 1e-4, "loss": "huber", "batch_size": 64},
    {"hidden_size": 96, "num_layers": 1, "dropout": 0.0, "lr": 1.5e-3, "weight_decay": 3e-4, "loss": "huber", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 2, "dropout": 0.15, "lr": 2.0e-3, "weight_decay": 1e-4, "loss": "huber", "batch_size": 64},
    {"hidden_size": 96, "num_layers": 2, "dropout": 0.20, "lr": 1.5e-3, "weight_decay": 3e-4, "loss": "huber", "batch_size": 64},
    {"hidden_size": 64, "num_layers": 1, "dropout": 0.0, "lr": 3.0e-3, "weight_decay": 1e-3, "loss": "huber", "batch_size": 32},
)


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _Seq2MultiHorizonNet(nn.Module):
    """Recurrent encoder over 168h history + horizon-aligned recurrent & covariate fusion head."""

    def __init__(
        self,
        enc_dim: int,
        fut_dim: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        eff_drop = float(dropout) if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=enc_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=eff_drop,
            batch_first=True,
        )
        # Readout concatenates: h_last + h_same_hour_day + h_same_hour_week + fut_cov_h
        in_head = 3 * hidden_size + fut_dim
        self.head = nn.Sequential(
            nn.Linear(in_head, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_fut: torch.Tensor,
        pos_day: torch.Tensor,
        pos_week: torch.Tensor,
    ) -> torch.Tensor:
        out_seq, _ = self.lstm(x_seq)  # (B, L, D)
        B, H = pos_day.shape
        D = out_seq.shape[-1]

        h_last = out_seq[:, -1, :].unsqueeze(1).expand(B, H, D)
        batch_idx = torch.arange(B, device=x_seq.device).unsqueeze(1).expand(B, H)
        h_day = out_seq[batch_idx, pos_day, :]
        h_wk = out_seq[batch_idx, pos_week, :]

        if x_fut.shape[-1] > 0:
            fused = torch.cat([h_last, h_day, h_wk, x_fut], dim=-1)
        else:
            fused = torch.cat([h_last, h_day, h_wk], dim=-1)
        return self.head(fused).squeeze(-1)


@dataclass
class LSTMTuningResult:
    best_trial_idx: int
    best_params: dict[str, Any]
    val_mae_by_trial: dict[int, float]
    n_trials: int
    tuning_time_sec: float


@dataclass
class _PreparedLSTMTensors:
    x_seq: np.ndarray        # (N, 168, C_enc)
    x_fut: np.ndarray        # (N, 24, C_fut)
    pos_day: np.ndarray      # (N, 24) int positions inside [0, 167]
    pos_week: np.ndarray     # (N, 24) int positions inside [0, 167]
    y_raw: np.ndarray        # (N, 24) raw unimputed MW
    y_valid: np.ndarray      # (N, 24) bool mask


def _extract_lstm_raw_arrays(
    df: pd.DataFrame,
    schedule: DayAheadDispatchSchedule,
    base_pipe: FoldFeaturePipeline,
    seq_len: int = 168,
) -> _PreparedLSTMTensors:
    """Build strictly causal raw (unscaled) encoder sequences & target-day covariate tensors."""
    clean = base_pipe.impute_causal_inputs(df)
    load_clean = clean["load_mw"].to_numpy(dtype=float)

    hr_all = clean["local_hour"].to_numpy(dtype=float)
    dow_all = clean["local_dayofweek"].to_numpy(dtype=float)
    doy_all = clean["local_dayofyear"].to_numpy(dtype=float)
    wknd_all = clean["is_weekend"].to_numpy(dtype=float)
    hol_all = clean["is_holiday"].to_numpy(dtype=float)

    enc_channels = [
        load_clean,
        np.sin(2.0 * np.pi * hr_all / 24.0),
        np.cos(2.0 * np.pi * hr_all / 24.0),
        np.sin(2.0 * np.pi * dow_all / 7.0),
        np.cos(2.0 * np.pi * dow_all / 7.0),
        np.sin(2.0 * np.pi * doy_all / 365.25),
        np.cos(2.0 * np.pi * doy_all / 365.25),
        wknd_all,
        hol_all,
    ]
    if base_pipe.weather_info_mode != WeatherInfoMode.NONE:
        # Respect 120h (5-day) ERA5 release lag inside the historical encoder sequence!
        lag_5d = int(base_pipe.era5_pub_lag_hours)
        t_5d = pd.Series(clean["temperature_c"].to_numpy(dtype=float)).shift(lag_5d).fillna(base_pipe.train_medians_["temperature_c"]).to_numpy()
        enc_channels.append(t_5d)
        if base_pipe._resolve_aux_mode() != AuxWeatherMode.NONE:
            rh_5d = pd.Series(clean["relative_humidity_pct"].to_numpy(dtype=float)).shift(lag_5d).fillna(base_pipe.train_medians_.get("relative_humidity_pct", 50.0)).to_numpy()
            rad_5d = pd.Series(clean["radiation_total"].to_numpy(dtype=float)).shift(lag_5d).fillna(base_pipe.train_medians_.get("radiation_total", 0.0)).to_numpy()
            enc_channels.extend([rh_5d, rad_5d])

    enc_full = np.column_stack(enc_channels).astype(np.float32)  # (T_total, C_enc)

    avail = schedule.load_avail_indices
    if np.any(avail < seq_len - 1):
        raise ValueError(f"Insufficient history for seq_len={seq_len}.")

    offsets = np.arange(-(seq_len - 1), 1, dtype=int)[None, :]  # (-167..0)
    seq_indices = avail[:, None] + offsets  # (N, 168), max == avail!
    assert np.all(seq_indices[:, -1] == avail)
    x_seq = enc_full[seq_indices]  # (N, 168, C_enc)

    N, H = schedule.target_indices_2d.shape
    pos_day = np.empty((N, H), dtype=np.int64)
    pos_week = np.empty((N, H), dtype=np.int64)
    fut_list: list[np.ndarray] = []

    for h in range(H):
        t_h = schedule.target_indices_2d[:, h]
        same_d = latest_causal_same_hour_indices(t_h, avail, period=24)
        same_w = latest_causal_same_hour_indices(t_h, avail, period=168)
        # Convert global row index into local position in [0, seq_len - 1]
        p_d = (seq_len - 1) - (avail - same_d)
        p_w = (seq_len - 1) - (avail - same_w)
        assert np.all((p_d >= 0) & (p_d < seq_len))
        assert np.all((p_w >= 0) & (p_w < seq_len))
        pos_day[:, h] = p_d
        pos_week[:, h] = p_w

        # Build exogenous target-hour features (calendar + weather ONLY, drop all load_* cols)
        mat_h = base_pipe.build_dispatch_step_xy(
            df, avail, schedule.dispatch_indices, t_h, horizon_step=h + 1
        )
        exog_keep = [i for i, nm in enumerate(mat_h.feature_names) if not nm.startswith("load_")]
        fut_list.append(mat_h.X[:, exog_keep].astype(np.float32))

    x_fut = np.stack(fut_list, axis=1)  # (N, 24, C_fut)
    y_raw = df["load_mw"].to_numpy(dtype=np.float32)[schedule.target_indices_2d]
    y_valid = np.isfinite(y_raw)
    return _PreparedLSTMTensors(
        x_seq=x_seq, x_fut=x_fut, pos_day=pos_day, pos_week=pos_week, y_raw=y_raw, y_valid=y_valid
    )


class DayAheadLSTMForecaster:
    """Causal PyTorch Sequence-to-MultiHorizon LSTM forecaster."""

    def __init__(
        self,
        lstm_params: dict[str, Any] | None = None,
        include_calendar: bool = True,
        weather_info_mode: WeatherInfoMode | str = WeatherInfoMode.NONE,
        aux_weather_mode: AuxWeatherMode | str = AuxWeatherMode.AUTO,
        weather_feature_spec: WeatherFeatureSpec | str = WeatherFeatureSpec.NONE,
        hdd_base_temp_c: float = 18.0,
        cdd_base_temp_c: float = 22.0,
        nwp_delivery_lag_hours: int = 5,
        max_epochs: int = 45,
        patience: int = 8,
        refit_full_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.lstm_params = dict(lstm_params or LSTM_CANDIDATES_12[1])
        self.include_calendar = bool(include_calendar)
        self.weather_info_mode = WeatherInfoMode(weather_info_mode)
        self.aux_weather_mode = AuxWeatherMode(aux_weather_mode)
        self.weather_feature_spec = WeatherFeatureSpec(weather_feature_spec)
        self.hdd_base_temp_c = float(hdd_base_temp_c)
        self.cdd_base_temp_c = float(cdd_base_temp_c)
        self.nwp_delivery_lag_hours = int(nwp_delivery_lag_hours)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.refit_full_train = bool(refit_full_train)
        self.seed = int(seed)

        self.base_pipe_: FoldFeaturePipeline | None = None
        self.enc_scaler_: StandardScaler = StandardScaler()
        self.fut_scaler_: StandardScaler = StandardScaler()
        self.net_: _Seq2MultiHorizonNet | None = None
        self.fit_time_sec_: float = 0.0
        self.best_epoch_: int = 0
        self.n_param_train_days_: int = 0

    def _make_base_pipeline(self) -> FoldFeaturePipeline:
        return FoldFeaturePipeline(
            freq="h",
            include_calendar=self.include_calendar,
            weather_info_mode=self.weather_info_mode,
            aux_weather_mode=self.aux_weather_mode,
            weather_feature_spec=self.weather_feature_spec,
            hdd_base_temp_c=self.hdd_base_temp_c,
            cdd_base_temp_c=self.cdd_base_temp_c,
            nwp_delivery_lag_hours=self.nwp_delivery_lag_hours,
            seed=self.seed,
        )

    def fit(
        self,
        df: pd.DataFrame,
        train_schedule: DayAheadDispatchSchedule,
        _precomputed_pipe: FoldFeaturePipeline | None = None,
        _precomputed_train: _PreparedLSTMTensors | None = None,
    ) -> "DayAheadLSTMForecaster":
        t0 = time.perf_counter()
        _set_deterministic_seed(self.seed)

        if _precomputed_pipe is not None and _precomputed_train is not None:
            self.base_pipe_ = _precomputed_pipe
            prep = _precomputed_train
        else:
            max_train_row = int(train_schedule.target_indices_2d.max()) + 1
            self.base_pipe_ = self._make_base_pipeline().fit(df.iloc[:max_train_row])
            prep = _extract_lstm_raw_arrays(df, train_schedule, self.base_pipe_)

        N = len(train_schedule)
        # Chronological internal 85/15 split with 1-day seam gap for early stopping
        n_es_val = max(20, int(round(0.15 * N)))
        n_es_tr = N - n_es_val - 1
        if n_es_tr < 30:
            n_es_tr = N
            n_es_val = 0

        # Fit scalers STRICTLY on internal training portion
        C_enc = prep.x_seq.shape[-1]
        C_fut = prep.x_fut.shape[-1]
        self.enc_scaler_.fit(prep.x_seq[:n_es_tr].reshape(-1, C_enc))
        x_seq_sc = self.enc_scaler_.transform(prep.x_seq.reshape(-1, C_enc)).reshape(prep.x_seq.shape).astype(np.float32)

        if C_fut > 0:
            self.fut_scaler_.fit(prep.x_fut[:n_es_tr].reshape(-1, C_fut))
            x_fut_sc = self.fut_scaler_.transform(prep.x_fut.reshape(-1, C_fut)).reshape(prep.x_fut.shape).astype(np.float32)
        else:
            x_fut_sc = prep.x_fut

        # Scale valid targets using base_pipe_.target_scaler_
        y_sc = np.zeros_like(prep.y_raw, dtype=np.float32)
        y_sc[prep.y_valid] = self.base_pipe_.scale_target(prep.y_raw[prep.y_valid]).astype(np.float32)

        p = self.lstm_params
        net = _Seq2MultiHorizonNet(
            enc_dim=C_enc,
            fut_dim=C_fut,
            hidden_size=int(p["hidden_size"]),
            num_layers=int(p["num_layers"]),
            dropout=float(p["dropout"]),
        )
        opt = torch.optim.AdamW(
            net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"])
        )
        sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs, eta_min=1e-4)
        use_huber = str(p.get("loss", "l1")) == "huber"
        bs = int(p.get("batch_size", 64))

        tr_x_seq = torch.from_numpy(x_seq_sc[:n_es_tr])
        tr_x_fut = torch.from_numpy(x_fut_sc[:n_es_tr])
        tr_p_day = torch.from_numpy(prep.pos_day[:n_es_tr])
        tr_p_wk = torch.from_numpy(prep.pos_week[:n_es_tr])
        tr_y = torch.from_numpy(y_sc[:n_es_tr])
        tr_mask = torch.from_numpy(prep.y_valid[:n_es_tr])

        if n_es_val > 0:
            va_start = n_es_tr + 1
            va_x_seq = torch.from_numpy(x_seq_sc[va_start:])
            va_x_fut = torch.from_numpy(x_fut_sc[va_start:])
            va_p_day = torch.from_numpy(prep.pos_day[va_start:])
            va_p_wk = torch.from_numpy(prep.pos_week[va_start:])
            va_y_raw = prep.y_raw[va_start:]
            va_mask_np = prep.y_valid[va_start:]

        best_val = float("inf")
        best_state = copy.deepcopy(net.state_dict())
        wait = 0
        gen = torch.Generator().manual_seed(self.seed)

        for ep in range(1, self.max_epochs + 1):
            net.train()
            perm = torch.randperm(n_es_tr, generator=gen)
            for i in range(0, n_es_tr, bs):
                idx = perm[i : i + bs]
                pred = net(tr_x_seq[idx], tr_x_fut[idx], tr_p_day[idx], tr_p_wk[idx])
                m_b = tr_mask[idx]
                if not torch.any(m_b):
                    continue
                if use_huber:
                    loss = nn.functional.smooth_l1_loss(pred[m_b], tr_y[idx][m_b], beta=0.5)
                else:
                    loss = nn.functional.l1_loss(pred[m_b], tr_y[idx][m_b])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched_lr.step()

            if n_es_val > 0:
                net.eval()
                with torch.no_grad():
                    va_pred_sc = net(va_x_seq, va_x_fut, va_p_day, va_p_wk).numpy()
                va_pred_mw = self.base_pipe_.inverse_scale_target(va_pred_sc)
                cur_mae = mae(va_y_raw[va_mask_np], va_pred_mw[va_mask_np])
                if cur_mae < best_val - 1e-4:
                    best_val = cur_mae
                    best_state = copy.deepcopy(net.state_dict())
                    self.best_epoch_ = ep
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(net.state_dict())
                self.best_epoch_ = ep

        net.load_state_dict(best_state)
        self.n_param_train_days_ = int(n_es_tr)

        if self.refit_full_train and n_es_val > 0:
            # Phase 2: Refit scalers & weights from scratch on 100% of train_schedule for `best_epoch_` epochs
            n_refit_epochs = max(5, int(self.best_epoch_))
            _set_deterministic_seed(self.seed)
            self.enc_scaler_ = StandardScaler().fit(prep.x_seq.reshape(-1, C_enc))
            x_seq_full = self.enc_scaler_.transform(prep.x_seq.reshape(-1, C_enc)).reshape(prep.x_seq.shape).astype(np.float32)
            if C_fut > 0:
                self.fut_scaler_ = StandardScaler().fit(prep.x_fut.reshape(-1, C_fut))
                x_fut_full = self.fut_scaler_.transform(prep.x_fut.reshape(-1, C_fut)).reshape(prep.x_fut.shape).astype(np.float32)
            else:
                x_fut_full = prep.x_fut

            net_full = _Seq2MultiHorizonNet(
                enc_dim=C_enc,
                fut_dim=C_fut,
                hidden_size=int(p["hidden_size"]),
                num_layers=int(p["num_layers"]),
                dropout=float(p["dropout"]),
            )
            opt_full = torch.optim.AdamW(
                net_full.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"])
            )
            sched_full = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_full, T_max=max(self.max_epochs, n_refit_epochs), eta_min=1e-4
            )
            full_x_seq = torch.from_numpy(x_seq_full)
            full_x_fut = torch.from_numpy(x_fut_full)
            full_p_day = torch.from_numpy(prep.pos_day)
            full_p_wk = torch.from_numpy(prep.pos_week)
            full_y = torch.from_numpy(y_sc)
            full_mask = torch.from_numpy(prep.y_valid)
            gen_full = torch.Generator().manual_seed(self.seed)

            net_full.train()
            for _ in range(n_refit_epochs):
                perm = torch.randperm(N, generator=gen_full)
                for i in range(0, N, bs):
                    idx = perm[i : i + bs]
                    pred = net_full(full_x_seq[idx], full_x_fut[idx], full_p_day[idx], full_p_wk[idx])
                    m_b = full_mask[idx]
                    if not torch.any(m_b):
                        continue
                    if use_huber:
                        loss = nn.functional.smooth_l1_loss(pred[m_b], full_y[idx][m_b], beta=0.5)
                    else:
                        loss = nn.functional.l1_loss(pred[m_b], full_y[idx][m_b])
                    opt_full.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net_full.parameters(), 1.0)
                    opt_full.step()
                sched_full.step()

            net = net_full
            self.n_param_train_days_ = int(N)

        net.eval()
        self.net_ = net
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_schedule(
        self,
        df: pd.DataFrame,
        schedule: DayAheadDispatchSchedule,
        _precomputed_eval: _PreparedLSTMTensors | None = None,
    ) -> tuple[np.ndarray, float]:
        if self.net_ is None or self.base_pipe_ is None:
            raise RuntimeError("LSTM forecaster must be fitted before predict_schedule.")
        t0 = time.perf_counter()
        prep = _precomputed_eval or _extract_lstm_raw_arrays(df, schedule, self.base_pipe_)

        C_enc = prep.x_seq.shape[-1]
        C_fut = prep.x_fut.shape[-1]
        x_seq_sc = self.enc_scaler_.transform(prep.x_seq.reshape(-1, C_enc)).reshape(prep.x_seq.shape).astype(np.float32)
        if C_fut > 0:
            x_fut_sc = self.fut_scaler_.transform(prep.x_fut.reshape(-1, C_fut)).reshape(prep.x_fut.shape).astype(np.float32)
        else:
            x_fut_sc = prep.x_fut

        self.net_.eval()
        with torch.no_grad():
            pred_sc = self.net_(
                torch.from_numpy(x_seq_sc),
                torch.from_numpy(x_fut_sc),
                torch.from_numpy(prep.pos_day),
                torch.from_numpy(prep.pos_week),
            ).numpy()

        preds_mw = self.base_pipe_.inverse_scale_target(pred_sc).astype(float)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds_mw, elapsed_ms / max(len(schedule), 1)


def _eval_lstm_candidate(
    t_idx: int,
    params: dict[str, Any],
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    shared_pipe: FoldFeaturePipeline,
    shared_tr: _PreparedLSTMTensors,
    shared_va: _PreparedLSTMTensors,
    y_va_raw: np.ndarray,
    valid_va: np.ndarray,
    seed: int,
    model_kwargs: dict[str, Any],
) -> tuple[int, float, float]:
    torch.set_num_threads(2)
    t_start = time.perf_counter()
    mod = DayAheadLSTMForecaster(lstm_params=params, seed=seed, **model_kwargs).fit(
        df, train_schedule, _precomputed_pipe=shared_pipe, _precomputed_train=shared_tr
    )
    preds_va, _ = mod.predict_schedule(df, tune_schedule, _precomputed_eval=shared_va)
    score = round(mae(y_va_raw[valid_va], preds_va[valid_va]), 4)
    return t_idx, score, time.perf_counter() - t_start


def tune_lstm_forecaster(
    df: pd.DataFrame,
    train_schedule: DayAheadDispatchSchedule,
    tune_schedule: DayAheadDispatchSchedule,
    n_trials: int = 12,
    seed: int = 42,
    n_jobs: int = 4,
    **model_kwargs: Any,
) -> LSTMTuningResult:
    """Symmetrically evaluate `n_trials` LSTM configurations on `train_schedule -> tune_schedule`."""
    t_prep = time.perf_counter()
    candidates = LSTM_CANDIDATES_12[:n_trials]
    y_va_raw = df["load_mw"].to_numpy(dtype=float)[tune_schedule.target_indices_2d]
    valid_va = np.isfinite(y_va_raw)

    max_train_row = int(train_schedule.target_indices_2d.max()) + 1
    proto = DayAheadLSTMForecaster(seed=seed, **model_kwargs)
    shared_pipe = proto._make_base_pipeline().fit(df.iloc[:max_train_row])
    shared_tr = _extract_lstm_raw_arrays(df, train_schedule, shared_pipe)
    shared_va = _extract_lstm_raw_arrays(df, tune_schedule, shared_pipe)
    prep_sec = time.perf_counter() - t_prep

    results = Parallel(n_jobs=n_jobs)(
        delayed(_eval_lstm_candidate)(
            t_idx, params, df, train_schedule, tune_schedule,
            shared_pipe, shared_tr, shared_va, y_va_raw, valid_va, seed, model_kwargs
        )
        for t_idx, params in enumerate(candidates)
    )
    val_mae_by_trial = {t_idx: sc for t_idx, sc, _ in results}
    total_cpu_sec = prep_sec + sum(dt for _, _, dt in results)

    best_idx = min(val_mae_by_trial, key=val_mae_by_trial.get)
    return LSTMTuningResult(
        best_trial_idx=int(best_idx),
        best_params=dict(candidates[best_idx]),
        val_mae_by_trial=val_mae_by_trial,
        n_trials=len(candidates),
        tuning_time_sec=total_cpu_sec,
    )
