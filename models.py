# RA-TabPFN retrieval-augmented regressor and neural baselines (MLP, 1D-CNN, Transformer).
from __future__ import annotations

import copy
from functools import lru_cache
from itertools import product
import math
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

TAU_CYCLES = 100.0
ALPHA_WEIGHT = 0.8
ENSEMBLE_SEEDS = (45, 46, 47, 48, 49)
VALIDATION_SEEDS = (42, 43)
LR_GRID = (3e-4, 1e-3, 3e-3)
WD_GRID = (0.0, 1e-4)
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 10
MIN_FINAL_EPOCHS = 5

YJ_OVERFLOW_MSG = "Input X contains infinity or a value too large for dtype('float64')."

MODEL_CONFIGS = {
    "MLP": {
        "input_dim": 151,
        "hidden_dims": [256, 128, 64],
        "dropout": [0.3, 0.3 * 0.67],
    },
    "CNN": {
        "input_dim": 151,
        "channels": [32, 64, 128],
        "kernel_sizes": [3, 5, 7],
        "pool_size": 2,
        "fc_dim": 64,
        "dropout": 0.3,
    },
    "Transformer": {
        "input_dim": 151,
        "d_model": 256,
        "nhead": 8,
        "num_layers": 4,
        "dim_feedforward": 512,
        "max_len": 200,
        "fc_dim": 128,
        "dropout": 0.3,
    },
}


def charging_capacity_features(x_raw: np.ndarray) -> np.ndarray:
    """Summarize 140-node charging capacity profile into 30 band and CC-fraction features."""
    q = np.asarray(x_raw, dtype=np.float64)[:, :140]
    cc_bands = q[:, :40].reshape(len(q), 8, 5).mean(axis=2)
    cv_edges = (40, 48, 58, 70, 85, 102, 120, 140)
    cv_bands = [q[:, a:b].mean(axis=1) for a, b in zip(cv_edges[:-1], cv_edges[1:])]
    bands = np.column_stack([cc_bands, *cv_bands])
    f_cc = q[:, 39] / np.maximum(q[:, 139], 1e-7)
    p = np.column_stack([bands, np.diff(bands, axis=1), f_cc])
    if p.shape != (len(q), 30) or not np.isfinite(p).all():
        raise ValueError("Invalid 30-feature charging capacity representation")
    return p


def retrieve_reference_states(
    p_ref: np.ndarray,
    cycles_ref: np.ndarray,
    cells_ref: np.ndarray,
    rul_ref: np.ndarray,
    p_query: np.ndarray,
    cycles_query: np.ndarray,
    cells_query: np.ndarray | None = None,
    tau: float = TAU_CYCLES,
    alpha: float = ALPHA_WEIGHT,
) -> np.ndarray:
    """Retrieve one degradation-aligned pre-knee reference state per training cell."""
    cells_ref_s = np.asarray(cells_ref, dtype=str)
    rul_ref_f = np.asarray(rul_ref, dtype=np.float64)
    cycles_ref_i = np.asarray(cycles_ref, dtype=np.int64)
    cycles_q_i = np.asarray(cycles_query, dtype=np.int64)

    sorted_ref_cells = sorted(set(cells_ref_s.tolist()))
    if cells_query is not None:
        overlap = set(sorted_ref_cells).intersection(set(np.asarray(cells_query, dtype=str).tolist()))
        if overlap:
            raise PermissionError(f"Evaluation cells overlap reference pool: {sorted(overlap)}")

    rows_per_cell = [np.flatnonzero((cells_ref_s == cid) & (rul_ref_f > 0.0)) for cid in sorted_ref_cells]
    if any(len(idx) == 0 for idx in rows_per_cell):
        raise ValueError("Reference cell lacks pre-knee observations")

    pre_pool_idx = np.concatenate(rows_per_cell)
    p_mean = p_ref[pre_pool_idx].mean(axis=0)
    p_scale = p_ref[pre_pool_idx].std(axis=0)
    p_scale[p_scale < 1e-12] = 1.0

    state_ref = (p_ref - p_mean) / p_scale
    state_q = (p_query - p_mean) / p_scale

    selected = np.empty((len(cycles_q_i), len(sorted_ref_cells)), dtype=np.int64)
    for j, idx in enumerate(rows_per_cell):
        dc = np.abs(cycles_ref_i[idx] - cycles_q_i[:, None])
        if alpha == 0.0:
            selected[:, j] = idx[dc.argmin(axis=1)]
        else:
            delta = state_ref[idx] - state_q[:, None]
            dist = dc / float(tau) + float(alpha) * np.sqrt(np.mean(delta ** 2, axis=2))
            selected[:, j] = idx[dist.argmin(axis=1)]
    return selected


def sample_random_reference_states(
    cells_ref: np.ndarray,
    rul_ref: np.ndarray,
    query_rows: np.ndarray,
    fold_offset: int = 99,
) -> np.ndarray:
    """Sample one random pre-knee state per reference cell per query."""
    cells_ref_s = np.asarray(cells_ref, dtype=str)
    rul_ref_f = np.asarray(rul_ref, dtype=np.float64)
    sorted_ref_cells = sorted(set(cells_ref_s.tolist()))
    candidates = [np.flatnonzero((cells_ref_s == cid) & (rul_ref_f > 0.0)) for cid in sorted_ref_cells]

    selected = np.empty((len(query_rows), len(sorted_ref_cells)), dtype=np.int64)
    for i, q_row in enumerate(query_rows):
        rng = np.random.default_rng(1701 + int(fold_offset) * 100000 + int(q_row))
        selected[i] = [int(rng.choice(c)) for c in candidates]
    return selected


def resolve_tabpfn_checkpoint(ckpt_dir: Path | None = None) -> Path:
    if ckpt_dir is not None and (ckpt_dir / "tabpfn-v2-regressor.ckpt").is_file():
        return ckpt_dir / "tabpfn-v2-regressor.ckpt"
    if os.getenv("TABPFN_MODEL_PATH"):
        return Path(os.environ["TABPFN_MODEL_PATH"])
    if os.getenv("APPDATA"):
        candidate = Path(os.environ["APPDATA"]) / "tabpfn" / "tabpfn-v2-regressor.ckpt"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Missing tabpfn-v2-regressor.ckpt; place it under checkpoints/ or set TABPFN_MODEL_PATH.")


_ORIG_TABPFN_INIT = None


@lru_cache(maxsize=2)
def _setup_tabpfn(model_path_str: str, device_str: str):
    global _ORIG_TABPFN_INIT
    import tabpfn.regressor as regressor

    torch.set_num_threads(1)
    if _ORIG_TABPFN_INIT is None:
        _ORIG_TABPFN_INIT = regressor.initialize_tabpfn_model
    init_fn = _ORIG_TABPFN_INIT
    cache = {}

    def resident_model(*args, **kwargs):
        key = (device_str, repr((args, kwargs)))
        if key not in cache:
            model, config, dist = init_fn(*args, **kwargs)
            model.eval().to(device_str)
            if device_str == "cuda":
                model.cpu = lambda: model
            cache[key] = (model, config, dist)
        model, config, dist = cache[key]
        return model, copy.deepcopy(config), copy.deepcopy(dist)

    regressor.initialize_tabpfn_model = resident_model
    regressor.determine_precision = lambda precision, device: (False, torch.float32, 4)
    return regressor.TabPFNRegressor


def _build_tabpfn_estimator(ckpt_path: Path, device_str: str):
    cls = _setup_tabpfn(str(ckpt_path.resolve()), device_str)
    return cls(
        model_path=ckpt_path,
        device=device_str,
        inference_precision=torch.float32,
        n_estimators=1,
        random_state=0,
        n_jobs=1,
        ignore_pretraining_limits=True,
        memory_saving_mode=False,
        inference_config={"FINGERPRINT_FEATURE": False},
    )


def predict_ra_tabpfn_single(
    p_ref: np.ndarray,
    cddiff_ref: np.ndarray,
    cycles_ref: np.ndarray,
    rul_ref: np.ndarray,
    support_idx: np.ndarray,
    p_q: np.ndarray,
    cddiff_q: np.ndarray,
    cycle_q: int,
    ckpt_path: Path,
    device_str: str = "cuda",
    use_cddiff: bool = True,
) -> float:
    """Predict single-query RUL-K2O via TabPFN quantile-rank interpolation."""
    from tabpfn.model.preprocessing import SafePowerTransformer

    sup = np.asarray(support_idx, dtype=np.int64)
    labels = np.asarray(rul_ref[sup], dtype=np.float64)
    if np.any(labels <= 0.0) or len(np.unique(sup)) != len(sup):
        raise ValueError("Invalid non-positive or duplicate reference states")

    sup_cycles = cycles_ref[sup].astype(np.float64)
    sup_offset = sup_cycles - float(cycle_q)
    if use_cddiff:
        sup_x = np.column_stack([p_ref[sup], cddiff_ref[sup], sup_cycles / 1000.0, sup_offset / 1000.0])
        q_x = np.r_[p_q, cddiff_q, float(cycle_q) / 1000.0, 0.0].reshape(1, -1)
    else:
        sup_x = np.column_stack([p_ref[sup], sup_cycles / 1000.0, sup_offset / 1000.0])
        q_x = np.r_[p_q, float(cycle_q) / 1000.0, 0.0].reshape(1, -1)

    order = np.argsort(labels, kind="stable")
    grid = np.linspace(0.0, 1.0, len(labels))
    ranks = np.empty_like(grid)
    ranks[order] = grid

    orig_pt = SafePowerTransformer.transform

    def guarded_pt(power, x_pt):
        if x_pt.shape[0] != 1:
            return orig_pt(power, x_pt)
        scaler = power._scaler
        native_scale = scaler.transform

        def safe_scale(vals):
            try:
                return native_scale(vals)
            except ValueError as exc:
                if str(exc) != YJ_OVERFLOW_MSG or not np.isinf(vals).any():
                    raise
                clean = vals.copy()
                clean[np.isinf(clean)] = np.nan
                return native_scale(clean)

        with patch.object(scaler, "transform", safe_scale):
            return orig_pt(power, x_pt)

    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        if prev_det and device_str == "cuda":
            # TabPFN 1D CUDA cumsum lacks a deterministic kernel
            torch.use_deterministic_algorithms(False)
        with patch.object(SafePowerTransformer, "transform", guarded_pt):
            reg = _build_tabpfn_estimator(ckpt_path, device_str).fit(sup_x, ranks)
            med = float(np.asarray(reg.predict(q_x, output_type="median")).reshape(-1)[0])
    finally:
        if prev_det:
            torch.use_deterministic_algorithms(True)

    return float(np.interp(np.clip(med, 0.0, 1.0), grid, labels[order]))


def predict_ra_tabpfn(
    x_ref: np.ndarray,
    cells_ref: np.ndarray,
    cycles_ref: np.ndarray,
    rul_ref: np.ndarray,
    x_query: np.ndarray,
    cells_query: np.ndarray,
    cycles_query: np.ndarray,
    ckpt_path: Path,
    device: torch.device,
    use_cddiff: bool = True,
    random_retrieval: bool = False,
    query_rows: np.ndarray | None = None,
    fold_offset: int = 99,
    tau: float = TAU_CYCLES,
    alpha: float = ALPHA_WEIGHT,
) -> np.ndarray:
    p_ref = charging_capacity_features(x_ref)
    p_q = charging_capacity_features(x_query)
    fp_ref = x_ref[:, 140:150].astype(np.float64)
    fp_q = x_query[:, 140:150].astype(np.float64)

    if random_retrieval:
        if query_rows is None:
            raise ValueError("query_rows required for deterministic random retrieval")
        support_mat = sample_random_reference_states(cells_ref, rul_ref, query_rows, fold_offset=fold_offset)
    else:
        support_mat = retrieve_reference_states(
            p_ref, cycles_ref, cells_ref, rul_ref, p_q, cycles_query, cells_query=cells_query, tau=tau, alpha=alpha
        )

    dev_str = "cuda" if device.type == "cuda" else "cpu"
    preds = np.empty(len(x_query), dtype=np.float64)
    for i in range(len(x_query)):
        preds[i] = predict_ra_tabpfn_single(
            p_ref,
            fp_ref,
            cycles_ref,
            rul_ref,
            support_mat[i],
            p_q[i],
            fp_q[i],
            int(cycles_query[i]),
            ckpt_path=ckpt_path,
            device_str=dev_str,
            use_cddiff=use_cddiff,
        )
    return preds


def predict_online_from_reference_bank(
    dataset: str,
    x_query_151d: np.ndarray,
    ckpt_dir: Path,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict online RUL-K2O against the frozen pre-knee reference bank."""
    pref = dataset.lower()
    if pref not in ("lfp", "ncm"):
        raise ValueError(f"Expected dataset 'lfp' or 'ncm', got {dataset!r}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_q = np.atleast_2d(np.asarray(x_query_151d, dtype=np.float64))
    cycles_q = x_q[:, 150].astype(np.int64)
    p_q = charging_capacity_features(x_q)
    fp_q = x_q[:, 140:150]

    with np.load(ckpt_dir / "ra_tabpfn_reference.npz", allow_pickle=False) as bank:
        cells_ref = bank[f"{pref}_cells"].astype(str)
        sorted_cells = bank[f"{pref}_sorted_cells"].astype(str)
        cycles_ref = bank[f"{pref}_cycles"].astype(np.int64)
        rul_ref = bank[f"{pref}_rul_k2o"].astype(np.float64)
        p_ref = bank[f"{pref}_P"].astype(np.float64)
        p_mean = bank[f"{pref}_p_mean"].astype(np.float64)
        p_scale = bank[f"{pref}_p_scale"].astype(np.float64)
        state_ref = bank[f"{pref}_state"].astype(np.float64)
        fp_ref = bank[f"{pref}_cddiff"].astype(np.float64)

    state_q = (p_q - p_mean) / p_scale
    rows_per_cell = [np.flatnonzero(cells_ref == cid) for cid in sorted_cells]
    support_mat = np.empty((len(x_q), len(sorted_cells)), dtype=np.int64)
    for j, idx in enumerate(rows_per_cell):
        dc = np.abs(cycles_ref[idx] - cycles_q[:, None])
        delta = state_ref[idx] - state_q[:, None]
        dist = dc / TAU_CYCLES + ALPHA_WEIGHT * np.sqrt(np.mean(delta ** 2, axis=2))
        support_mat[:, j] = idx[dist.argmin(axis=1)]

    tabpfn_ckpt = resolve_tabpfn_checkpoint(ckpt_dir)
    dev_str = "cuda" if device.type == "cuda" else "cpu"
    preds = np.empty(len(x_q), dtype=np.float64)
    for i in range(len(x_q)):
        preds[i] = predict_ra_tabpfn_single(
            p_ref, fp_ref, cycles_ref, rul_ref, support_mat[i], p_q[i], fp_q[i], int(cycles_q[i]), tabpfn_ckpt, dev_str
        )
    return preds


class MLP(nn.Module):
    """3-layer batch-normalized multilayer perceptron."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: list[float], output_dim: int = 1):
        super().__init__()
        d1, d2, d3 = hidden_dims
        self.network = nn.Sequential(
            nn.Linear(input_dim, d1),
            nn.BatchNorm1d(d1),
            nn.ReLU(),
            nn.Dropout(dropout[0]),
            nn.Linear(d1, d2),
            nn.BatchNorm1d(d2),
            nn.ReLU(),
            nn.Dropout(dropout[1]),
            nn.Linear(d2, d3),
            nn.ReLU(),
            nn.Linear(d3, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class Conv1DCNN(nn.Module):
    """3-block 1D convolutional neural network."""

    def __init__(
        self,
        input_dim: int,
        channels: list[int],
        kernel_sizes: list[int],
        pool_size: int,
        fc_dim: int,
        dropout: float,
        output_dim: int = 1,
    ):
        super().__init__()
        self.input_dim = input_dim
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch, k in zip(channels, kernel_sizes):
            layers.extend([
                nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(pool_size, stride=pool_size),
            ])
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool1d(1))
        self.conv_network = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1], fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv_network(x.unsqueeze(1)))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class Transformer(nn.Module):
    """4-layer Transformer encoder."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        max_len: int,
        fc_dim: int,
        dropout: float,
        output_dim: int = 1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_encoder(self.input_embedding(x).unsqueeze(1))
        return self.fc(self.transformer_encoder(h).mean(dim=1))


ARCH_CLASSES = {
    "MLP": MLP,
    "CNN": Conv1DCNN,
    "Transformer": Transformer,
}


@torch.no_grad()
def predict_neural_ensemble(
    x_query: np.ndarray,
    seed_ckpts: dict[int, dict],
    device: torch.device,
) -> np.ndarray:
    x_q = np.asarray(x_query, dtype=np.float64)
    seed_preds = []
    for seed in ENSEMBLE_SEEDS:
        ck = seed_ckpts[int(seed)]
        cls = ARCH_CLASSES[str(ck["model"])]
        net = cls(output_dim=1, **ck["architecture"]).to(device).eval()
        net.load_state_dict(ck["state_dict"])

        x_mean = np.asarray(ck["x_mean"], dtype=np.float64)
        x_scale = np.asarray(ck["x_scale"], dtype=np.float64)
        z = ((x_q - x_mean) / x_scale).astype(np.float32)
        raw = net(torch.as_tensor(z, dtype=torch.float32, device=device))[:, 0].double().cpu().numpy()
        pred = (raw * float(ck["y_scale"]) + float(ck["y_mean"])).clip(min=0.0)
        seed_preds.append(pred)
    return np.mean(seed_preds, axis=0)


def _seed_torch(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return torch.Generator().manual_seed(seed)


def _prepare_scaled_tensors(
    x_raw: np.ndarray, rul_raw: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, StandardScaler, float, float]:
    x_scaler = StandardScaler().fit(x_raw)
    keep = rul_raw >= 0.0
    y_scaler = StandardScaler().fit(rul_raw[keep, None])
    y_mean, y_scale = float(y_scaler.mean_[0]), float(y_scaler.scale_[0])

    x_tr = torch.as_tensor(x_scaler.transform(x_raw[keep]).astype(np.float32), device=device)
    y_tr = torch.as_tensor(((rul_raw[keep] - y_mean) / y_scale).reshape(-1, 1).astype(np.float32), device=device)
    return x_tr, y_tr, x_scaler, y_mean, y_scale


def _train_epoch(
    net: nn.Module,
    opt: torch.optim.Optimizer,
    criterion: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    gen: torch.Generator,
) -> float:
    order = torch.randperm(len(x_tr), generator=gen).to(x_tr.device)
    batches = list(order.split(BATCH_SIZE))
    if len(batches[-1]) == 1:
        batches[-2:] = [batches[-2][:-1], order[-2:]]

    net.train()
    total = torch.zeros((), device=x_tr.device)
    for idx in batches:
        opt.zero_grad(set_to_none=True)
        loss = criterion(net(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()
        total += loss.detach() * len(idx)
    return float(total.item() / len(x_tr))


def evaluate_inner_validation_grid(
    model_key: str,
    x_sub: np.ndarray,
    rul_sub: np.ndarray,
    x_val: np.ndarray,
    cells_val: np.ndarray,
    rul_val: np.ndarray,
    device: torch.device,
) -> list[dict]:
    """Evaluate (LR, weight decay) grid across validation seeds on held-out cells."""
    arch = dict(MODEL_CONFIGS[model_key])
    cls = ARCH_CLASSES[model_key]
    x_tr, y_tr, x_scaler, y_mean, y_scale = _prepare_scaled_tensors(x_sub, rul_sub, device)

    keep_v = rul_val >= 0.0
    xv_t = torch.as_tensor(x_scaler.transform(x_val[keep_v]).astype(np.float32), device=device)
    yv_t = torch.as_tensor(((rul_val[keep_v] - y_mean) / y_scale).reshape(-1, 1).astype(np.float32), device=device)
    cells_v = np.asarray(cells_val[keep_v], dtype=str)
    rul_v = np.asarray(rul_val[keep_v], dtype=np.float64)
    pos_v = rul_v > 0.0
    criterion = nn.MSELoss()

    trials: list[dict] = []
    for grid_idx, (lr, wd) in enumerate(product(LR_GRID, WD_GRID)):
        for v_seed in VALIDATION_SEEDS:
            gen = _seed_torch(v_seed)
            net = cls(output_dim=1, **arch).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
            best_vloss = float("inf")
            best_ep = 1
            best_mae = float("inf")
            for ep in range(1, MAX_EPOCHS + 1):
                _train_epoch(net, opt, criterion, x_tr, y_tr, gen)
                net.eval()
                with torch.no_grad():
                    out = torch.cat([net(b) for b in xv_t.split(BATCH_SIZE)])
                    vloss = float(criterion(out, yv_t).item())
                if vloss < best_vloss:
                    best_vloss = vloss
                    best_ep = ep
                    pred = (out[:, 0].double().cpu().numpy() * y_scale + y_mean).clip(min=0.0)
                    err = np.abs(pred[pos_v] - rul_v[pos_v])
                    best_mae = float(pd.Series(err).groupby(cells_v[pos_v]).mean().mean())
                elif ep - best_ep >= PATIENCE:
                    break
            trials.append({
                "grid_index": grid_idx,
                "lr": float(lr),
                "weight_decay": float(wd),
                "seed": int(v_seed),
                "cell_mae": best_mae,
                "epoch": int(best_ep),
            })
    return trials


def aggregate_grid_trials(trials: list[dict]) -> tuple[float, float, int]:
    df = pd.DataFrame(trials)
    agg = (
        df.groupby(["grid_index", "lr", "weight_decay"], as_index=False)
        .agg(cell_mae=("cell_mae", "mean"), median_epoch=("epoch", "median"))
        .sort_values(["cell_mae", "grid_index"])
        .reset_index(drop=True)
    )
    best = agg.iloc[0]
    epochs = max(MIN_FINAL_EPOCHS, int(round(float(best["median_epoch"]))))
    return float(best["lr"]), float(best["weight_decay"]), epochs


def select_inner_hyperparameters(
    model_key: str,
    x_sub: np.ndarray,
    rul_sub: np.ndarray,
    x_val: np.ndarray,
    cells_val: np.ndarray,
    rul_val: np.ndarray,
    device: torch.device,
) -> tuple[float, float, int]:
    trials = evaluate_inner_validation_grid(model_key, x_sub, rul_sub, x_val, cells_val, rul_val, device)
    return aggregate_grid_trials(trials)


def fit_five_seed_ensemble(
    model_key: str,
    x_train: np.ndarray,
    rul_train: np.ndarray,
    lr: float,
    weight_decay: float,
    epochs: int,
    device: torch.device,
) -> dict[int, dict]:
    """Train a five-seed neural ensemble on the training cell pool."""
    arch = dict(MODEL_CONFIGS[model_key])
    cls = ARCH_CLASSES[model_key]
    x_tr, y_tr, x_scaler, y_mean, y_scale = _prepare_scaled_tensors(x_train, rul_train, device)
    criterion = nn.MSELoss()

    ckpts: dict[int, dict] = {}
    for seed in ENSEMBLE_SEEDS:
        gen = _seed_torch(seed)
        net = cls(output_dim=1, **arch).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            _train_epoch(net, opt, criterion, x_tr, y_tr, gen)
        ckpts[seed] = {
            "model": model_key,
            "architecture": arch,
            "seed": int(seed),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "epochs": int(epochs),
            "x_mean": x_scaler.mean_.astype(np.float64),
            "x_scale": x_scaler.scale_.astype(np.float64),
            "y_mean": y_mean,
            "y_scale": y_scale,
            "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        }
    return ckpts
