# Cross-validation and test evaluation for RUL-K2O regression and pre-knee warning.
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

import models as M

BOOT_SEED = 20261222
BOOT_DRAWS = 10000
DEFAULT_HORIZON = 50.0


def set_deterministic_seed(seed: int = BOOT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


set_deterministic_seed()

MAIN_MODELS = (
    ("ra_tabpfn", "RA-TabPFN (0 s training)"),
    ("mlp", "MLP (5-seed ensemble)"),
    ("cnn", "1D-CNN (5-seed ensemble)"),
    ("transformer", "Transformer (5-seed ensemble)"),
)
ABLATION_MODELS = (
    ("without_cddiff", "Without CDDiff"),
    ("random_retrieval", "Random retrieval"),
)

# Fallback hyperparameters when --split test --train runs standalone
FULL_TRAIN_SELECTED = {
    "lfp": {
        "MLP": (1e-3, 0.0, 12),
        "CNN": (3e-3, 1e-4, 15),
        "Transformer": (1e-3, 0.0, 7),
    },
    "ncm": {
        "MLP": (1e-3, 1e-4, 23),
        "CNN": (3e-3, 0.0, 38),
        "Transformer": (3e-4, 1e-4, 50),
    },
}


def _safe_ratio(num, den):
    if np.ndim(den) == 0:
        return float(num) / float(den) if den else float("nan")
    return np.divide(num, den, out=np.full(np.shape(den), np.nan, dtype=np.float64), where=den != 0)


def summarize_regression(cells: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-cell RUL-K2O MAE summary with cell-level bootstrap 95% CI."""
    err = np.abs(np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64))
    per_cell = pd.Series(err).groupby(np.asarray(cells, dtype=str), sort=True).mean()
    vals = per_cell.to_numpy(dtype=np.float64)
    n_cells = len(vals)
    draws = np.random.default_rng(BOOT_SEED).integers(0, n_cells, size=(BOOT_DRAWS, n_cells))
    boot_means = vals[draws].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "cells": n_cells,
        "cycles": int(len(y_true)),
        "per_cell_series": per_cell,
        "mean_mae": float(vals.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "median_mae": float(np.median(vals)),
    }


def summarize_pre_knee_warning(
    cells: np.ndarray,
    cycles: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon: float = DEFAULT_HORIZON,
) -> dict:
    """Cell-level pre-knee early-warning metrics at horizon H."""
    df = pd.DataFrame({
        "cell": np.asarray(cells, dtype=str),
        "cycle": np.asarray(cycles, dtype=np.int64),
        "true": np.asarray(y_true, dtype=np.float64),
        "pred": np.asarray(y_pred, dtype=np.float64),
    })
    if np.any(df["true"] <= 0.0):
        df = df[df["true"] > 0.0].copy()
    df["pos"] = df["true"] <= horizon
    df["alarm"] = df["pred"] <= horizon

    records = []
    for cid, grp in df.groupby("cell", sort=True):
        p = grp["pos"].to_numpy(dtype=bool)
        a = grp["alarm"].to_numpy(dtype=bool)
        tp = int(np.sum(p & a))
        fp = int(np.sum((~p) & a))
        tn = int(np.sum((~p) & (~a)))
        fn = int(np.sum(p & (~a)))
        m, n = int(p.sum()), int((~p).sum())
        hits = grp[p & a]
        records.append({
            "cell": cid,
            "accuracy": _safe_ratio(tp + tn, tp + tn + fp + fn),
            "f1": _safe_ratio(2 * tp, 2 * tp + fp + fn) if m > 0 else np.nan,
            "eligible": m > 0,
            "missed": float(tp == 0) if m > 0 else np.nan,
            "too_early": float(fp > 0) if n > 0 else np.nan,
            "never": float(not a.any()),
            "lead_cycles": float(hits["true"].max()) if len(hits) else np.nan,
        })

    cdf = pd.DataFrame(records)
    n_cells = len(cdf)
    draws = np.random.default_rng(BOOT_SEED).integers(0, n_cells, size=(BOOT_DRAWS, n_cells))
    weights = np.array([np.bincount(r, minlength=n_cells) for r in draws], dtype=np.float64)

    def _macro_ci(col: str) -> tuple[float, float, float]:
        s = cdf[col].astype(float)
        est = float(s.mean())
        sim = _safe_ratio(weights @ s.fillna(0.0).to_numpy(), weights @ s.notna().astype(float).to_numpy())
        ok = sim[np.isfinite(sim)]
        lo, hi = np.percentile(ok, [2.5, 97.5])
        return est, float(lo), float(hi)

    acc, acc_lo, acc_hi = _macro_ci("accuracy")
    f1, f1_lo, f1_hi = _macro_ci("f1")
    missed_rate = float(cdf["missed"].mean())
    return {
        "coverage_pct": 100.0 * (1.0 - missed_rate),
        "never_pct": 100.0 * float(cdf["never"].mean()),
        "premature_pct": 100.0 * float(cdf["too_early"].mean()),
        "median_lead": float(cdf["lead_cycles"].median()),
        "acc_pct": 100.0 * acc,
        "acc_lo_pct": 100.0 * acc_lo,
        "acc_hi_pct": 100.0 * acc_hi,
        "f1": f1,
        "f1_lo": f1_lo,
        "f1_hi": f1_hi,
    }


def _load_neural_split_ckpts(ckpt_dir: Path, ds_key: str, arch_tag: str, split_key: str) -> dict[int, dict]:
    if arch_tag in ("mlp", "cnn"):
        bundle = torch.load(ckpt_dir / f"{arch_tag}.pt", map_location="cpu", weights_only=False)
        return bundle[ds_key][split_key]
    if arch_tag == "transformer":
        return torch.load(ckpt_dir / f"transformer_{ds_key}_{split_key}.pt", map_location="cpu", weights_only=False)
    raise ValueError(f"Unknown neural architecture tag: {arch_tag}")


def evaluate_dataset(
    ds_key: str,
    npz_path: Path,
    ckpt_dir: Path,
    run_cv: bool,
    run_test: bool,
    run_ablations: bool,
    train_from_scratch: bool,
    tabpfn_device: torch.device,
    neural_device: torch.device,
) -> dict:
    with np.load(npz_path, allow_pickle=False) as d:
        x_cv = d["X_cv"].astype(np.float64)
        cell_cv = d["cell_cv"].astype(str)
        cycle_cv = d["cycle_cv"].astype(np.int64)
        k2o_cv = d["c_k2o_cv"].astype(np.float64)
        fold_cv = d["fold_cv"].astype(np.int64)

        x_test = d["X_test"].astype(np.float64)
        cell_test = d["cell_test"].astype(str)
        cycle_test = d["cycle_test"].astype(np.int64)
        k2o_test = d["c_k2o_test"].astype(np.float64)

        sub_cells = {f: set(d[f"fold{f}_sub_cells"].astype(str).tolist()) for f in range(5)}
        val_cells = {f: set(d[f"fold{f}_val_cells"].astype(str).tolist()) for f in range(5)}

    rul_cv = k2o_cv - cycle_cv
    rul_test = k2o_test - cycle_test
    tabpfn_ckpt = M.resolve_tabpfn_checkpoint(ckpt_dir)
    out: dict[str, dict] = {}
    cv_grid_trials: dict[str, list[dict]] = {"MLP": [], "CNN": [], "Transformer": []}

    if run_cv:
        pre_cv_idx = np.flatnonzero(rul_cv > 0.0)
        preds_cv = {k: np.empty(len(pre_cv_idx), dtype=np.float64) for k, _ in MAIN_MODELS}
        if run_ablations:
            for k, _ in ABLATION_MODELS:
                preds_cv[k] = np.empty(len(pre_cv_idx), dtype=np.float64)

        for f in range(5):
            hist_mask = fold_cv != f
            q_global = np.flatnonzero((fold_cv == f) & (rul_cv > 0.0))
            pos_in_pre = np.searchsorted(pre_cv_idx, q_global)

            preds_cv["ra_tabpfn"][pos_in_pre] = M.predict_ra_tabpfn(
                x_cv[hist_mask],
                cell_cv[hist_mask],
                cycle_cv[hist_mask],
                rul_cv[hist_mask],
                x_cv[q_global],
                cell_cv[q_global],
                cycle_cv[q_global],
                ckpt_path=tabpfn_ckpt,
                device=tabpfn_device,
            )

            if run_ablations:
                preds_cv["without_cddiff"][pos_in_pre] = M.predict_ra_tabpfn(
                    x_cv[hist_mask],
                    cell_cv[hist_mask],
                    cycle_cv[hist_mask],
                    rul_cv[hist_mask],
                    x_cv[q_global],
                    cell_cv[q_global],
                    cycle_cv[q_global],
                    ckpt_path=tabpfn_ckpt,
                    device=tabpfn_device,
                    use_cddiff=False,
                )
                preds_cv["random_retrieval"][pos_in_pre] = M.predict_ra_tabpfn(
                    x_cv[hist_mask],
                    cell_cv[hist_mask],
                    cycle_cv[hist_mask],
                    rul_cv[hist_mask],
                    x_cv[q_global],
                    cell_cv[q_global],
                    cycle_cv[q_global],
                    ckpt_path=tabpfn_ckpt,
                    device=tabpfn_device,
                    random_retrieval=True,
                    query_rows=q_global,
                    fold_offset=f,
                )

            for arch_tag, model_key in [("mlp", "MLP"), ("cnn", "CNN"), ("transformer", "Transformer")]:
                if train_from_scratch:
                    m_sub = np.isin(cell_cv, list(sub_cells[f]))
                    m_val = np.isin(cell_cv, list(val_cells[f]))
                    fold_trials = M.evaluate_inner_validation_grid(
                        model_key, x_cv[m_sub], rul_cv[m_sub], x_cv[m_val], cell_cv[m_val], rul_cv[m_val], neural_device
                    )
                    cv_grid_trials[model_key].extend(fold_trials)
                    lr, wd, ep = M.aggregate_grid_trials(fold_trials)
                    ckpts = M.fit_five_seed_ensemble(model_key, x_cv[hist_mask], rul_cv[hist_mask], lr, wd, ep, neural_device)
                else:
                    ckpts = _load_neural_split_ckpts(ckpt_dir, ds_key, arch_tag, f"fold{f}")
                preds_cv[arch_tag][pos_in_pre] = M.predict_neural_ensemble(x_cv[q_global], ckpts, neural_device)
            print(f"  Evaluated {ds_key.upper()} fold {f + 1}/5 ({len(q_global)} pre-knee cycles)", flush=True)

        out["cv"] = {
            "cells": cell_cv[pre_cv_idx],
            "cycles": cycle_cv[pre_cv_idx],
            "true": rul_cv[pre_cv_idx],
            "preds": preds_cv,
        }

    if run_test:
        pre_te_idx = np.flatnonzero(rul_test > 0.0)
        preds_te = {}
        preds_te["ra_tabpfn"] = M.predict_ra_tabpfn(
            x_cv,
            cell_cv,
            cycle_cv,
            rul_cv,
            x_test[pre_te_idx],
            cell_test[pre_te_idx],
            cycle_test[pre_te_idx],
            ckpt_path=tabpfn_ckpt,
            device=tabpfn_device,
        )
        for arch_tag, model_key in [("mlp", "MLP"), ("cnn", "CNN"), ("transformer", "Transformer")]:
            if train_from_scratch:
                if cv_grid_trials[model_key]:
                    lr, wd, ep = M.aggregate_grid_trials(cv_grid_trials[model_key])
                else:
                    lr, wd, ep = FULL_TRAIN_SELECTED[ds_key][model_key]
                ckpts = M.fit_five_seed_ensemble(model_key, x_cv, rul_cv, lr, wd, ep, neural_device)
            else:
                ckpts = _load_neural_split_ckpts(ckpt_dir, ds_key, arch_tag, "test")
            preds_te[arch_tag] = M.predict_neural_ensemble(x_test[pre_te_idx], ckpts, neural_device)
        print(f"  Evaluated {ds_key.upper()} independent test ({len(pre_te_idx)} pre-knee cycles)", flush=True)

        out["test"] = {
            "cells": cell_test[pre_te_idx],
            "cycles": cycle_test[pre_te_idx],
            "true": rul_test[pre_te_idx],
            "preds": preds_te,
        }

    return out


def _print_results(
    results: dict[str, dict],
    datasets: list[str],
    run_cv: bool,
    run_test: bool,
    run_ablations: bool,
    horizon: float,
) -> None:
    ds_titles = {"lfp": "LFP/graphite", "ncm": "NCM/graphite"}

    print("\n=== Per-cell RUL-K2O prognostic error (Table S2) ===")
    for sp_key, sp_title in [("cv", "Whole-cell five-fold cross-validation"), ("test", "Independent test set")]:
        if (sp_key == "cv" and not run_cv) or (sp_key == "test" and not run_test):
            continue
        model_list = list(MAIN_MODELS) + (list(ABLATION_MODELS) if (sp_key == "cv" and run_ablations) else [])
        rows = []
        ref_series = {
            ds: summarize_regression(
                results[ds][sp_key]["cells"], results[ds][sp_key]["true"], results[ds][sp_key]["preds"]["ra_tabpfn"]
            )["per_cell_series"]
            for ds in datasets
        }
        for m_key, m_label in model_list:
            row = {"Split": sp_title, "Model": m_label}
            for ds in datasets:
                s = summarize_regression(
                    results[ds][sp_key]["cells"], results[ds][sp_key]["true"], results[ds][sp_key]["preds"][m_key]
                )
                title = ds_titles[ds]
                row[f"{title} mean MAE [95% CI]"] = (
                    f"{s['mean_mae']:.1f} ({s['mean_mae']:.2f}) [{s['ci_lo']:.1f}, {s['ci_hi']:.1f}]"
                )
                row[f"{title} median MAE"] = f"{s['median_mae']:.1f} ({s['median_mae']:.2f})"
                if m_key != "ra_tabpfn":
                    diff = s["per_cell_series"].to_numpy() - ref_series[ds].to_numpy()
                    pval = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
                    row[f"{title} Wilcoxon p (unadj.)"] = f"{pval:.4g}"
                else:
                    row[f"{title} Wilcoxon p (unadj.)"] = "-"
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))
        print()

    print(f"=== Cell-level pre-knee early-warning performance at H = {int(horizon)} cycles (Table S3) ===")
    w_rows = []
    for sp_key, sp_title in [("cv", "Five-fold CV"), ("test", "Independent test")]:
        if (sp_key == "cv" and not run_cv) or (sp_key == "test" and not run_test):
            continue
        for ds in datasets:
            block = results[ds][sp_key]
            for m_key, m_label in MAIN_MODELS:
                w = summarize_pre_knee_warning(
                    block["cells"], block["cycles"], block["true"], block["preds"][m_key], horizon=horizon
                )
                w_rows.append({
                    "Split / Dataset": f"{sp_title} - {ds_titles[ds]}",
                    "Model": m_label,
                    "Coverage (%)": f"{w['coverage_pct']:.1f}",
                    "Never warned (%)": f"{w['never_pct']:.1f}",
                    "Premature (%)": f"{w['premature_pct']:.1f}",
                    "Median lead (cycles)": f"{w['median_lead']:.1f}",
                    "Per-cell accuracy (%) [95% CI]": f"{w['acc_pct']:.1f} [{w['acc_lo_pct']:.1f}, {w['acc_hi_pct']:.1f}]",
                    "Per-cell F1 [95% CI]": f"{w['f1']:.3f} [{w['f1_lo']:.3f}, {w['f1_hi']:.3f}]",
                })
    print(pd.DataFrame(w_rows).to_string(index=False))


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=here / "data")
    parser.add_argument("--ckpt-dir", type=Path, default=here / "checkpoints")
    parser.add_argument("--dataset", choices=("all", "lfp", "ncm"), default="all")
    parser.add_argument("--split", choices=("all", "cv", "test"), default="all")
    parser.add_argument("--ablations", action="store_true", help="include five-fold TabPFN ablations")
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON, help="warning horizon H in cycles")
    parser.add_argument("--train", action="store_true", help="retrain neural baselines from scratch")
    parser.add_argument("--save-predictions", type=Path, default=None, help="CSV path for per-cycle predictions")
    args = parser.parse_args()

    datasets = ["lfp", "ncm"] if args.dataset == "all" else [args.dataset]
    run_cv = args.split in ("all", "cv")
    run_test = args.split in ("all", "test")

    gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz_files = {
        "lfp": args.data_dir / "lfp_124cells.npz",
        "ncm": args.data_dir / "ncm_47cells.npz",
    }
    for ds in datasets:
        if not npz_files[ds].is_file():
            raise FileNotFoundError(f"Missing dataset archive: {npz_files[ds]}")

    results = {}
    export_frames = []
    for ds in datasets:
        results[ds] = evaluate_dataset(
            ds_key=ds,
            npz_path=npz_files[ds],
            ckpt_dir=args.ckpt_dir,
            run_cv=run_cv,
            run_test=run_test,
            run_ablations=args.ablations,
            train_from_scratch=args.train,
            tabpfn_device=gpu_device,
            neural_device=gpu_device,
        )
        if args.save_predictions is not None:
            for sp_key, block in results[ds].items():
                df_sp = pd.DataFrame({
                    "dataset": ds.upper(),
                    "split": sp_key,
                    "cell_id": block["cells"],
                    "cycle": block["cycles"],
                    "true_rul_k2o": block["true"],
                })
                for m_key, vals in block["preds"].items():
                    df_sp[m_key] = vals
                export_frames.append(df_sp)

    _print_results(results, datasets, run_cv, run_test, args.ablations, args.horizon)

    if args.save_predictions is not None and export_frames:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(export_frames, ignore_index=True).to_csv(args.save_predictions, index=False)
        print(f"\nSaved per-cycle predictions to {args.save_predictions}")


if __name__ == "__main__":
    main()
