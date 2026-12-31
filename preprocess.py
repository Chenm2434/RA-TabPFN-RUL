# Extract early check-up CDDiff features, partial CC-CV profiles, and knee-onset cycles.
from __future__ import annotations

import argparse
import io
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew

GAMMA_CYCLES = 1e-8
CDDIFF_GRID_POINTS = 1000
CC_NODES = 40
CV_NODES = 100
LFP_CV_CUTOFF = 0.055   # C-rate in MIT; Amperes in XJTU
NCM_CV_CUTOFF = 0.400

CDDIFF_COLUMNS = [
    f"{var}_{stat}"
    for var in ("delta_V", "delta_I")
    for stat in ("mean", "var", "kurt", "iqr", "skew")
]
FEATURE_NAMES = np.asarray(
    [f"cc_q_{i:02d}" for i in range(CC_NODES)]
    + [f"cv_q_{i:03d}" for i in range(CV_NODES)]
    + CDDIFF_COLUMNS
    + ["cycle"],
    dtype="U24",
)


def _single_bacon_watts(x: np.ndarray, a0: float, a1: float, a2: float, c1: float) -> np.ndarray:
    return a0 + a1 * (x - c1) + a2 * (x - c1) * np.tanh((x - c1) / GAMMA_CYCLES)


def _double_bacon_watts(
    x: np.ndarray, a0: float, a1: float, a2: float, a3: float, c0: float, c2: float
) -> np.ndarray:
    return (
        a0
        + a1 * (x - c0)
        + a2 * (x - c0) * np.tanh((x - c0) / GAMMA_CYCLES)
        + a3 * (x - c2) * np.tanh((x - c2) / GAMMA_CYCLES)
    )


def _protocol_family(cell_id: str) -> str:
    lower = cell_id.lower()
    raw = lower[5:] if lower.startswith("matr_") else lower
    if lower.startswith("matr_") or (raw.startswith("b") and raw[1:].replace("c", "").isdigit()):
        return "LFP"
    if "rw" in lower:
        return "NCM_RW"
    if "r3" in lower:
        return "NCM_R3"
    if "r2.5" in lower or "r25" in lower:
        return "NCM_R2.5"
    if "3c" in lower:
        return "NCM_3C"
    if "2c" in lower:
        return "NCM_2C"
    raise ValueError(f"Unrecognized battery identifier: {cell_id}")


def identify_k2o(cell_id: str, q_dis_trajectory: np.ndarray) -> float:
    """Offline Double Bacon-Watts knee-onset cycle c_K2O from a discharge-capacity curve."""
    q = np.asarray(q_dis_trajectory, dtype=np.float64)
    q = q[np.isfinite(q)]
    family = _protocol_family(cell_id)

    window_and_init = {
        "LFP": (0.0, [1.0, -1e-3, -1e-3, 0.7], (0.8, 1.1, 0.5)),
        "NCM_2C": (0.25, [1.0, -1.5e-4, -2.5e-4, 0.5], (0.75, 1.05, 1.0 / 3.0)),
        "NCM_3C": (0.35, [1.0, -3e-4, -3e-4, 0.65], (0.75, 1.05, 1.0 / 3.0)),
        "NCM_R2.5": (0.55, [1.0, -2e-4, -2e-4, 0.75], (0.85, 1.08, 0.5)),
        "NCM_R3": (0.40, [1.0, -1e-4, -4e-4, 0.75], (0.8, 1.1, 0.5)),
        "NCM_RW": (0.30, [1.0, -2e-4, -3e-4, 0.75], (0.8, 1.1, 0.5)),
    }
    start_ratio, init_single, (r_c0, r_c2, slope_frac) = window_and_init[family]
    start_idx = int(len(q) * start_ratio)
    y = q[start_idx:]
    if len(y) < 10:
        raise ValueError(f"Insufficient discharge-capacity points for {cell_id}: {len(y)}")

    x = np.arange(len(y), dtype=np.float64) + 1.0
    p0_single = init_single[:3] + [len(y) * init_single[3]]
    popt_s, _ = curve_fit(_single_bacon_watts, x, y, p0=p0_single, maxfev=5000)

    p0_double = [
        popt_s[0],
        popt_s[1] + popt_s[2] * slope_frac,
        popt_s[2],
        popt_s[2] * slope_frac,
        r_c0 * popt_s[3],
        r_c2 * popt_s[3],
    ]
    popt_d, _ = curve_fit(_double_bacon_watts, x, y, p0=p0_double, maxfev=5000)
    c_k2o = float(start_idx + popt_d[4])

    # Strip cycle-0 pre-cycle row in MIT b2/b3
    raw_name = cell_id[5:] if cell_id.startswith("MATR_") else cell_id
    if family == "LFP" and (raw_name.startswith("b2c") or raw_name.startswith("b3c")):
        c_k2o -= 1.0
    return c_k2o


def _read_current_trace(cycle_record: dict) -> np.ndarray:
    for key in ("current_trace", "current_in_A"):
        if key in cycle_record:
            return np.asarray(cycle_record[key], dtype=np.float64)
    raise KeyError("Cycle record missing 'current_trace' / 'current_in_A'")


def _sustained_discharge_start(current_trace: np.ndarray, start_index: int) -> int:
    neg = current_trace[start_index:] < -0.1
    if len(neg) < 2:
        return len(current_trace)
    pairs = np.flatnonzero(neg[:-1] & neg[1:])
    return start_index + int(pairs[0]) if len(pairs) > 0 else len(current_trace)


def _distributional_stats(arr: np.ndarray) -> list[float]:
    valid = arr[~np.isnan(arr)]
    if len(valid) < 10:
        raise ValueError("Fewer than 10 valid points on aligned capacity grid")
    q75, q25 = np.percentile(valid, [75, 25])
    return [
        float(np.mean(valid)),
        float(np.var(valid)),
        float(kurtosis(valid)),
        float(q75 - q25),
        float(skew(valid)),
    ]


def extract_cddiff_checkup(cycle_record: dict, n_points: int = CDDIFF_GRID_POINTS) -> np.ndarray:
    """Capacity-aligned 10-feature CDDiff descriptor from an early check-up cycle."""
    current_trace = _read_current_trace(cycle_record)
    v_v = np.asarray(cycle_record["voltage_in_V"], dtype=np.float64)
    q_ch_all = np.asarray(cycle_record["charge_capacity_in_Ah"], dtype=np.float64)
    q_dis_all = np.asarray(cycle_record["discharge_capacity_in_Ah"], dtype=np.float64)

    pos = np.flatnonzero(current_trace > 0.1)
    if len(pos) == 0:
        raise ValueError("Check-up cycle contains no charging samples above 0.1")
    a = int(pos[0])
    b = _sustained_discharge_start(current_trace, a)
    if b >= len(current_trace):
        raise ValueError("Check-up cycle contains no sustained discharge below -0.1")
    after_pos = np.flatnonzero(current_trace[b:] > 0.1)
    stop = b + int(after_pos[0]) if len(after_pos) > 0 else len(current_trace)

    ch_idx = np.flatnonzero(current_trace[:b] > 0.1)
    dis_idx = b + np.flatnonzero(current_trace[b:stop] < -0.1)
    if len(ch_idx) < 10 or len(dis_idx) < 10:
        raise ValueError("Insufficient charging or discharging points in first check-up pair")

    q_ch, v_ch, i_ch = q_ch_all[ch_idx], v_v[ch_idx], current_trace[ch_idx]
    q_dis, v_dis, i_dis = q_dis_all[dis_idx], v_v[dis_idx], np.abs(current_trace[dis_idx])

    q_grid = np.linspace(0.0, float(np.max(q_ch)), n_points)
    q_dis_rev = float(np.max(q_dis)) - q_dis

    with np.errstate(divide="ignore", invalid="ignore"):
        v_ch_g = interp1d(q_ch, v_ch, kind="linear", bounds_error=False, fill_value=np.nan)(q_grid)
        i_ch_g = interp1d(q_ch, i_ch, kind="linear", bounds_error=False, fill_value=np.nan)(q_grid)
        v_dis_g = interp1d(q_dis_rev, v_dis, kind="linear", bounds_error=False, fill_value=np.nan)(q_grid)
        i_dis_g = interp1d(q_dis_rev, i_dis, kind="linear", bounds_error=False, fill_value=np.nan)(q_grid)

    dv = v_ch_g - v_dis_g
    di = i_ch_g - i_dis_g
    if int(np.sum(~(np.isnan(dv) | np.isnan(di)))) < 10:
        raise ValueError("Insufficient overlapping capacity points for CDDiff")

    # Decimal round-trip to match archived CSV float64
    vals = _distributional_stats(dv) + _distributional_stats(di)
    line = "cell," + ",".join(f"f{k}" for k in range(10)) + "\nc," + ",".join(map(str, vals)) + "\n"
    return pd.read_csv(io.StringIO(line), index_col="cell").iloc[0].to_numpy(dtype=np.float64)


def _find_cv_start_lfp(current_trace: np.ndarray, voltage_v: np.ndarray) -> int | None:
    if len(current_trace) < 4:
        return None
    i_max = float(np.max(current_trace))
    i_max_idx = int(np.argmax(current_trace))
    for i in range(i_max_idx, len(current_trace) - 3):
        if current_trace[i] < 0.90 * i_max:
            continue
        if not (3.58 <= voltage_v[i] <= 3.62):
            continue
        if current_trace[i] - current_trace[i + 1] < 0.01:
            continue
        if current_trace[i] - current_trace[i + 3] <= 0.05:
            continue
        if all(current_trace[j + 1] <= current_trace[j] + 0.001 for j in range(i, i + 3)):
            return i
    return None


def _find_cv_start_ncm(
    current_trace: np.ndarray, voltage_v: np.ndarray | None, min_decline: float
) -> int | None:
    if len(current_trace) < 5:
        return None
    i_max = float(np.max(current_trace))
    i_max_idx = int(np.argmax(current_trace))
    for i in range(i_max_idx, len(current_trace) - 5):
        if current_trace[i] < 0.95 * i_max:
            continue
        if voltage_v is not None and not all(4.18 <= voltage_v[j] <= 4.22 for j in range(i, i + 5)):
            continue
        if all(current_trace[j + 1] < current_trace[j] for j in range(i, i + 4)):
            if current_trace[i] - current_trace[i + 1] >= min_decline:
                return i
    return None


def _interpolate_cc_capacity(
    cc_v: np.ndarray, cc_i: np.ndarray, cc_q: np.ndarray, v_min: float, v_max: float
) -> tuple[np.ndarray, float]:
    q_rel = cc_q - cc_q[0]
    vmin_idx = int(np.argmin(cc_v))
    v_mon = cc_v[vmin_idx:]
    i_mon = cc_i[vmin_idx:]
    q_mon = q_rel[vmin_idx:]
    vmin_act = float(v_mon[0])
    vmax_act = float(v_mon.max())
    v_grid = np.linspace(v_min, v_max, CC_NODES)

    with np.errstate(divide="ignore", invalid="ignore"):
        i_interp = interp1d(v_mon, i_mon, kind="linear", bounds_error=False, fill_value="extrapolate")(v_grid)
        if vmin_act <= v_min:
            q_raw = interp1d(v_mon, q_mon, kind="linear", bounds_error=False, fill_value="extrapolate")(v_grid)
            q_corr = q_raw - q_raw[0]
        else:
            first_idx = int(np.searchsorted(v_grid, vmin_act))
            q_corr = np.zeros_like(v_grid)
            if first_idx < len(v_grid):
                q_corr[first_idx:] = interp1d(
                    v_mon, q_mon, kind="linear", bounds_error=False, fill_value="extrapolate"
                )(v_grid[first_idx:])

    if vmax_act < v_max:
        last_idx = int(np.searchsorted(v_grid, vmax_act, side="right")) - 1
        if 0 <= last_idx < len(v_grid) - 1:
            q_corr[last_idx + 1:] = q_corr[last_idx]
    return q_corr, float(np.max(i_interp))


def _interpolate_cv_capacity(
    cv_current_trace: np.ndarray, cv_q: np.ndarray, cv_upper: float, cv_cutoff: float
) -> np.ndarray:
    i_abs = np.abs(cv_current_trace)
    q_rel = cv_q - cv_q[0]
    non_mon = np.where(np.diff(i_abs) >= 0)[0]
    if len(non_mon) > 0:
        keep = np.ones(len(i_abs), dtype=bool)
        keep[non_mon] = False
        i_abs, q_rel = i_abs[keep], q_rel[keep]
    _, uniq_idx = np.unique(i_abs, return_index=True)
    if len(uniq_idx) < len(i_abs):
        i_abs, q_rel = i_abs[uniq_idx], q_rel[uniq_idx]
    if len(i_abs) < 3:
        raise ValueError("Fewer than 3 monotonic CV points")

    i_asc = np.linspace(cv_cutoff, cv_upper, CV_NODES)
    q_asc = interp1d(i_abs[::-1], q_rel[::-1], kind="linear", bounds_error=False, fill_value="extrapolate")(i_asc)
    q_desc = q_asc[::-1]
    return q_desc - q_desc[0]


def extract_partial_cccv_profile(dataset: str, cycle_record: dict) -> np.ndarray:
    """Resample 140-node upper-voltage partial CC-CV charging capacity profile."""
    current_trace = _read_current_trace(cycle_record)
    v_all = np.asarray(cycle_record["voltage_in_V"], dtype=np.float64)
    q_all = np.asarray(cycle_record["charge_capacity_in_Ah"], dtype=np.float64)

    if dataset == "LFP":
        valid_qc = np.where(q_all > 0.8)[0]
        if len(valid_qc) == 0:
            raise ValueError("No points with Q_ch > 0.8 Ah")
        s0 = int(valid_qc[0])
        end_idx = None
        for idx in range(len(current_trace) - 1, s0 - 1, -1):
            if current_trace[idx] >= 0.01 and 3.598 <= v_all[idx] <= 3.602:
                end_idx = idx
                break
        if end_idx is None:
            raise ValueError("Failed to locate LFP CV end point")
        start_idx = None
        for idx in range(s0, min(end_idx, len(current_trace) - 3)):
            if all(0.98 <= current_trace[idx + k] <= 1.02 for k in range(4)) or all(
                1.08 <= current_trace[idx + k] <= 1.12 for k in range(4)
            ):
                start_idx = idx
                break
        if start_idx is None or start_idx >= end_idx:
            raise ValueError("Failed to locate LFP upper-CC start point")

        b = _sustained_discharge_start(current_trace, start_idx)
        if b <= end_idx:
            valid_pre = np.flatnonzero(
                (current_trace[start_idx:b] >= 0.01)
                & (v_all[start_idx:b] >= 3.598)
                & (v_all[start_idx:b] <= 3.602)
            )
            if len(valid_pre) == 0:
                raise ValueError("No clean LFP CV end point before sustained discharge")
            end_idx = start_idx + int(valid_pre[-1])

        v_seg = v_all[start_idx : end_idx + 1]
        current_seg = current_trace[start_idx : end_idx + 1]
        q_seg = q_all[start_idx : end_idx + 1]

        cv_idx = _find_cv_start_lfp(current_seg, v_seg)
        if cv_idx is None:
            raise ValueError("Failed to detect LFP CC-CV transition")
        cand = np.where(v_seg >= 3.405)[0]
        cand = cand[cand < cv_idx]
        if len(cand) == 0:
            raise ValueError("No LFP CC samples above 3.405 V")
        cc_idx = int(cand[0])
        if np.any(v_seg[cc_idx:cv_idx] < 3.405):
            if len(cand) < 2:
                raise ValueError("Non-monotonic LFP CC onset below 3.405 V")
            cc_idx = int(cand[1])

        q_cc, cc_imax = _interpolate_cc_capacity(
            v_seg[cc_idx : cv_idx + 1],
            current_seg[cc_idx : cv_idx + 1],
            q_seg[cc_idx : cv_idx + 1],
            3.405,
            3.600,
        )
        cv_upper = min((1.0, 1.1), key=lambda c: abs(c - cc_imax))
        q_cv = _interpolate_cv_capacity(current_seg[cv_idx:], q_seg[cv_idx:], cv_upper, cv_cutoff=LFP_CV_CUTOFF)
    elif dataset == "NCM":
        chg_idx = np.where(current_trace > 0.1)[0]
        if len(chg_idx) == 0:
            raise ValueError("No charging points above 0.1 A")
        b = _sustained_discharge_start(current_trace, int(chg_idx[0]))
        chg_idx = chg_idx[chg_idx < b]

        v_chg, i_chg = v_all[chg_idx], current_trace[chg_idx]
        m_cc = np.where(v_chg >= 4.0)[0]
        m_cv = np.where(v_chg >= 4.1997)[0]
        if len(m_cc) == 0 or len(m_cv) == 0:
            raise ValueError("Missing NCM 4.0 V CC start or 4.2 V CV transition")
        start_idx = int(chg_idx[m_cc[0]])
        cv_coarse = int(chg_idx[m_cv[0]])
        m_end = np.where(i_chg <= 0.1)[0]
        end_idx = int(chg_idx[max(int(m_end[0]) - 1, 0)]) if len(m_end) > 0 else int(chg_idx[-1])
        if not (start_idx < cv_coarse < end_idx):
            raise ValueError("Invalid NCM CC-CV boundary ordering")

        v_seg = v_all[start_idx : end_idx + 1]
        current_seg = current_trace[start_idx : end_idx + 1]
        q_seg = q_all[start_idx : end_idx + 1]

        cv_idx = _find_cv_start_ncm(current_seg, v_seg, min_decline=0.02)
        if cv_idx is None:
            cv_idx = _find_cv_start_ncm(current_seg, None, min_decline=0.01)
        if cv_idx is None or cv_idx <= 0 or cv_idx >= len(v_seg):
            raise ValueError("Failed to detect NCM CC-CV transition")

        q_cc, _ = _interpolate_cc_capacity(
            v_seg[: cv_idx + 1], current_seg[: cv_idx + 1], q_seg[: cv_idx + 1], 4.005, 4.200
        )
        i_cv_max_act = float(np.max(np.abs(current_seg[cv_idx:])))
        cv_upper = min((1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0), key=lambda c: abs(c - i_cv_max_act))
        q_cv = _interpolate_cv_capacity(current_seg[cv_idx:], q_seg[cv_idx:], cv_upper, cv_cutoff=NCM_CV_CUTOFF)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    q_140 = np.concatenate([q_cc, q_cv + q_cc[-1]]).astype(np.float32).astype(np.float64)
    if q_140.shape != (CC_NODES + CV_NODES,) or not np.isfinite(q_140).all():
        raise ValueError("Invalid 140-node charging capacity vector")
    return q_140


def rebuild_datasets(
    raw_dir: Path,
    capacity_dir: Path | None,
    splits_csv: Path,
    out_dir: Path,
    checkup_cycle: int = 2,
) -> None:
    meta = pd.read_csv(splits_csv)
    cap_tables = {}
    if capacity_dir is not None:
        for ds, pattern in [("LFP", "*MIT*.csv"), ("NCM", "*XJTU*.csv")]:
            matches = sorted(capacity_dir.glob(pattern))
            if matches:
                cap_tables[ds] = pd.read_csv(matches[0])

    for ds, subdir, out_name in [
        ("LFP", "MATR", "lfp_124cells.npz"),
        ("NCM", "XJTU", "ncm_47cells.npz"),
    ]:
        sub_meta = meta[meta["dataset"] == ds].copy()
        split_buckets = {"cv": [], "test": []}

        for row in sub_meta.itertuples(index=False):
            cid = str(row.cell_id)
            pkl_path = raw_dir / subdir / f"{cid}.pkl"
            if not pkl_path.is_file():
                pkl_path = raw_dir / f"{cid}.pkl"
            if not pkl_path.is_file():
                raise FileNotFoundError(f"Missing processed cell file: {pkl_path}")

            with pkl_path.open("rb") as f:
                cell_obj = pickle.load(f)
            cycles_raw = cell_obj["cycle_data"]

            if ds in cap_tables:
                col_key = cid.replace("MATR_", "").replace("XJTU_", "")
                col = col_key if col_key in cap_tables[ds].columns else cid
                c_k2o = identify_k2o(cid, cap_tables[ds][col].dropna().to_numpy(dtype=np.float64))
                if ds == "NCM":
                    # Match float32 serialization of archived NCM labels
                    c_k2o = float(np.float32(c_k2o))
            else:
                c_k2o = float(row.c_k2o)

            fp_10 = extract_cddiff_checkup(cycles_raw[checkup_cycle - 1])
            for rec in cycles_raw:
                c_num = int(rec["cycle_number"])
                if c_num <= checkup_cycle or c_num % 10 != 0:
                    continue
                try:
                    q_140 = extract_partial_cccv_profile(ds, rec)
                except ValueError:
                    continue
                x_151 = np.r_[q_140, fp_10, float(c_num)]
                split_buckets[str(row.split)].append(
                    (cid, c_num, c_k2o, int(row.cv_outer_fold), str(row.batch_or_protocol_group), str(row.charging_policy), x_151)
                )
            print(f"[{ds}] {cid}: split={row.split}, c_K2O={c_k2o:.2f}", flush=True)

        payload = {"feature_names": FEATURE_NAMES}
        for sp in ("cv", "test"):
            rows = split_buckets[sp]
            payload[f"cell_{sp}"] = np.asarray([r[0] for r in rows], dtype="U32")
            payload[f"cycle_{sp}"] = np.asarray([r[1] for r in rows], dtype=np.int32)
            payload[f"c_k2o_{sp}"] = np.asarray([r[2] for r in rows], dtype=np.float64)
            payload[f"group_{sp}"] = np.asarray([r[4] for r in rows], dtype="U16")
            payload[f"protocol_{sp}"] = np.asarray([r[5] for r in rows], dtype="U32")
            payload[f"X_{sp}"] = np.vstack([r[6] for r in rows]).astype(np.float64)
            if sp == "cv":
                payload["fold_cv"] = np.asarray([r[3] for r in rows], dtype=np.int32)

        cv_meta = sub_meta[sub_meta["split"] == "cv"]
        for f in range(5):
            hist = cv_meta[cv_meta["cv_outer_fold"] != f]
            is_val = hist["cv_inner_val_folds"].astype(str).apply(lambda s: str(f) in s.split(";"))
            payload[f"fold{f}_val_cells"] = np.asarray(sorted(hist.loc[is_val, "cell_id"].tolist()), dtype="U32")
            payload[f"fold{f}_sub_cells"] = np.asarray(sorted(hist.loc[~is_val, "cell_id"].tolist()), dtype="U32")

        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / out_name, **payload)
        print(f"Saved {out_dir / out_name}", flush=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True, help="directory of BatteryML .pkl cell files")
    parser.add_argument("--capacity-dir", type=Path, default=None, help="optional wide capacity CSV directory")
    parser.add_argument("--splits-csv", type=Path, default=here / "data" / "cell_splits_and_k2o.csv")
    parser.add_argument("--out-dir", type=Path, default=here / "data")
    parser.add_argument("--checkup-cycle", type=int, default=2)
    args = parser.parse_args()
    rebuild_datasets(args.raw_dir, args.capacity_dir, args.splits_csv, args.out_dir, args.checkup_cycle)


if __name__ == "__main__":
    main()
