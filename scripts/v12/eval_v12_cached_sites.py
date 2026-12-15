"""Evaluate Mori v12 vs equal-TTA baselines directly from cached features & labels in Drive.

Requires zero external downloads (no Zenodo needed once feature_cache/ and labels_<modo>/ exist).
Pairs each held-out test cache to its exact label matrix via:
  1. Geographic site clustering from manifest (lat, lon),
  2. Exact frame-count match (T_cache == T_label),
  3. Optimal bipartite assignment maximizing positive-label expert logit contrast (+ mtime tie-break).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avescopio.p0_core import (
    calibration_metrics,
    fuse_noisy_or_np,
    geo_logodds_delta,
    recall_at_precision_tiesafe,
)
from scripts.v9.eval_utils_v9 import acoustic_gated_temporal_v9, apply_bayesian_geo_logodds
from scripts.v12.extract_v12_features import load_cache
from scripts.v12.train_v12_oof import predict_site

TEST_REF_COORDS = {
    "DEVA":  (-21.6, 165.3),  # New Caledonia (OC)
    "BMT":   (-16.5, -56.4),  # Pantanal, Brazil (SA)
    "DONG":  ( 11.4, 107.4),  # Vietnam (AS)
    "BOLIN": ( 37.0,  -6.5),  # Donana, Spain (EU)
    "BUR":   ( 11.2,  -4.3),  # Burkina Faso (AF)
}


def nearest_test_site(lat: float, lon: float, max_deg: float = 12.0) -> str | None:
    best_site, best_dist = None, float("inf")
    for site, (rlat, rlon) in TEST_REF_COORDS.items():
        d = float(np.hypot(lat - rlat, lon - rlon))
        if d < best_dist:
            best_site, best_dist = site, d
    return best_site if best_dist <= max_deg else None


def pair_site_caches_and_labels(caches: list[Path], lbls: list[Path], cols: list[int]):
    """Exact bipartite pairing between cached recordings and label matrices for one site."""
    if len(caches) != len(lbls):
        raise ValueError(f"Mismatch: {len(caches)} caches vs {len(lbls)} label files")
    n = len(caches)
    cache_data = []
    for c in caches:
        d = load_cache(c, cols)
        z_max = np.where(d["coverage"][None, :, :2], d["logits"][:, :, :2], -20.0).max(axis=-1)
        mtime = (c / "manifest.json").stat().st_mtime
        cache_data.append((c, d, z_max, mtime))
    lbl_data = [(p, np.load(p, allow_pickle=False), p.stat().st_mtime) for p in lbls]

    score = np.full((n, n), -1e9, dtype=np.float64)
    for i, (_, d, z_max, mt_c) in enumerate(cache_data):
        t_c = z_max.shape[0]
        for j, (_, y, mt_l) in enumerate(lbl_data):
            if y.shape != z_max.shape:
                continue
            pos = y == 1
            neg = y == 0
            if pos.any() and neg.any():
                contrast = float(z_max[pos].mean() - z_max[neg].mean())
            else:
                contrast = 0.0
            dt = abs(mt_l - mt_c)
            score[i, j] = contrast + 0.05 * float(np.exp(-dt / 120.0))

    row_ind, col_ind = linear_sum_assignment(-score)
    pairs = []
    margins = []
    for i, j in zip(row_ind, col_ind):
        if score[i, j] < -1e8:
            raise ValueError(f"Could not match cache {caches[i].name} to any label matrix with same shape")
        best_other = max((score[i, k] for k in range(n) if k != j), default=-1e9)
        if (lbl_data[j][1] == 1).any() and best_other > -1e8:
            margins.append(score[i, j] - best_other)
        pairs.append((cache_data[i][0], cache_data[i][1], lbl_data[j][0], lbl_data[j][1]))
    min_margin = float(min(margins)) if margins else 0.0
    return pairs, min_margin


def eval_from_y_matrices(probs_files: list[np.ndarray], y_files: list[np.ndarray], th: float = 0.50) -> dict:
    """Compute core P0 window & presence metrics directly from ground-truth [T,C] matrices."""
    Y = np.concatenate(y_files, axis=0)
    P = np.concatenate(probs_files, axis=0)
    valid = np.isfinite(Y)
    y_flat = (Y[valid] > 0.5).astype(np.int32)
    p_flat = P[valid].astype(np.float64)

    ap_micro = float(average_precision_score(y_flat, p_flat)) if y_flat.any() else 0.0
    pos_counts = np.nansum(Y == 1, axis=0)
    aps_ge3 = []
    for c in np.flatnonzero(pos_counts >= 3):
        vc = np.isfinite(Y[:, c])
        yc = (Y[vc, c] > 0.5).astype(np.int32)
        if yc.any() and not yc.all():
            aps_ge3.append(float(average_precision_score(yc, P[vc, c])))
    macro_ap_ge3 = float(np.mean(aps_ge3)) if aps_ge3 else 0.0

    r75, th75, p75 = recall_at_precision_tiesafe(y_flat, p_flat, 0.75)
    r80, th80, p80 = recall_at_precision_tiesafe(y_flat, p_flat, 0.80)
    cal = calibration_metrics(y_flat, p_flat)

    pred_bin = p_flat >= th
    tp = int((pred_bin & (y_flat == 1)).sum())
    fp = int((pred_bin & (y_flat == 0)).sum())
    fn = int(((~pred_bin) & (y_flat == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    win_f1 = 2 * prec * rec / max(1e-9, prec + rec)

    # Absent species false positives across the site
    gt_present = (np.nan_to_num(Y, nan=0.0) > 0.5).any(axis=0)
    pr_present = (P >= th).any(axis=0)
    absent_false = int((pr_present & ~gt_present).sum())

    # Recording-level species presence AP & R@P80
    Y_rec = np.stack([(np.nan_to_num(y, nan=0.0) > 0.5).any(axis=0) for y in y_files], axis=0)
    P_rec = np.stack([p.max(axis=0) for p in probs_files], axis=0)
    rec_ap = float(average_precision_score(Y_rec.ravel(), P_rec.ravel())) if Y_rec.any() else 0.0
    rec_r80, _, _ = recall_at_precision_tiesafe(Y_rec.ravel(), P_rec.ravel(), 0.80)

    return {
        "macro_ap_ge3": round(macro_ap_ge3, 4),
        "ap_micro": round(ap_micro, 4),
        "r_at_p75": round(float(r75), 4),
        "r_at_p80": round(float(r80), 4),
        "win_f1": round(float(win_f1), 4),
        "win_prec": round(float(prec), 4),
        "win_rec": round(float(rec), 4),
        "rec_sp_ap": round(rec_ap, 4),
        "rec_sp_r_at_p80": round(float(rec_r80), 4),
        "brier": round(float(cal["brier"]), 5),
        "ece_adapt": round(float(cal["ece_adapt"]), 5),
        "absent_species_false": absent_false,
        "n_pos_windows": int(y_flat.sum()),
        "n_species_ge3": int(len(aps_ge3)),
    }


def evaluate_cached_sites(save_root: Path, modo: str = "piloto", device: str = "cuda"):
    save_root = Path(save_root)
    ds_path = save_root / f"dataset_v12_{modo}.json"
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    cols = ds["columns"]
    train_hashes = {Path(r["cache"]).name for r in ds["records"]}

    cache_dir = save_root / "feature_cache"
    labels_dir = save_root / f"labels_{modo}"
    train_out = save_root / f"train_v12_{modo}"
    ckpt_v12 = train_out / "mori-v12-p1.pt"
    repo_root = Path(__file__).resolve().parents[2]
    v11_params = json.loads((repo_root / "models/sota-v11/v11_fusion_params.json").read_text(encoding="utf-8"))

    # Group non-training caches by nearest held-out test site
    caches_by_site: dict[str, list[Path]] = {s: [] for s in TEST_REF_COORDS}
    for d in sorted(cache_dir.iterdir()):
        if not d.is_dir() or d.name in train_hashes:
            continue
        mf = d / "manifest.json"
        if not mf.exists():
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        st = nearest_test_site(float(meta["lat"]), float(meta["lon"]))
        if st is not None:
            caches_by_site[st].append(d)

    models_order = [
        "Perch 2.0 (3-view TTA)",
        "BirdNET+ V3.0 (3-view TTA)",
        "v9 Dual Lineal (3-view TTA)",
        "v11 Noisy-OR (3-view TTA)",
        "Mori v12 (inductive)",
        "Mori v12 (adaptive)",
    ]

    site_reports = {}
    for site in TEST_REF_COORDS:
        lbls = sorted(labels_dir.glob(f"{site}_*.npy"))
        caches = caches_by_site[site]
        if not lbls or not caches:
            print(f"[AVISO] Saltando {site}: {len(caches)} caches, {len(lbls)} labels", flush=True)
            continue
        pairs, min_margin = pair_site_caches_and_labels(caches, lbls, cols)
        print(f"\n=== {site} ({len(pairs)} wavs | emparejamiento margen mín={min_margin:+.2f}) ===", flush=True)

        v12_rows = [{"site": site, "cache": str(c)} for c, _, _, _ in pairs]
        preds_by_model = {m: [] for m in models_order}
        preds_by_model["Mori v12 (inductive)"] = predict_site(v12_rows, ckpt_v12, device=device, preset="inductive")
        preds_by_model["Mori v12 (adaptive)"] = predict_site(v12_rows, ckpt_v12, device=device, preset="adaptive")

        y_files = []
        for _, d, _, y_mat in pairs:
            y_files.append(y_mat)
            sil = d["silent"].astype(bool)
            occ = np.where(d["has_geo3"], d["occurrence"], 0.5).astype("float32")
            has_p = d["coverage"][:, 0].astype(bool)
            zp = d["logits"][:, :, 0]
            zb = d["logits"][:, :, 1]

            p_p2 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zp, occ, lam=0.45, pi_ref=0.50), sil)
            p_p2[sil] = 0.0
            p_b3 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zb, occ, lam=0.45, pi_ref=0.50), sil)
            p_b3[sil] = 0.0
            z9 = np.where(has_p[None, :], 0.45 * zp + 0.70 * zb, zb)
            p_v9 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(z9, occ, lam=0.45, pi_ref=0.50), sil)
            p_v9[sil] = 0.0
            gd = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
            z11 = fuse_noisy_or_np(zb, zp, has_p, gd, v11_params)
            p_v11 = acoustic_gated_temporal_v9(z11, sil)
            p_v11[sil] = 0.0

            preds_by_model["Perch 2.0 (3-view TTA)"].append(p_p2)
            preds_by_model["BirdNET+ V3.0 (3-view TTA)"].append(p_b3)
            preds_by_model["v9 Dual Lineal (3-view TTA)"].append(p_v9)
            preds_by_model["v11 Noisy-OR (3-view TTA)"].append(p_v11)

        site_reports[site] = {m: eval_from_y_matrices(preds_by_model[m], y_files, th=0.50) for m in models_order}
        print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'RecAP':>6s} {'Brier':>7s} {'Aus':>4s}")
        for m in models_order:
            v = site_reports[site][m]
            print(f"{m:28s} | {v['macro_ap_ge3']:6.4f} {v['ap_micro']:6.4f} {v['r_at_p75']:6.4f} {v['r_at_p80']:6.4f} | "
                  f"{v['win_f1']:6.4f} {v['rec_sp_ap']:6.4f} {v['brier']:7.5f} {v['absent_species_false']:4d}")

    print("\n================ RESUMEN GLOBAL 5 SITIOS RESERVADOS (TTA EQUIPARADA) ================")
    print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'RecAP':>6s} {'Brier':>7s} {'AusTot':>6s}")
    summary = {}
    for m in models_order:
        ms = [site_reports[s][m] for s in site_reports]
        summary[m] = {
            "mean_ap_ge3": round(float(np.mean([x["macro_ap_ge3"] for x in ms])), 4),
            "mean_ap_micro": round(float(np.mean([x["ap_micro"] for x in ms])), 4),
            "mean_r75": round(float(np.mean([x["r_at_p75"] for x in ms])), 4),
            "mean_r80": round(float(np.mean([x["r_at_p80"] for x in ms])), 4),
            "mean_winf1": round(float(np.mean([x["win_f1"] for x in ms])), 4),
            "mean_rec_ap": round(float(np.mean([x["rec_sp_ap"] for x in ms])), 4),
            "mean_brier": round(float(np.mean([x["brier"] for x in ms])), 5),
            "total_aus": int(sum(x["absent_species_false"] for x in ms)),
        }
        sm = summary[m]
        print(f"{m:28s} | {sm['mean_ap_ge3']:6.4f} {sm['mean_ap_micro']:6.4f} {sm['mean_r75']:6.4f} {sm['mean_r80']:6.4f} | "
              f"{sm['mean_winf1']:6.4f} {sm['mean_rec_ap']:6.4f} {sm['mean_brier']:7.5f} {sm['total_aus']:6d}")

    rep_path = train_out / f"report_v12_vs_baselines_{modo}.json"
    rep_path.write_text(json.dumps({"modo": modo, "source": "drive_cache", "sites": site_reports, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nReporte guardado en: {rep_path}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("save_root", type=Path)
    parser.add_argument("--modo", default="piloto")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate_cached_sites(args.save_root, modo=args.modo, device=args.device)


if __name__ == "__main__":
    main()
