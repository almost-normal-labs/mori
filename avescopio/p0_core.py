"""Mori P0 Core — Single source of truth for preprocessing, GeoModel 48-week aggregation,
non-overlapping temporal support, tie-safe calibration/ranking metrics, bipartite SED Event-F1,
and PyTorch/NumPy/JS exact numerical parity.

License: Apache-2.0 | Almost Normal Labs (mori. / avescopio)
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

PERCH_SR = 32000
SILENCE_RMS_THRESHOLD = 1e-4
SILENCE_MIN_SAMPLES = 16000
TTA_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
PERCH_TTA_EXCL_RADIUS = 4  # 4 * 1.5s = 6.0s center separation (zero overlap for 5s; >=4 for 6.5s)
STRICT_PERCH_TTA_EXCL_RADIUS = 5  # 5 * 1.5s = 7.5s > 6.5s exact non-overlapping support


def sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def logit_np(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def softplus_np(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0.0)
    return float(out) if np.ndim(x) == 0 else out.astype(np.float32)


def gelu_tanh_np(x: np.ndarray | float) -> np.ndarray | float:
    """Exact tanh-approximated GELU shared across PyTorch (approximate='tanh'), NumPy, and JS."""
    x_arr = np.asarray(x, dtype=np.float64)
    c = math.sqrt(2.0 / math.pi)
    out = 0.5 * x_arr * (1.0 + np.tanh(c * (x_arr + 0.044715 * (x_arr ** 3))))
    return float(out) if np.ndim(x) == 0 else out.astype(np.float32)


def geo_logodds_delta(occ: np.ndarray, pi_ref: float = 0.50, clip_val: float = 3.0) -> np.ndarray:
    occ_c = np.clip(np.asarray(occ, dtype=np.float32), 1e-3, 1.0 - 1e-3)
    ref = float(logit_np(pi_ref, eps=1e-3))
    return np.clip(logit_np(occ_c, eps=1e-3) - ref, -clip_val, clip_val).astype(np.float32)


def compute_silent_mask(
    wav: np.ndarray,
    starts: np.ndarray,
    ends: Optional[np.ndarray] = None,
    sr: int = PERCH_SR,
    window_sec: float = 3.0,
    rms_th: float = SILENCE_RMS_THRESHOLD,
    min_samples: int = SILENCE_MIN_SAMPLES,
) -> np.ndarray:
    """Unified silence detector shared between benchmark, training, and PC server."""
    n = len(wav)
    win_samples = int(round(window_sec * sr))
    silent = np.zeros(len(starts), dtype=bool)
    for i, s0 in enumerate(starts):
        a = int(round(float(s0) * sr))
        b = min(n, int(round(float(ends[i]) * sr))) if ends is not None else min(n, a + win_samples)
        seg = wav[a:b]
        if len(seg) < min_samples or float(np.sqrt(np.mean(seg * seg))) < rms_th:
            silent[i] = True
    return silent


def geo_annual_occurrence(
    sess_geo,
    geo_in: str,
    geo_out: str,
    lat: float,
    lon: float,
    agg: str = "max",
) -> np.ndarray:
    """Reference 48-week annual occurrence aggregation for Geomodel V3.0.5 (replaces week=-1)."""
    weeks = np.arange(1, 49, dtype=np.float32)
    pts = np.stack(
        [np.full(48, float(lat), dtype=np.float32), np.full(48, float(lon), dtype=np.float32), weeks],
        axis=1,
    )
    preds = sess_geo.run([geo_out], {geo_in: pts})[0]  # [48, N_geo]
    if agg == "mean":
        return preds.mean(axis=0).astype(np.float32)
    if agg == "p90":
        return np.quantile(preds, 0.90, axis=0).astype(np.float32)
    return preds.max(axis=0).astype(np.float32)


def geo_annual_occurrence_grid(
    sess_geo,
    geo_in: str,
    geo_out: str,
    lats: Sequence[float],
    lons: Sequence[float],
    batch_size: int = 256,
) -> np.ndarray:
    """Aggregates maximum occurrence across all (lat, lon) grid points and all 48 weeks."""
    weeks = np.arange(1, 49, dtype=np.float32)
    pts = np.array(
        [[float(la), float(lo), float(wk)] for la in lats for lo in lons for wk in weeks],
        dtype=np.float32,
    )
    max_occ: Optional[np.ndarray] = None
    for b0 in range(0, len(pts), batch_size):
        preds = sess_geo.run([geo_out], {geo_in: pts[b0 : b0 + batch_size]})[0]
        cur = preds.max(axis=0).astype(np.float32)
        max_occ = cur if max_occ is None else np.maximum(max_occ, cur)
    assert max_occ is not None
    return max_occ


def nonoverlapping_support_mask(
    starts_q: np.ndarray,
    ends_q: np.ndarray,
    starts_k: np.ndarray,
    ends_k: np.ndarray,
    valid_k: np.ndarray,
    pad_sec: float = 0.0,
) -> np.ndarray:
    """Boolean mask [L_q, L_k] True iff audio support intervals [s-pad, e+pad] do NOT intersect."""
    qs = np.asarray(starts_q, dtype=np.float32)[:, None] - pad_sec
    qe = np.asarray(ends_q, dtype=np.float32)[:, None] + pad_sec
    ks = np.asarray(starts_k, dtype=np.float32)[None, :] - pad_sec
    ke = np.asarray(ends_k, dtype=np.float32)[None, :] + pad_sec
    disjoint = (ke <= qs) | (ks >= qe)
    return disjoint & np.asarray(valid_k, dtype=bool)[None, :]


def top_k_independent_peaks_masked(
    col: np.ndarray,
    silent: np.ndarray,
    k: int = 3,
    min_sep: int = PERCH_TTA_EXCL_RADIUS,
    empty_fill: float = -10.0,
) -> List[float]:
    """Extracts up to k temporally independent peaks strictly over non-silent frames."""
    v = np.asarray(col, dtype=np.float32)
    sil = np.asarray(silent, dtype=bool)
    T = len(v)
    used = sil.copy()
    peaks: List[float] = []
    for _ in range(k):
        avail = np.flatnonzero(~used)
        if len(avail) == 0:
            peaks.append(empty_fill)
            continue
        best_pos = int(avail[int(np.argmax(v[avail]))])
        peaks.append(float(v[best_pos]))
        used[max(0, best_pos - min_sep) : min(T, best_pos + min_sep + 1)] = True
    return peaks


def top_k_mean_masked(col: np.ndarray, silent: np.ndarray, k: int = 5, empty_fill: float = -10.0) -> Tuple[float, np.ndarray]:
    """Mean of top-k strictly non-silent windows and their indices."""
    v = np.asarray(col, dtype=np.float32)
    valid_idx = np.flatnonzero(~np.asarray(silent, dtype=bool))
    if len(valid_idx) == 0:
        return empty_fill, np.zeros(0, dtype=np.int64)
    vals = v[valid_idx]
    kk = min(k, len(vals))
    part = np.argpartition(vals, -kk)[-kk:]
    top_idx = valid_idx[part]
    return float(vals[part].mean()), top_idx


def compute_lbo_prototype_sim(
    p_emb: Optional[np.ndarray],
    b_emb: Optional[np.ndarray],
    p_uni: np.ndarray,
    silent: np.ndarray,
    excl_radius: int = PERCH_TTA_EXCL_RADIUS,
    chunk: int = 160,
    halo: int = 32,
) -> np.ndarray:
    """Computes leave-block-out dual-embedding prototype similarity [T, K] without audio overlap.

    Returns 0.55 * sim_bn3 + 0.45 * sim_perch when both embeddings exist, single-model sim when
    only one is provided, or zeros when no embeddings are available (e.g. mobile logits-only mode).
    """
    T, K = p_uni.shape
    sim_comb = np.zeros((T, K), dtype=np.float32)
    if T < (excl_radius + 2) or K == 0 or (p_emb is None and b_emb is None):
        return sim_comb

    sil = np.asarray(silent, dtype=bool)
    valid_f = (~sil).astype(np.float32)
    p_act = np.where(sil[:, None], 0.0, np.asarray(p_uni, dtype=np.float32))

    def _l2_norm(e: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if e is None:
            return None
        e32 = np.asarray(e, dtype=np.float32)
        return e32 / np.maximum(np.linalg.norm(e32, axis=1, keepdims=True), 1e-8)

    pe = _l2_norm(p_emb)
    be = _l2_norm(b_emb)
    sim_p = np.zeros((T, K), dtype=np.float32)
    sim_b = np.zeros((T, K), dtype=np.float32)

    for s0 in range(0, T, chunk):
        e0 = min(T, s0 + chunk)
        ha, hb = max(0, s0 - halo), min(T, e0 + halo)
        dist = np.abs(np.arange(s0, e0)[:, None] - np.arange(ha, hb)[None, :])
        allow = (dist > excl_radius) & (valid_f[ha:hb][None, :] > 0.5)
        w_sp = p_act[ha:hb] ** 2  # [L_k, K]
        w_sum = allow.astype(np.float32) @ w_sp  # [L_q, K]
        has_pr = w_sum > 0.04
        allow_cnt = np.maximum(allow.sum(axis=1, keepdims=True).astype(np.float32), 1.0)

        if pe is not None:
            Sp = pe[s0:e0] @ pe[ha:hb].T
            Sp_a = np.where(allow, Sp, 0.0)
            m_sp = Sp_a.sum(axis=1, keepdims=True) / allow_cnt
            sim_p[s0:e0] = np.where(has_pr, ((Sp_a @ w_sp) / np.maximum(w_sum, 1e-6) - m_sp) * 3.0, 0.0)
        if be is not None:
            Sb = be[s0:e0] @ be[ha:hb].T
            Sb_a = np.where(allow, Sb, 0.0)
            m_sb = Sb_a.sum(axis=1, keepdims=True) / allow_cnt
            sim_b[s0:e0] = np.where(has_pr, ((Sb_a @ w_sp) / np.maximum(w_sum, 1e-6) - m_sb) * 3.0, 0.0)

    if pe is not None and be is not None:
        sim_comb = (0.55 * sim_b + 0.45 * sim_p).astype(np.float32)
    elif be is not None:
        sim_comb = sim_b
    else:
        sim_comb = sim_p
    sim_comb[sil] = 0.0
    return sim_comb


def fuse_noisy_or_np(
    z_bn3: np.ndarray,
    z_perch: np.ndarray,
    has_perch: np.ndarray,
    geo_delta: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Exact NumPy Calibrated Noisy-OR fusion matching PyTorch and JS (float64 intermediates -> float32)."""
    orp = params["noisy_or"]
    zb = np.asarray(z_bn3, dtype=np.float64)
    zp = np.asarray(z_perch, dtype=np.float64)
    gd = np.asarray(geo_delta, dtype=np.float64)
    _sp = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)
    ab = float(_sp(orp["ab"]))
    ap = float(_sp(orp["ap"]))
    a_or = float(np.clip(_sp(orp["alpha"]), 0.1, 2.5))
    b_or = float(np.clip(_sp(orp["beta"]), 0.1, 2.5))

    ub = ab * zb + float(orp["bb"])
    up = ap * zp + float(orp["bp"])
    s_or = np.clip(a_or * _sp(ub) + b_or * _sp(up), 1e-6, 40.0)
    z_or = s_or + np.log(np.clip(1.0 - np.exp(-s_or), 1e-7, 1.0)) + float(orp["wg"]) * gd[None, :] + float(orp["bias"])
    return np.where(has_perch[None, :], z_or, zb + float(orp["wg"]) * gd[None, :]).astype(np.float32)


def presence_features_masked(
    z_cand: np.ndarray,
    sim_comb: np.ndarray,
    geo_vec: np.ndarray,
    silent: np.ndarray,
    min_sep: int = PERCH_TTA_EXCL_RADIUS,
) -> np.ndarray:
    """Computes [K, 7] recording-presence features strictly over non-silent frames."""
    T, K = z_cand.shape
    sil = np.asarray(silent, dtype=bool)
    T_eff = max(1, int((~sil).sum()))
    logT = float(np.log1p(T_eff))
    out = np.zeros((K, 7), dtype=np.float32)
    for c in range(K):
        col = z_cand[:, c]
        m1, m2, m3 = top_k_independent_peaks_masked(col, sil, k=3, min_sep=min_sep)
        top5_mean, top_idx = top_k_mean_masked(col, sil, k=5)
        sim_top = float(sim_comb[top_idx, c].mean()) if len(top_idx) > 0 else 0.0
        out[c] = [m1 / 4.0, m2 / 4.0, m3 / 4.0, top5_mean / 4.0, sim_top, float(geo_vec[c]) / 3.0, logT / 6.0]
    return out


def eval_presence_head_np(x_pr: np.ndarray, params: dict) -> np.ndarray:
    """Exact NumPy PresenceHead evaluation matching JS (using gelu_tanh_np)."""
    pr_w = params["presence_head"]
    W_lin = np.asarray(pr_w["lin.weight"], dtype=np.float32)
    b_lin = np.asarray(pr_w["lin.bias"], dtype=np.float32)
    W0 = np.asarray(pr_w["net.0.weight"], dtype=np.float32)
    b0 = np.asarray(pr_w["net.0.bias"], dtype=np.float32)
    W2 = np.asarray(pr_w["net.2.weight"], dtype=np.float32)
    b2 = np.asarray(pr_w["net.2.bias"], dtype=np.float32)
    z_pr = (x_pr @ W_lin.T + b_lin) + 0.3 * (gelu_tanh_np(x_pr @ W0.T + b0) @ W2.T + b2)
    return sigmoid_np(z_pr[:, 0]).astype(np.float32)


def recall_at_precision_tiesafe(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_prec: float = 0.75,
) -> Tuple[float, float, float]:
    """Tie-safe R@P: groups identical scores before thresholding so every returned threshold
    is realizable (`precision(y_prob >= th) >= min_prec`).

    Returns (recall, threshold, realized_precision).
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    tot_pos = float(yt.sum())
    if tot_pos <= 0.0 or len(yt) == 0:
        return 0.0, 1.0, 0.0

    order = np.argsort(-yp, kind="mergesort")
    yp_s = yp[order]
    yt_s = yt[order]

    # End indices of each unique score block (guarantees we never split tied scores)
    change = np.flatnonzero(np.diff(yp_s) != 0)
    block_ends = np.concatenate([change, [len(yp_s) - 1]])

    tp_cum = np.cumsum(yt_s)[block_ends]
    n_cum = (block_ends + 1).astype(np.float64)
    prec = tp_cum / n_cum
    rec = tp_cum / tot_pos

    ok = np.flatnonzero(prec >= min_prec)
    if len(ok) == 0:
        return 0.0, 1.0, 0.0
    best_b = int(ok[-1])
    th = float(yp_s[block_ends[best_b]])
    return float(rec[best_b]), th, float(prec[best_b])


def operational_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=bool).ravel()
    pred = np.asarray(y_prob, dtype=np.float64).ravel() >= float(th)
    tp = int((pred & yt).sum())
    fp = int((pred & (~yt)).sum())
    fn = int(((~pred) & yt).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """Computes Brier score, NLL, adaptive 15-bin ECE, and high-confidence (p>0.1) ECE."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    if len(yt) == 0:
        return {"brier": 0.0, "nll": 0.0, "ece_adapt": 0.0, "ece_gt01": 0.0}

    brier = float(np.mean((yp - yt) ** 2))
    nll = float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))

    def _adaptive_ece(y_sub: np.ndarray, p_sub: np.ndarray) -> float:
        if len(y_sub) == 0:
            return 0.0
        order = np.argsort(p_sub)
        bins = np.array_split(order, min(n_bins, len(y_sub)))
        ece = 0.0
        n = float(len(y_sub))
        for b in bins:
            if len(b) == 0:
                continue
            ece += (len(b) / n) * abs(float(p_sub[b].mean()) - float(y_sub[b].mean()))
        return float(ece)

    ece_all = _adaptive_ece(yt, yp)
    hi = yp > 0.10
    ece_hi = _adaptive_ece(yt[hi], yp[hi]) if hi.any() else 0.0
    return {
        "brier": round(brier, 6),
        "nll": round(nll, 6),
        "ece_adapt": round(ece_all, 6),
        "ece_gt01": round(ece_hi, 6),
    }


def match_events_bipartite(
    pred_segs: Sequence[Tuple[float, float, float]],
    gt_boxes: Sequence[Tuple[float, float]],
    iou_min: float = 0.0,
    onset_tol: Optional[float] = None,
    offset_tol_min: Optional[float] = None,
    offset_tol_frac: float = 0.20,
) -> Tuple[int, int, int]:
    """Exact maximum-cardinality / maximum-IoU bipartite matching between predicted and GT intervals."""
    n_p, n_g = len(pred_segs), len(gt_boxes)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g

    BIG = 1e6
    cost = np.full((n_p, n_g), BIG, dtype=np.float64)
    for i, seg in enumerate(pred_segs):
        s0, s1 = float(seg[0]), float(seg[1])
        for j, (g0, g1) in enumerate(gt_boxes):
            g0, g1 = float(g0), float(g1)
            if g1 < g0:
                g0, g1 = g1, g0
            ov = min(s1, g1) - max(s0, g0)
            if ov <= 0.0:
                continue
            union = max(s1, g1) - min(s0, g0)
            iou = ov / max(1e-9, union)
            if iou < iou_min:
                continue
            if onset_tol is not None and abs(s0 - g0) > onset_tol:
                continue
            if offset_tol_min is not None:
                dur = max(1e-6, g1 - g0)
                if abs(s1 - g1) > max(offset_tol_min, offset_tol_frac * dur):
                    continue
            # Prefer valid match (negative cost) with higher IoU
            cost[i, j] = -1.0 - iou

    row_ind, col_ind = linear_sum_assignment(cost)
    tp = int(sum(1 for r, c in zip(row_ind, col_ind) if cost[r, c] < 0.0))
    return tp, n_p - tp, n_g - tp


def experimental_config_hash(payload: dict) -> str:
    """Deterministic SHA-256 fingerprint to invalidate stale cached benchmark results."""
    import json

    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
