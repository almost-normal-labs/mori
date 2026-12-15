"""Evaluador científico unificado de Avescopio v9:
  1. Soporta protocolo histórico congelado (overlap >= 0.30s) Y protocolo adaptativo v9
     (overlap >= min(0.30, 0.5 * dur)) para no descartar vocalizaciones breves <300 ms.
  2. Reporta Macro AP sobre ambos universos (>=3 positivos y >=1 positivo), Mediana AP,
     denominador dinámico exacto de especies ausentes, F1 de ventana, F1 de evento 1-a-1,
     FP/hora y falsas especies por grabación.
  3. Bootstrap pareado agrupado por grabación para medir significancia estadística de delta-AP.
  4. Suavizado temporal corregido SIN auto-inclusión de la ventana/evento actual.
  5. Prior geográfico log-odds bayesiano suave vs multiplicador binario histórico.
"""
import numpy as np
from sklearn.metrics import average_precision_score
from avescopio.p0_core import (
    PERCH_TTA_EXCL_RADIUS,
    match_events_bipartite,
    calibration_metrics,
)


def sig_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def logit_np(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def label_windows_from_boxes(starts, ends, boxes_by_sp, n_sp, adaptive=False):
    """Etiqueta ventanas [T, n_sp] a partir de cajas anotadas.
    adaptive=False -> protocolo histórico (overlap >= 0.30s).
    adaptive=True  -> protocolo v9 (overlap >= min(0.30, 0.5 * dur_box)).
    """
    T = len(starts)
    y = np.zeros((T, n_sp), dtype='uint8')
    for sp_i, blist in boxes_by_sp.items():
        if not (0 <= sp_i < n_sp):
            continue
        for b0, b1 in blist:
            dur = max(1e-3, float(b1) - float(b0))
            req = min(0.30, 0.5 * dur) if adaptive else 0.30
            ov = np.minimum(ends, b1) - np.maximum(starts, b0)
            hit = ov >= req
            if hit.any():
                y[hit, sp_i] = 1
    return y


def apply_bayesian_geo_logodds(z_mat, occ, lam=0.45, pi_ref=0.15, clip_val=3.0):
    """Prior geográfico log-odds bayesiano suave en espacio de logits:
    z_final = z_acustico + lam * clip(logit(occ) - logit(pi_ref), -clip_val, clip_val)
    """
    occ_c = np.clip(occ, 1e-3, 1.0 - 1e-3).astype('float32')
    delta = np.clip(logit_np(occ_c) - float(logit_np(pi_ref)), -clip_val, clip_val)
    return z_mat + float(lam) * delta[None, :]


def acoustic_gated_temporal_v9(
    z_mat,
    silent,
    local_w=0.10,
    bout_w=0.22,
    rec_w=0.12,
    center=0.20,
    excl_radius=PERCH_TTA_EXCL_RADIUS,
    use_local_mix=True,
):
    """Suavizado temporal v9 SIN auto-inclusión (O(T) exacto, 50x más rápido):
    Excluye explícitamente la ventana actual y sus vecinos con soporte solapado
    (|i-t| <= excl_radius; P0 default = 4 para salto 1.5s y soporte Perch 5s/TTA).
    Si use_local_mix=False, desactiva la mezcla contigua z_loc para aislamiento estricto.
    """
    T, C = z_mat.shape
    if T < 6:
        return sig_np(z_mat)
    gate = min(1.0, max(0.0, (T - 3.0) / 11.0))
    p_act = sig_np(z_mat)
    p_act[silent] = 0.0
    if use_local_mix and local_w > 0.0:
        pad = np.pad(z_mat, ((1, 1), (0, 0)), mode='edge')
        z_loc = 0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]
        z_out = (1.0 - gate * local_w) * z_mat + (gate * local_w) * z_loc
    else:
        z_out = z_mat.copy()

    # Top-(5 + 2*excl_radius + 1) global indices guarantee exact top-5 excluding [t-r..t+r] in O(1) per t!
    k_need = min(T, 5 + 2 * excl_radius + 1)
    cand_cols = np.flatnonzero(p_act.max(axis=0) >= 0.08)
    for c in cand_cols:
        col = p_act[:, c]
        # Exact top-k_need global sorted descending
        top_idx = np.argpartition(col, -k_need)[-k_need:]
        top_idx = top_idx[np.argsort(-col[top_idx])]
        top_vals = col[top_idx]

        bout_ev = np.zeros(T, dtype='float32')
        rec_ev = np.zeros(T, dtype='float32')
        for t in range(T):
            # Local bout (±20 excluding |i-t|<=excl_radius)
            a, b = max(0, t - 20), min(T, t + 21)
            l_end = max(a, t - excl_radius)
            r_start = min(b, t + excl_radius + 1)
            if l_end > a and r_start < b:
                sub = np.concatenate((col[a:l_end], col[r_start:b]))
            elif l_end > a:
                sub = col[a:l_end]
            elif r_start < b:
                sub = col[r_start:b]
            else:
                sub = None
            if sub is not None and len(sub) > 0:
                k = min(3, len(sub))
                bout_ev[t] = float(np.partition(sub, -k)[-k:].mean())
            # Exact global top-5 excluding |i-t|<=excl_radius
            s_val = 0.0
            cnt = 0
            for idx_g, v_g in zip(top_idx, top_vals):
                if abs(int(idx_g) - t) > excl_radius:
                    s_val += float(v_g)
                    cnt += 1
                    if cnt == 5:
                        break
            if cnt > 0:
                rec_ev[t] = s_val / cnt
        pos_gate = np.clip((col - 0.12) / 0.20, 0.0, 1.0)
        db = (bout_ev - center) * 4.0
        dr = (rec_ev - center) * 3.0
        dctx = bout_w * np.where(db > 0, db * pos_gate, db) + rec_w * np.where(dr > 0, dr * pos_gate, dr)
        z_out[:, c] = z_out[:, c] + gate * dctx
    return sig_np(z_out)


def merge_intervals(starts, ends, probs_col, th):
    segs = []
    cur = None
    for s, e, p in zip(starts, ends, probs_col):
        if p >= th:
            if cur is not None and s <= cur[1] + 0.01:
                cur[1] = max(cur[1], float(e))
                cur[2] = max(cur[2], float(p))
            else:
                cur = [float(s), float(e), float(p)]
                segs.append(cur)
    return segs


def eval_mexico_799_v9(probs_per_file, starts_per_file, ends_per_file, boxes_per_file, n_sp=799, th=0.5, adaptive=False, pred_mask_per_file=None):
    """Evaluador unificado v9/P0 (cero denominadores hardcodeados, emparejamiento bipartito exacto,
    presencia biológica separada del recorte adaptativo y soporte nativo para máscara jerárquica).
    """
    y_all, p_all, pm_all = [], [], []
    ev_tp = ev_fp = ev_fn = 0
    ev_tp_iou03 = ev_fp_iou03 = ev_fn_iou03 = 0
    ev_tp_short = ev_fp_short = ev_fn_short = 0
    total_hours = 0.0
    false_sp_per_rec = []
    bio_present_global = set()
    rec_pos_counts = np.zeros(n_sp, dtype=np.int64)

    for idx_f, (probs, starts, ends, boxes) in enumerate(zip(probs_per_file, starts_per_file, ends_per_file, boxes_per_file)):
        y = label_windows_from_boxes(starts, ends, boxes, n_sp, adaptive=adaptive)
        pm = (probs >= th) if pred_mask_per_file is None else np.asarray(pred_mask_per_file[idx_f], dtype=bool)
        y_all.append(y)
        p_all.append(probs)
        pm_all.append(pm)
        total_hours += float(ends[-1]) / 3600.0 if len(ends) else 0.0

        # Presencia biológica derivada de las cajas originales válidas (no de Y.sum(0)==0)
        present_sp = {int(sp) for sp, bl in boxes.items() if bl and 0 <= int(sp) < n_sp}
        bio_present_global.update(present_sp)
        for sp in present_sp:
            rec_pos_counts[sp] += 1

        pred_sp = set()
        cand_cols = np.flatnonzero(pm.any(axis=0))
        for sp in cand_cols:
            sp_i = int(sp)
            # Construye segmentos sobre la máscara activa (decodificador real)
            segs = merge_intervals(starts, ends, np.where(pm[:, sp_i], np.maximum(probs[:, sp_i], th), 0.0), th)
            if not segs:
                continue
            pred_sp.add(sp_i)
            gt_boxes = boxes.get(sp_i, [])
            tp_o, fp_o, fn_o = match_events_bipartite(segs, gt_boxes, iou_min=0.0)
            ev_tp += tp_o; ev_fp += fp_o; ev_fn += fn_o
            tp_3, fp_3, fn_3 = match_events_bipartite(segs, gt_boxes, iou_min=0.30)
            ev_tp_iou03 += tp_3; ev_fp_iou03 += fp_3; ev_fn_iou03 += fn_3
            short_gt = [b for b in gt_boxes if abs(float(b[1]) - float(b[0])) < 0.30]
            if short_gt:
                tp_s, _, fn_s = match_events_bipartite(segs, short_gt, iou_min=0.0, onset_tol=0.50)
                ev_tp_short += tp_s; ev_fn_short += fn_s
        for sp, gt_boxes in boxes.items():
            sp_i = int(sp)
            if sp_i not in pred_sp and 0 <= sp_i < n_sp:
                ev_fn += len(gt_boxes)
                ev_fn_iou03 += len(gt_boxes)
                ev_fn_short += sum(1 for b in gt_boxes if abs(float(b[1]) - float(b[0])) < 0.30)
        false_sp_per_rec.append(len(pred_sp - present_sp))

    Y = np.concatenate(y_all, axis=0)
    P = np.concatenate(p_all, axis=0)
    PM = np.concatenate(pm_all, axis=0)
    pos_counts = Y.sum(axis=0)
    aps_ge3 = [average_precision_score(Y[:, c], P[:, c]) for c in range(n_sp) if pos_counts[c] >= 3]
    aps_ge1 = [average_precision_score(Y[:, c], P[:, c]) for c in range(n_sp) if pos_counts[c] >= 1]
    aps_ge3_recs = [average_precision_score(Y[:, c], P[:, c]) for c in range(n_sp) if rec_pos_counts[c] >= 3 and pos_counts[c] >= 1]
    ap_micro = float(average_precision_score(Y.ravel(), P.ravel())) if Y.sum() > 0 else 0.0

    # Especies biológicamente ausentes (no confundidas con especies presentes cuyas cajas fueron cortadas)
    bio_absent_cols = np.array([c for c in range(n_sp) if c not in bio_present_global], dtype=np.int64)

    tp = int((PM & (Y == 1)).sum())
    fp = int((PM & (Y == 0)).sum())
    fn = int(((~PM) & (Y == 1)).sum())
    prec_w = tp / max(1, tp + fp)
    rec_w = tp / max(1, tp + fn)
    f1_w = 2 * prec_w * rec_w / max(1e-9, prec_w + rec_w)

    prec_e = ev_tp / max(1, ev_tp + ev_fp)
    rec_e = ev_tp / max(1, ev_tp + ev_fn)
    f1_e = 2 * prec_e * rec_e / max(1e-9, prec_e + rec_e)

    prec_e3 = ev_tp_iou03 / max(1, ev_tp_iou03 + ev_fp_iou03)
    rec_e3 = ev_tp_iou03 / max(1, ev_tp_iou03 + ev_fn_iou03)
    f1_e3 = 2 * prec_e3 * rec_e3 / max(1e-9, prec_e3 + rec_e3)
    rec_short = ev_tp_short / max(1, ev_tp_short + ev_fn_short) if (ev_tp_short + ev_fn_short) > 0 else 0.0

    absent_false = int(sum(PM[:, c].any() for c in bio_absent_cols))
    cal = calibration_metrics(Y, P)
    return {
        'protocol': 'adaptive_v9_p0' if adaptive else 'historical_300ms_p0',
        'hours': round(total_hours, 2),
        'n_species_bio_present': len(bio_present_global),
        'n_species_ge3': len(aps_ge3),
        'n_species_ge1': len(aps_ge1),
        'n_species_ge3_recs': len(aps_ge3_recs),
        'macro_ap_ge3': round(float(np.mean(aps_ge3)), 4) if aps_ge3 else 0.0,
        'median_ap_ge3': round(float(np.median(aps_ge3)), 4) if aps_ge3 else 0.0,
        'macro_ap_ge1': round(float(np.mean(aps_ge1)), 4) if aps_ge1 else 0.0,
        'macro_ap_ge3_recs': round(float(np.mean(aps_ge3_recs)), 4) if aps_ge3_recs else 0.0,
        'ap_micro': round(ap_micro, 4),
        'win_precision': round(prec_w, 4),
        'win_recall': round(rec_w, 4),
        'win_f1': round(f1_w, 4),
        'event_precision': round(prec_e, 4),
        'event_recall': round(rec_e, 4),
        'event_f1': round(f1_e, 4),
        'event_f1_iou03': round(f1_e3, 4),
        'short_event_recall_lt300ms': round(rec_short, 4),
        'event_fp_per_hour': round(ev_fp / max(1e-6, total_hours), 2),
        'false_species_per_rec': round(float(np.mean(false_sp_per_rec)), 3),
        'absent_species_false': absent_false,
        'absent_species_total': int(len(bio_absent_cols)),
        'brier': cal['brier'],
        'nll': cal['nll'],
        'ece_adapt': cal['ece_adapt'],
        'ece_gt01': cal['ece_gt01'],
    }


def paired_file_bootstrap_ap(probs_a_files, probs_b_files, y_files, n_boot=400, seed=42):
    """Bootstrap pareado agrupado por grabación para delta Macro AP (B - A) en especies con >=3 positivos."""
    rng = np.random.default_rng(seed)
    n_files = len(y_files)
    Y_full = np.concatenate(y_files, axis=0)
    active_cols = np.flatnonzero(Y_full.sum(axis=0) >= 3)
    # Pre-slice only active columns for speed!
    ya = [y[:, active_cols] for y in y_files]
    pa = [p[:, active_cols] for p in probs_a_files]
    pb = [p[:, active_cols] for p in probs_b_files]

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_files, size=n_files)
        Yb = np.concatenate([ya[i] for i in idx], axis=0)
        Pa = np.concatenate([pa[i] for i in idx], axis=0)
        Pb = np.concatenate([pb[i] for i in idx], axis=0)
        cols = np.flatnonzero(Yb.sum(axis=0) >= 1)
        if len(cols) == 0:
            continue
        ap_a = np.mean([average_precision_score(Yb[:, c], Pa[:, c]) for c in cols])
        ap_b = np.mean([average_precision_score(Yb[:, c], Pb[:, c]) for c in cols])
        diffs.append(float(ap_b - ap_a))
    arr = np.array(diffs)
    return {
        'delta_mean': round(float(arr.mean()), 4),
        'ci95_low': round(float(np.quantile(arr, 0.025)), 4),
        'ci95_high': round(float(np.quantile(arr, 0.975)), 4),
        'p_b_better': round(float((arr > 0).mean()), 4),
    }
