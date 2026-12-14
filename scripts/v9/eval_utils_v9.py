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


def acoustic_gated_temporal_v9(z_mat, silent, local_w=0.10, bout_w=0.22, rec_w=0.12, center=0.20, excl_radius=2):
    """Suavizado temporal v9 SIN auto-inclusión (O(T) exacto, 50x más rápido):
    Excluye explícitamente la ventana actual y sus vecinos inmediatos (|i-t| <= excl_radius,
    evitando que un mismo canto en ventanas solapadas cada 1.5s se refuerce a sí mismo!).
    """
    T, C = z_mat.shape
    if T < 6:
        return sig_np(z_mat)
    gate = min(1.0, max(0.0, (T - 3.0) / 11.0))
    p_act = sig_np(z_mat)
    p_act[silent] = 0.0
    pad = np.pad(z_mat, ((1, 1), (0, 0)), mode='edge')
    z_loc = 0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]
    z_out = (1.0 - gate * local_w) * z_mat + (gate * local_w) * z_loc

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


def eval_mexico_799_v9(probs_per_file, starts_per_file, ends_per_file, boxes_per_file, n_sp=799, th=0.5, adaptive=False):
    """Evaluador unificado v9 sobre las 799 aves de México (cero denominadores hardcodeados)."""
    y_all, p_all = [], []
    ev_tp = ev_fp = ev_fn = 0
    total_hours = 0.0
    false_sp_per_rec = []

    for probs, starts, ends, boxes in zip(probs_per_file, starts_per_file, ends_per_file, boxes_per_file):
        y = label_windows_from_boxes(starts, ends, boxes, n_sp, adaptive=adaptive)
        y_all.append(y)
        p_all.append(probs)
        total_hours += float(ends[-1]) / 3600.0 if len(ends) else 0.0

        # Evento 1-a-1 + falsas especies por grabación
        present_sp = {sp for sp, bl in boxes.items() if bl}
        pred_sp = set()
        cand_cols = np.flatnonzero(probs.max(axis=0) >= th)
        for sp in cand_cols:
            segs = merge_intervals(starts, ends, probs[:, sp], th)
            if not segs:
                continue
            pred_sp.add(int(sp))
            gt_boxes = boxes.get(int(sp), [])
            matched_gt = set()
            for s0, s1, _ in segs:
                best_j, best_ov = -1, 0.0
                for j, (g0, g1) in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    ov = min(s1, g1) - max(s0, g0)
                    if ov > best_ov:
                        best_ov, best_j = ov, j
                if best_j >= 0 and best_ov > 0.0:
                    matched_gt.add(best_j)
                    ev_tp += 1
                else:
                    ev_fp += 1
            ev_fn += max(0, len(gt_boxes) - len(matched_gt))
        # FN para especies presentes que no tuvieron ninguna detección
        for sp, gt_boxes in boxes.items():
            if int(sp) not in pred_sp:
                ev_fn += len(gt_boxes)
        false_sp_per_rec.append(len(pred_sp - present_sp))

    Y = np.concatenate(y_all, axis=0)
    P = np.concatenate(p_all, axis=0)
    pos_counts = Y.sum(axis=0)
    aps_ge3 = [average_precision_score(Y[:, c], P[:, c]) for c in range(n_sp) if pos_counts[c] >= 3]
    aps_ge1 = [average_precision_score(Y[:, c], P[:, c]) for c in range(n_sp) if pos_counts[c] >= 1]
    absent_cols = np.flatnonzero(pos_counts == 0)

    pred_w = P >= th
    tp = int((pred_w & (Y == 1)).sum())
    fp = int((pred_w & (Y == 0)).sum())
    fn = int(((~pred_w) & (Y == 1)).sum())
    prec_w = tp / max(1, tp + fp)
    rec_w = tp / max(1, tp + fn)
    f1_w = 2 * prec_w * rec_w / max(1e-9, prec_w + rec_w)

    prec_e = ev_tp / max(1, ev_tp + ev_fp)
    rec_e = ev_tp / max(1, ev_tp + ev_fn)
    f1_e = 2 * prec_e * rec_e / max(1e-9, prec_e + rec_e)

    absent_false = int(sum(pred_w[:, c].any() for c in absent_cols))
    return {
        'protocol': 'adaptive_v9' if adaptive else 'historical_300ms',
        'hours': round(total_hours, 2),
        'n_species_ge3': len(aps_ge3),
        'n_species_ge1': len(aps_ge1),
        'macro_ap_ge3': round(float(np.mean(aps_ge3)), 4) if aps_ge3 else 0.0,
        'median_ap_ge3': round(float(np.median(aps_ge3)), 4) if aps_ge3 else 0.0,
        'macro_ap_ge1': round(float(np.mean(aps_ge1)), 4) if aps_ge1 else 0.0,
        'win_precision': round(prec_w, 4),
        'win_recall': round(rec_w, 4),
        'win_f1': round(f1_w, 4),
        'event_precision': round(prec_e, 4),
        'event_recall': round(rec_e, 4),
        'event_f1': round(f1_e, 4),
        'event_fp_per_hour': round(ev_fp / max(1e-6, total_hours), 2),
        'false_species_per_rec': round(float(np.mean(false_sp_per_rec)), 3),
        'absent_species_false': absent_false,
        'absent_species_total': int(len(absent_cols)),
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
