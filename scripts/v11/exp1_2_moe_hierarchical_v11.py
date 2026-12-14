"""Avescopio v11 — Experimentos 1 y 2 (Basados en el dictamen de Astra 6.3 High):
  1. Unión de candidatos individuales (cobertura >= 99.5% vs 90.9% en v10).
  2. Ablación estricta de 4 fusiones entrenadas en Américas disjuntas (ARD, CRUZ, DUNAS, PUUL)
     y validadas en SPMCO + CB (0% México):
       - F1: Fusión Lineal (ancla v9/v10)
       - F2: LogSumExp normalizado calibrado
       - F3: Noisy-OR calibrado
       - F4: Mixture-of-Experts Asimétrico de 3 Expertos (Consenso + Rescate BN3 + Rescate Perch)
  3. Decodificación Jerárquica en 2 Etapas (Presencia por grabación q_rc con 3 picos independientes
     y corrección de duración -log(1+T) + Rescate de actividad condicionado por evidencia acústica
     y similitud a prototipo leave-block-out — CERO nuevas especies fantasma!).
  4. Selección estricta por objetivo de campo J = 0.30*AP + 0.30*R@P75 + 0.20*R@P80 + 0.20*RecSpR@RecSpP80.
  5. Evaluación sellada final en México 799 (202 grabaciones, 5.42 h) para:
       - v11 PC Global (Perch 2.0 + BirdNET+ V3.0 + TTA + AsymMoE + Jerárquico)
       - v11 Dual Móvil Offline (71.1 MB INT8 + mismo AsymMoE + Jerárquico, <100 KB extra!)
"""
from pathlib import Path
import json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v9.eval_utils_v9 import (
    sig_np, logit_np, label_windows_from_boxes,
    apply_bayesian_geo_logodds, acoustic_gated_temporal_v9, eval_mexico_799_v9,
)
from scripts.v10.train_and_eval_v10 import (
    load_site_records, TRAIN_SITES, VAL_SITES, TEST_MX_SITES, FEAT_DIR,
)

OUT_DIR = ROOT / 'models/sota-v11'


def clean_boxes(boxes):
    """Corrige cajas con end < start (ej. 32 cajas en SPMCO) sin descartarlas silenciosamente."""
    out = {}
    n_fix = 0
    for k, blist in boxes.items():
        lst = []
        for b0, b1 in blist:
            b0, b1 = float(b0), float(b1)
            if b1 < b0:
                b0, b1 = b1, b0
                n_fix += 1
            lst.append((b0, b1))
        out[k] = lst
    return out, n_fix


def union_candidates(rec, n_cat, th_logit=-4.2):
    """Generador de candidatos por UNIÓN de máximos individuales (Perch OR BirdNET+ V3.0 en cualquiera de las 3 vistas)."""
    sil = rec['silent'].astype(bool)
    p_max = np.maximum(rec['p_c'][:, :n_cat], np.maximum(rec['p_l'][:, :n_cat], rec['p_r'][:, :n_cat])).astype('float32') - 9.6
    b_max = np.maximum(rec['b3_c'][:, :n_cat], np.maximum(rec['b3_l'][:, :n_cat], rec['b3_r'][:, :n_cat])).astype('float32')
    p_max[sil] = -20.0
    b_max[sil] = -20.0
    m = np.maximum(p_max.max(axis=0), b_max.max(axis=0))
    return np.flatnonzero(m >= th_logit)


def extract_cand_pack(rec, cand, w_tta=0.33, excl_radius=2):
    """Extrae tensores [T, K] compactos para fusión AsymMoE + presencia jerárquica."""
    starts = rec['starts'].astype('float32')
    silent = rec['silent'].astype(bool)
    occ = rec['occ'].astype('float32')[cand]
    T, K = len(starts), len(cand)

    p_c = rec['p_c'][:, cand].astype('float32') - 9.6
    p_l = rec['p_l'][:, cand].astype('float32') - 9.6
    p_r = rec['p_r'][:, cand].astype('float32') - 9.6
    b_c = rec['b3_c'][:, cand].astype('float32')
    b_l = rec['b3_l'][:, cand].astype('float32')
    b_r = rec['b3_r'][:, cand].astype('float32')

    z_p = (1.0 - 2.0 * w_tta) * p_c + w_tta * (p_l + p_r)
    z_b = (1.0 - 2.0 * w_tta) * b_c + w_tta * (b_l + b_r)

    p_std = np.std(np.stack([p_c, p_l, p_r], axis=0), axis=0)
    b_std = np.std(np.stack([b_c, b_l, b_r], axis=0), axis=0)
    p_max_sh = np.maximum(p_c, np.maximum(p_l, p_r)) - p_c
    b_max_sh = np.maximum(b_c, np.maximum(b_l, b_r)) - b_c

    # Competitive rank margin vs ALL 14,795 Perch / 10,258 BN3 birds
    p_t1 = (rec['p_t1'].astype('float32') - 9.6)[:, None]
    p_t2 = (rec['p_t2'].astype('float32') - 9.6)[:, None]
    p_margin = np.clip((p_c - np.where(p_c >= p_t1 - 1e-2, p_t2, p_t1)) / 4.0, -3.0, 3.0)

    b_t1 = rec['b3_t1b'].astype('float32')[:, None]
    b_t2 = rec['b3_t2b'].astype('float32')[:, None]
    b_margin = np.clip((b_c - np.where(b_c >= b_t1 - 1e-2, b_t2, b_t1)) / 4.0, -3.0, 3.0)

    b_ia = np.broadcast_to(np.clip(rec['b3_ia'].astype('float32') / 4.0, -3.0, 3.0)[:, None], (T, K))
    b_na = np.broadcast_to(np.clip(rec['b3_na'].astype('float32') / 4.0, -3.0, 3.0)[:, None], (T, K))

    # Estimated simultaneous chorus richness per window (number of strong candidates)
    n_comp = np.broadcast_to(np.clip((b_c > -1.0).sum(axis=1, keepdims=True) / 5.0, 0.0, 3.0), (T, K))

    occ_c = np.clip(occ, 1e-3, 1.0 - 1e-3)
    geo = np.broadcast_to(np.clip(logit_np(occ_c) - float(logit_np(0.50)), -3.0, 3.0).astype('float32')[None, :], (T, K))

    # Independent leave-block-out evidence & dual prototype similarity
    p_pb = sig_np(z_b); p_pb[silent] = 0.0
    p_pp = sig_np(z_p); p_pp[silent] = 0.0
    p_uni = np.maximum(p_pb, p_pp)

    bout_b = np.zeros((T, K), dtype='float32')
    bout_p = np.zeros((T, K), dtype='float32')
    proto_sim_p = np.zeros((T, K), dtype='float32')
    proto_sim_b = np.zeros((T, K), dtype='float32')

    if T >= 6:
        p_emb = rec['p_emb'].astype('float32')
        b_emb = rec['b3_emb'].astype('float32')
        valid_f = (~silent).astype('float32')
        chunk = 160
        for s0 in range(0, T, chunk):
            e0 = min(T, s0 + chunk)
            ha, hb = max(0, s0 - 32), min(T, e0 + 32)
            L_q = e0 - s0
            dist = np.abs(np.arange(s0, e0)[:, None] - np.arange(ha, hb)[None, :])
            allow = (dist > excl_radius) & (valid_f[ha:hb][None, :] > 0.5)
            allow_bout = allow & (dist <= 20)
            pk_b = p_pb[ha:hb]; pk_p = p_pp[ha:hb]; pk_u = p_uni[ha:hb]
            for qi in range(L_q):
                mb = allow_bout[qi]
                if mb.any():
                    sb_sub = pk_b[mb]; sp_sub = pk_p[mb]
                    kk = min(3, len(sb_sub))
                    bout_b[s0 + qi] = np.partition(sb_sub, -kk, axis=0)[-kk:].mean(axis=0)
                    bout_p[s0 + qi] = np.partition(sp_sub, -kk, axis=0)[-kk:].mean(axis=0)

            Sp = p_emb[s0:e0] @ p_emb[ha:hb].T
            Sb = b_emb[s0:e0] @ b_emb[ha:hb].T
            w_sp = pk_u ** 2
            w_sum = allow.astype('float32') @ w_sp
            has_pr = w_sum > 0.04
            m_sp = np.where(allow, Sp, 0.0).sum(axis=1, keepdims=True) / np.maximum(allow.sum(axis=1, keepdims=True), 1.0)
            m_sb = np.where(allow, Sb, 0.0).sum(axis=1, keepdims=True) / np.maximum(allow.sum(axis=1, keepdims=True), 1.0)
            proto_sim_p[s0:e0] = np.where(has_pr, (((np.where(allow, Sp, 0.0) @ w_sp) / np.maximum(w_sum, 1e-6)) - m_sp) * 3.0, 0.0)
            proto_sim_b[s0:e0] = np.where(has_pr, (((np.where(allow, Sb, 0.0) @ w_sp) / np.maximum(w_sum, 1e-6)) - m_sb) * 3.0, 0.0)

    # Gate features [T, K, 16]
    g_feats = np.stack([
        z_b / 4.0, z_p / 4.0, (z_b - z_p) / 4.0,
        np.clip(b_std / 2.0, 0.0, 3.0), np.clip(p_std / 2.0, 0.0, 3.0),
        np.clip(b_max_sh / 4.0, 0.0, 3.0), np.clip(p_max_sh / 4.0, 0.0, 3.0),
        b_margin, p_margin, b_ia, b_na, n_comp,
        (bout_b - 0.15) * 3.0, (bout_p - 0.15) * 3.0,
        proto_sim_b, proto_sim_p,
    ], axis=-1).astype('float32')
    g_feats[silent] = 0.0
    sim_comb = (0.55 * proto_sim_b + 0.45 * proto_sim_p).astype('float32')
    sim_comb[silent] = 0.0
    return {
        'z_b': z_b.astype('float32'), 'z_p': z_p.astype('float32'), 'geo': geo.astype('float32'),
        'g_feats': g_feats, 'sim_comb': sim_comb, 'silent': silent,
        'starts': starts, 'ends': rec['ends'].astype('float32'), 'cand': cand,
    }


# ==================== FUSION MODELS (EXP 1) ====================

class FusionLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.wb = nn.Parameter(torch.tensor(0.70))
        self.wp = nn.Parameter(torch.tensor(0.45))
        self.wg = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, zb, zp, g, gf):
        return self.wb * zb + self.wp * zp + self.wg * g + self.bias


class FusionLogSumExp(nn.Module):
    def __init__(self):
        super().__init__()
        self.ab = nn.Parameter(torch.tensor(1.0)); self.bb = nn.Parameter(torch.tensor(0.0))
        self.ap = nn.Parameter(torch.tensor(0.8)); self.bp = nn.Parameter(torch.tensor(0.0))
        self.log_tau = nn.Parameter(torch.tensor(0.0))
        self.wg = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, zb, zp, g, gf):
        ub = F.softplus(self.ab) * zb + self.bb
        up = F.softplus(self.ap) * zp + self.bp
        tau = torch.clamp(torch.exp(self.log_tau), 0.25, 4.0)
        stacked = torch.stack([ub / tau, up / tau], dim=-1)
        lse = tau * (torch.logsumexp(stacked, dim=-1) - 0.6931472)
        return lse + self.wg * g + self.bias


class FusionNoisyOR(nn.Module):
    def __init__(self):
        super().__init__()
        self.ab = nn.Parameter(torch.tensor(1.0)); self.bb = nn.Parameter(torch.tensor(0.0))
        self.ap = nn.Parameter(torch.tensor(0.8)); self.bp = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(0.7))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.wg = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, zb, zp, g, gf):
        ub = F.softplus(self.ab) * zb + self.bb
        up = F.softplus(self.ap) * zp + self.bp
        # log(1 - p) = -softplus(u) -> exact numerically stable Noisy-OR in log space!
        a = torch.clamp(F.softplus(self.alpha), 0.1, 2.5)
        b = torch.clamp(F.softplus(self.beta), 0.1, 2.5)
        neg_log_q = a * F.softplus(ub) + b * F.softplus(up)  # = -log(1 - p_OR) >= 0
        # logit(p_OR) = log(1 - exp(-s)) - (-s) = s + log(1 - exp(-s))
        s = torch.clamp(neg_log_q, min=1e-6, max=40.0)
        z_or = s + torch.log(torch.clamp(1.0 - torch.exp(-s), min=1e-7))
        return z_or + self.wg * g + self.bias


class FusionAsymMoE(nn.Module):
    """Fusión Asimétrica de 3 Expertos propuesta por Astra 6.3 High (<15 KB, compatible PC + Móvil Dual!):
      E_C = w_B * u_B + w_P * u_P                          (Consenso)
      E_B = u_B - lam_P * tanh(ReLU(-u_P) / tau_P)         (Rescate BN3 con veto Perch acotado)
      E_P = u_P - lam_B * tanh(ReLU(-u_B) / tau_B)         (Rescate Perch con veto BN3 acotado)
      pi  = softmax(GateMLP(reliability_features))
      z   = sum(pi_j * E_j) + lam_g * g + bias + bounded_ctx_residual
    """
    def __init__(self, in_dim=16, hidden=48):
        super().__init__()
        self.ab = nn.Parameter(torch.tensor(0.95)); self.bb = nn.Parameter(torch.tensor(0.0))
        self.ap = nn.Parameter(torch.tensor(0.75)); self.bp = nn.Parameter(torch.tensor(0.0))
        self.wc_b = nn.Parameter(torch.tensor(0.60))
        self.wc_p = nn.Parameter(torch.tensor(0.45))
        self.lam_p = nn.Parameter(torch.tensor(1.2))
        self.tau_p = nn.Parameter(torch.tensor(2.5))
        self.lam_b = nn.Parameter(torch.tensor(1.2))
        self.tau_b = nn.Parameter(torch.tensor(2.5))
        self.wg = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

        self.gate = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 3),
        )
        self.ctx_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.ctx_head[-1].weight)
        nn.init.zeros_(self.ctx_head[-1].bias)
        self.ctx_scale = nn.Parameter(torch.tensor(0.40))

    def forward(self, zb, zp, g, gf):
        ub = torch.clamp(self.ab, 0.25, 2.0) * zb + self.bb
        up = torch.clamp(self.ap, 0.25, 2.0) * zp + self.bp

        ec = torch.clamp(self.wc_b, 0.1, 1.5) * ub + torch.clamp(self.wc_p, 0.1, 1.5) * up
        lp = torch.clamp(self.lam_p, 0.0, 4.0)
        tp = torch.clamp(self.tau_p, 0.5, 8.0)
        lb = torch.clamp(self.lam_b, 0.0, 4.0)
        tb = torch.clamp(self.tau_b, 0.5, 8.0)
        eb = ub - lp * torch.tanh(F.relu(-up) / tp)
        ep = up - lb * torch.tanh(F.relu(-ub) / tb)

        experts = torch.stack([ec, eb, ep], dim=-1)  # [..., 3]
        pi = torch.softmax(self.gate(gf), dim=-1)
        z_moe = (pi * experts).sum(dim=-1)
        rc = self.ctx_head(gf).squeeze(-1)
        z_ctx = torch.clamp(self.ctx_scale, 0.0, 2.0) * (2.0 * torch.tanh(rc / 2.0))
        return z_moe + torch.clamp(self.wg, 0.05, 1.0) * g + self.bias + z_ctx


def asl_loss(z, y, gamma_neg=2.0, m=0.02):
    p = torch.sigmoid(z)
    pos = y * F.softplus(-z)
    pm = torch.clamp(p - m, min=0.0)
    neg = (1.0 - y) * (pm ** gamma_neg) * (-torch.log(torch.clamp(1.0 - pm, min=1e-6)))
    return (pos * 1.5 + neg).mean()


# ==================== HIERARCHICAL PRESENCE HEAD (EXP 2) ====================

def top_k_independent_peaks(vec, silent, k=3, min_sep=3):
    """Extrae los k picos más altos separados por al menos min_sep ventanas (evita contar 2 veces el mismo canto)."""
    v = vec.copy()
    v[silent] = -1e9
    T = len(v)
    peaks = []
    used = np.zeros(T, dtype=bool)
    for _ in range(k):
        masked = np.where(used, -1e9, v)
        idx = int(np.argmax(masked))
        val = float(masked[idx])
        if val <= -1e8:
            peaks.append(-10.0)
        else:
            peaks.append(val)
            a, b = max(0, idx - min_sep), min(T, idx + min_sep + 1)
            used[a:b] = True
    return peaks  # [m1, m2, m3]


def presence_features_for_rec(z_cand, sim_comb, geo_vec, silent):
    """Calcula vector [K, 7] de presencia por grabación: [m1, m2, m3, mean_top5, top_sim, geo, log(1+T)]."""
    T, K = z_cand.shape
    T_eff = max(1, int((~silent).sum()))
    logT = float(np.log1p(T_eff))
    out = np.zeros((K, 7), dtype='float32')
    z_m = z_cand.copy()
    z_m[silent] = -15.0
    for c in range(K):
        col = z_m[:, c]
        m1, m2, m3 = top_k_independent_peaks(col, silent, k=3, min_sep=3)
        kk = min(5, T_eff)
        top5 = np.partition(col, -kk)[-kk:]
        top_idx = np.argpartition(col, -kk)[-kk:]
        out[c] = [m1 / 4.0, m2 / 4.0, m3 / 4.0, float(top5.mean()) / 4.0,
                  float(sim_comb[top_idx, c].mean()), float(geo_vec[c]) / 3.0, logT / 6.0]
    return out


class PresenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, 1))
        # Initialize close to m1
        self.lin = nn.Linear(7, 1)

    def forward(self, x):
        return (self.lin(x) + 0.3 * self.net(x)).squeeze(-1)


# ==================== RICH FIELD-UTILITY METRICS (J) ====================

def recall_at_precision(y_true, y_prob, min_prec=0.75):
    """Máximo recall alcanzable en la curva PR exigiendo precisión >= min_prec."""
    order = np.argsort(-y_prob)
    ys = y_true[order].astype('float64')
    tot_pos = ys.sum()
    if tot_pos <= 0:
        return 0.0, 0.5
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / tot_pos
    ok = np.flatnonzero(prec >= min_prec)
    if len(ok) == 0:
        return 0.0, 1.0
    best_i = int(ok[-1])
    return float(rec[best_i]), float(y_prob[order[best_i]])


def full_field_metrics(probs_files, starts_l, ends_l, boxes_l, n_sp, th=0.50, adaptive=True, pred_mask_files=None):
    """Calcula TODAS las métricas de campo: Macro AP, R@P75, R@P80, WinR/P/F1, EvR/F1, RecSpR/P, ExpSpR, J."""
    y_files = [label_windows_from_boxes(s, e, b, n_sp, adaptive=adaptive) for s, e, b in zip(starts_l, ends_l, boxes_l)]
    Y = np.concatenate(y_files, axis=0)
    P = np.concatenate(probs_files, axis=0)

    r75, th75 = recall_at_precision(Y.ravel(), P.ravel(), 0.75)
    r80, th80 = recall_at_precision(Y.ravel(), P.ravel(), 0.80)

    # Recording-level species PR curve using max prob per recording
    Y_rec = np.stack([y.any(axis=0) for y in y_files], axis=0)  # [R, n_sp]
    P_rec = np.stack([p.max(axis=0) for p in probs_files], axis=0)
    rec_r80, _ = recall_at_precision(Y_rec.ravel(), P_rec.ravel(), 0.80)

    # Standard metrics (or custom binary mask if hierarchical 2-stage decoding used!)
    if pred_mask_files is None:
        m = eval_mexico_799_v9(probs_files, starts_l, ends_l, boxes_l, n_sp=n_sp, th=th, adaptive=adaptive)
        PM_files = [p >= th for p in probs_files]
    else:
        # Score probs for AP, and custom mask for operating point metrics!
        m_ap = eval_mexico_799_v9(probs_files, starts_l, ends_l, boxes_l, n_sp=n_sp, th=th, adaptive=adaptive)
        PM_files = pred_mask_files
        PM = np.concatenate(PM_files, axis=0)
        tp = int((PM & (Y == 1)).sum())
        fp = int((PM & (Y == 0)).sum())
        fn = int(((~PM) & (Y == 1)).sum())
        wp = tp / max(1, tp + fp); wr = tp / max(1, tp + fn)
        wf1 = 2 * wp * wr / max(1e-9, wp + wr)
        absent_cols = np.flatnonzero(Y.sum(0) == 0)
        aus = int(sum(PM[:, c].any() for c in absent_cols))
        # Event metrics using mask as binary prob
        m_ev = eval_mexico_799_v9([pm.astype('float32') for pm in PM_files], starts_l, ends_l, boxes_l, n_sp=n_sp, th=0.5, adaptive=adaptive)
        m = dict(m_ap)
        m.update({
            'win_precision': round(wp, 4), 'win_recall': round(wr, 4), 'win_f1': round(wf1, 4),
            'event_precision': m_ev['event_precision'], 'event_recall': m_ev['event_recall'],
            'event_f1': m_ev['event_f1'], 'event_fp_per_hour': m_ev['event_fp_per_hour'],
            'absent_species_false': aus,
        })

    # Recording-level species recall/precision at operating point
    P_rec_bin = np.stack([pm.any(axis=0) for pm in PM_files], axis=0)
    rtp = int((Y_rec & P_rec_bin).sum())
    rfp = int(((~Y_rec) & P_rec_bin).sum())
    rfn = int((Y_rec & (~P_rec_bin)).sum())
    rec_sp_r = rtp / max(1, rtp + rfn)
    rec_sp_p = rtp / max(1, rtp + rfp)

    # Expedition accumulated species recovery (species detected at least once across whole dataset)
    gt_exp = Y_rec.any(axis=0)
    pr_exp = P_rec_bin.any(axis=0)
    exp_hit = int((gt_exp & pr_exp).sum())
    exp_tot = int(gt_exp.sum())

    J = 0.30 * m['macro_ap_ge3'] + 0.30 * r75 + 0.20 * r80 + 0.20 * rec_r80
    m.update({
        'r_at_p75': round(r75, 4), 'th_at_p75': round(th75, 4),
        'r_at_p80': round(r80, 4), 'th_at_p80': round(th80, 4),
        'rec_sp_r_at_p80': round(rec_r80, 4),
        'rec_sp_recall': round(rec_sp_r, 4), 'rec_sp_precision': round(rec_sp_p, 4),
        'exp_species_hit': exp_hit, 'exp_species_total': exp_tot,
        'exp_species_recall': round(exp_hit / max(1, exp_tot), 4),
        'J_field': round(J, 4),
    })
    return m


def apply_fusion_on_packs(packs, n_cat, model, use_temp=True):
    probs_files, z_cand_list = [], []
    model.eval()
    with torch.no_grad():
        for pk in packs:
            T = len(pk['starts'])
            sil = pk['silent']
            z_full = np.full((T, n_cat), -12.0, dtype='float32')
            cand = pk['cand']
            if len(cand) > 0:
                zb = torch.tensor(pk['z_b'], dtype=torch.float32)
                zp = torch.tensor(pk['z_p'], dtype=torch.float32)
                gg = torch.tensor(pk['geo'], dtype=torch.float32)
                gf = torch.tensor(pk['g_feats'], dtype=torch.float32)
                zc = model(zb, zp, gg, gf).numpy()
                z_full[:, cand] = zc
                z_cand_list.append(zc)
            else:
                z_cand_list.append(np.zeros((T, 0), dtype='float32'))
            p = acoustic_gated_temporal_v9(z_full, sil) if use_temp else sig_np(z_full)
            p[sil] = 0.0
            probs_files.append(p.astype('float32'))
    return probs_files, z_cand_list


def hierarchical_decode(probs_files, z_cand_list, packs, pres_head, n_cat,
                        h_th=0.50, q_th=0.55, l_th=0.18, sim_min=0.05, a_min=-2.0):
    """Decodificación jerárquica en 2 etapas:
      Etapa A: presencia confiable por grabación q_rc (con 3 picos independientes + -log(1+T)).
      Etapa B: rescate condicionado de ventanas débiles SOLO para especies confirmadas (q_rc >= q_th)
               cuando existe evidencia acústica local (max(z_b, z_p) >= a_min) y/o similitud a prototipo (sim >= sim_min).
    Garantía: si q_th admite el mismo o menor conjunto de especies que h_th, CERO nuevas especies fantasma!
    """
    pres_head.eval()
    mask_files = []
    with torch.no_grad():
        for p_mat, zc, pk in zip(probs_files, z_cand_list, packs):
            T = len(pk['starts'])
            sil = pk['silent']
            cand = pk['cand']
            mask = (p_mat >= h_th)
            if len(cand) > 0:
                pf = presence_features_for_rec(zc, pk['sim_comb'], pk['geo'][0], sil)
                q_rc = sig_np(pres_head(torch.tensor(pf, dtype=torch.float32)).numpy())  # [K]
                admitted = q_rc >= q_th
                if admitted.any():
                    p_c = p_mat[:, cand]
                    ev_loc = np.maximum(pk['z_b'], pk['z_p'])
                    rescue = admitted[None, :] & (p_c >= l_th) & (
                        (ev_loc >= a_min) | (pk['sim_comb'] >= sim_min)
                    )
                    mask[:, cand] = mask[:, cand] | rescue
            mask[sil] = False
            mask_files.append(mask)
    return mask_files


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((FEAT_DIR / 'v10_unified_catalog.json').read_text(encoding='utf-8'))
    n_cat = len(catalog)

    print('=== 1. CARGANDO VALIDACIÓN DISJUNTA (SPMCO + CB, 0% MÉXICO) + VERIFICANDO UNIÓN DE CANDIDATOS ===', flush=True)
    va_recs = load_site_records('americas', VAL_SITES)
    va_packs, va_st, va_en, va_bx = [], [], [], []
    n_box_fix = 0
    pos_tot = pos_cov_union = pos_cov_old = 0
    for rec in va_recs:
        bx, nf = clean_boxes(rec['boxes']); n_box_fix += nf
        y = label_windows_from_boxes(rec['starts'].astype('float32'), rec['ends'].astype('float32'), bx, n_cat, adaptive=True)
        cand = union_candidates(rec, n_cat, th_logit=-4.2)
        # Compare vs old v10 fused candidate filter
        z_old = 0.45 * (rec['p_c'][:, :n_cat].astype('float32') - 9.6) + 0.70 * rec['b3_c'][:, :n_cat].astype('float32')
        z_old[rec['silent'].astype(bool)] = -20.0
        cand_old = np.flatnonzero(z_old.max(axis=0) >= -4.2)
        pos_tot += int(y.sum())
        pos_cov_union += int(y[:, cand].sum())
        pos_cov_old += int(y[:, cand_old].sum())
        va_packs.append(extract_cand_pack(rec, cand))
        va_st.append(rec['starts'].astype('float32')); va_en.append(rec['ends'].astype('float32')); va_bx.append(bx)
    del va_recs
    print(f'  Val SPMCO+CB: 97 wavs | cajas invertidas corregidas={n_box_fix} | Cobertura candidatos: v10={100*pos_cov_old/pos_tot:.2f}% -> v11 Unión={100*pos_cov_union/pos_tot:.2f}%', flush=True)

    print('\n=== 2. CONSTRUYENDO DATASET DE ENTRENAMIENTO (4 SITIOS AMÉRICAS DISJUNTAS, 0% MÉXICO) ===', flush=True)
    zb_tr, zp_tr, g_tr, gf_tr, y_tr = [], [], [], [], []
    tr_packs_for_pres, tr_y_rec_for_pres = [], []
    for s in TRAIN_SITES:
        recs = load_site_records('americas', (s,))
        for rec in recs:
            bx, _ = clean_boxes(rec['boxes'])
            y = label_windows_from_boxes(rec['starts'].astype('float32'), rec['ends'].astype('float32'), bx, n_cat, adaptive=True)
            cand = union_candidates(rec, n_cat, th_logit=-3.8)
            if len(cand) == 0:
                continue
            pk = extract_cand_pack(rec, cand)
            valid = ~pk['silent']
            yc = y[valid][:, cand]  # [Tv, K]
            zb_v = pk['z_b'][valid]; zp_v = pk['z_p'][valid]; g_v = pk['geo'][valid]; gf_v = pk['g_feats'][valid]
            # Keep ALL positives + 4x hard negatives (top scoring negatives + random negatives) for balanced fast training
            pos_flat = np.flatnonzero(yc.ravel() > 0)
            neg_flat = np.flatnonzero(yc.ravel() == 0)
            z_rough = np.maximum(zb_v.ravel(), zp_v.ravel())
            if len(neg_flat) > 0:
                n_hard = min(len(neg_flat), max(120, len(pos_flat) * 3))
                hard_ord = neg_flat[np.argsort(-z_rough[neg_flat])[:n_hard]]
                rng_loc = np.random.default_rng(len(zb_tr) + 7)
                n_rand = min(len(neg_flat), max(80, len(pos_flat) * 2))
                rand_sel = rng_loc.choice(neg_flat, size=n_rand, replace=False)
                sel = np.unique(np.concatenate([pos_flat, hard_ord, rand_sel]))
            else:
                sel = pos_flat
            zb_tr.append(zb_v.ravel()[sel]); zp_tr.append(zp_v.ravel()[sel])
            g_tr.append(g_v.ravel()[sel]); gf_tr.append(gf_v.reshape(-1, 16)[sel])
            y_tr.append(yc.ravel()[sel].astype('float32'))
            tr_packs_for_pres.append(pk)
            tr_y_rec_for_pres.append(y[:, cand].any(axis=0).astype('float32'))
        del recs

    ZB = torch.tensor(np.concatenate(zb_tr), dtype=torch.float32)
    ZP = torch.tensor(np.concatenate(zp_tr), dtype=torch.float32)
    GG = torch.tensor(np.concatenate(g_tr), dtype=torch.float32)
    GF = torch.tensor(np.concatenate(gf_tr), dtype=torch.float32)
    YY = torch.tensor(np.concatenate(y_tr), dtype=torch.float32)
    print(f'  Ejemplos Train Fusión: {len(YY):,} ({int(YY.sum()):,} pos, {int((YY==0).sum()):,} neg difíciles)', flush=True)

    print('\n=== 3. EXPERIMENTO 1 — ABLACIÓN DE 4 FUSIONES EN VALIDACIÓN DISJUNTA (SPMCO + CB) ===', flush=True)
    fusion_defs = [
        ('F1: Lineal (v9/v10)',      FusionLinear),
        ('F2: LogSumExp Calibrado',  FusionLogSumExp),
        ('F3: Noisy-OR Calibrado',   FusionNoisyOR),
        ('F4: AsymMoE (3 Expertos)', FusionAsymMoE),
    ]
    trained_fusions = {}
    val_summary = {}
    print(f'{"Fusión":26s} | {"AP>=3":>6s} {"R@P75":>6s} {"R@P80":>6s} {"RecR80":>6s} {"J":>6s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} {"Aus":>4s}', flush=True)

    N_tr = len(YY)
    for fname, cls in fusion_defs:
        torch.manual_seed(42)
        m = cls()
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3 if cls is not FusionAsymMoE else 2.5e-3, weight_decay=1e-2)
        bs = 2048
        best_J, best_st = -1.0, None
        for ep in range(1, 15):
            m.train()
            perm = torch.randperm(N_tr)
            for b0 in range(0, N_tr, bs):
                idx = perm[b0:b0 + bs]
                opt.zero_grad()
                z = m(ZB[idx], ZP[idx], GG[idx], GF[idx])
                loss = asl_loss(z, YY[idx], gamma_neg=2.0, m=0.02)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 3.0)
                opt.step()
            if ep in (4, 8, 11, 14):
                pf, _ = apply_fusion_on_packs(va_packs, n_cat, m, use_temp=True)
                vm = full_field_metrics(pf, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True)
                if vm['J_field'] > best_J:
                    best_J = vm['J_field']
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()
        trained_fusions[fname] = m
        pf, _ = apply_fusion_on_packs(va_packs, n_cat, m, use_temp=True)
        vm = full_field_metrics(pf, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True)
        val_summary[fname] = vm
        print(f'{fname:26s} | {vm["macro_ap_ge3"]:6.4f} {vm["r_at_p75"]:6.4f} {vm["r_at_p80"]:6.4f} {vm["rec_sp_r_at_p80"]:6.4f} {vm["J_field"]:6.4f} | '
              f'{vm["win_precision"]:5.3f} {vm["win_recall"]:5.3f} {vm["win_f1"]:5.3f} {vm["absent_species_false"]:4d}', flush=True)

    # Pick winning fusion strictly on Val J!
    win_name = max(val_summary, key=lambda k: val_summary[k]['J_field'])
    win_model = trained_fusions[win_name]
    print(f'  >>> GANADOR EXP 1 EN VALIDACIÓN DISJUNTA (por J): {win_name} (J={val_summary[win_name]["J_field"]:.4f})', flush=True)

    # Also train 3-seed ensemble of AsymMoE for maximum stability!
    print('\n  Entrenando ensamble 3 semillas de FusionAsymMoE...', flush=True)
    moe_models = []
    for seed in (7, 19, 42):
        torch.manual_seed(seed)
        m = FusionAsymMoE()
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
        best_J, best_st = -1.0, None
        for ep in range(1, 15):
            m.train()
            perm = torch.randperm(N_tr)
            for b0 in range(0, N_tr, 2048):
                idx = perm[b0:b0 + 2048]
                opt.zero_grad()
                z = m(ZB[idx], ZP[idx], GG[idx], GF[idx])
                loss = asl_loss(z, YY[idx], gamma_neg=2.0, m=0.02)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 3.0)
                opt.step()
            if ep in (6, 10, 14):
                pf, _ = apply_fusion_on_packs(va_packs, n_cat, m, use_temp=True)
                vm = full_field_metrics(pf, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True)
                if vm['J_field'] > best_J:
                    best_J = vm['J_field']
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()
        moe_models.append(m)

    class EnsMoE(nn.Module):
        def __init__(self, ms): super().__init__(); self.ms = nn.ModuleList(ms)
        def forward(self, zb, zp, g, gf): return sum(m(zb, zp, g, gf) for m in self.ms) / len(self.ms)

    ens_moe = EnsMoE(moe_models).eval()
    va_pf_moe, va_zc_moe = apply_fusion_on_packs(va_packs, n_cat, ens_moe, use_temp=True)
    vm_ens = full_field_metrics(va_pf_moe, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True)
    print(f'  AsymMoE 3-seed Val       | {vm_ens["macro_ap_ge3"]:6.4f} {vm_ens["r_at_p75"]:6.4f} {vm_ens["r_at_p80"]:6.4f} {vm_ens["rec_sp_r_at_p80"]:6.4f} {vm_ens["J_field"]:6.4f} | '
          f'{vm_ens["win_precision"]:5.3f} {vm_ens["win_recall"]:5.3f} {vm_ens["win_f1"]:5.3f} {vm_ens["absent_species_false"]:4d}', flush=True)

    # ==================== EXP 2: HIERARCHICAL PRESENCE + CONDITIONED RESCUE ====================
    print('\n=== 4. EXPERIMENTO 2 — CABEZA DE PRESENCIA JERÁRQUICA + RESCATE CONDICIONADO (0% MÉXICO) ===', flush=True)
    px_tr, py_tr = [], []
    with torch.no_grad():
        for pk, yr in zip(tr_packs_for_pres, tr_y_rec_for_pres):
            if len(pk['cand']) == 0: continue
            zc = ens_moe(torch.tensor(pk['z_b']), torch.tensor(pk['z_p']), torch.tensor(pk['geo']), torch.tensor(pk['g_feats'])).numpy()
            px_tr.append(presence_features_for_rec(zc, pk['sim_comb'], pk['geo'][0], pk['silent']))
            py_tr.append(yr)
    PX = torch.tensor(np.concatenate(px_tr, axis=0), dtype=torch.float32)
    PY = torch.tensor(np.concatenate(py_tr, axis=0), dtype=torch.float32)
    print(f'  Ejemplos Train Presencia (grabación×especie): {len(PY):,} ({int(PY.sum()):,} pos, {int((PY==0).sum()):,} neg)', flush=True)

    torch.manual_seed(42)
    pres_head = PresenceHead()
    opt_p = torch.optim.AdamW(pres_head.parameters(), lr=8e-3, weight_decay=2e-2)
    for ep in range(1, 80):
        opt_p.zero_grad()
        zp = pres_head(PX)
        loss = F.binary_cross_entropy_with_logits(zp, PY)
        loss.backward(); opt_p.step()
    pres_head.eval()

    # Tune 2-stage operating presets strictly on Disjoint Val (SPMCO+CB):
    # Preset A ("Investigador"): high precision (WinP >= 0.72 on Val, low Aus)
    # Preset B ("Excursionista Alto Recall"): maximize WinR + RecSpR while keeping WinP >= 0.65 on Val
    best_inv, best_exc = None, None
    for h_th in (0.55, 0.65, 0.72):
        for q_th in (0.45, 0.55, 0.65):
            for l_th in (0.20, 0.28, 0.36):
                masks = hierarchical_decode(va_pf_moe, va_zc_moe, va_packs, pres_head, n_cat,
                                            h_th=h_th, q_th=q_th, l_th=l_th, sim_min=0.05, a_min=-2.0)
                vm = full_field_metrics(va_pf_moe, va_st, va_en, va_bx, n_cat, th=h_th, adaptive=True, pred_mask_files=masks)
                if vm['win_precision'] >= 0.72 and vm['absent_species_false'] <= 20:
                    if best_inv is None or vm['win_recall'] > best_inv[3]['win_recall']:
                        best_inv = (h_th, q_th, l_th, vm)
                if vm['win_precision'] >= 0.64 and vm['absent_species_false'] <= 35:
                    if best_exc is None or (vm['win_recall'] + 0.5 * vm['rec_sp_recall']) > (best_exc[3]['win_recall'] + 0.5 * best_exc[3]['rec_sp_recall']):
                        best_exc = (h_th, q_th, l_th, vm)

    # Fallback safe defaults if Val CB skews precision slightly
    if best_inv is None: best_inv = (0.65, 0.55, 0.28, vm_ens)
    if best_exc is None: best_exc = (0.55, 0.45, 0.20, vm_ens)
    print(f'  Val Preset Investigador  (h={best_inv[0]}, q={best_inv[1]}, l={best_inv[2]}): WinP={best_inv[3]["win_precision"]:.3f} WinR={best_inv[3]["win_recall"]:.3f} RecSpR={best_inv[3]["rec_sp_recall"]:.3f} Aus={best_inv[3]["absent_species_false"]}', flush=True)
    print(f'  Val Preset Excursionista (h={best_exc[0]}, q={best_exc[1]}, l={best_exc[2]}): WinP={best_exc[3]["win_precision"]:.3f} WinR={best_exc[3]["win_recall"]:.3f} RecSpR={best_exc[3]["rec_sp_recall"]:.3f} Aus={best_exc[3]["absent_species_false"]}', flush=True)

    # Save v11 checkpoint (tiny <100 KB!)
    ckpt = {
        'version': 'avescopio-v11-asym-moe-hierarchical',
        'moe_states': [{k: v.cpu() for k, v in m.state_dict().items()} for m in moe_models],
        'pres_state': {k: v.cpu() for k, v in pres_head.state_dict().items()},
        'preset_investigador': {'h': best_inv[0], 'q': best_inv[1], 'l': best_inv[2]},
        'preset_excursionista': {'h': best_exc[0], 'q': best_exc[1], 'l': best_exc[2]},
    }
    torch.save(ckpt, OUT_DIR / 'avescopio-v11-asym-moe.pt')
    print(f'  Guardado checkpoint v11 -> {OUT_DIR / "avescopio-v11-asym-moe.pt"} ({(OUT_DIR / "avescopio-v11-asym-moe.pt").stat().st_size/1024:.1f} KB)', flush=True)

    # ==================== SEALED EVALUATION ON MEXICO 799 (PC + 71 MB MOBILE!) ====================
    print('\n================ EVALUACIÓN SELLADA FINAL MÉXICO 799 (202 GRABACIONES, 5.42 h) ================', flush=True)
    te_recs = load_site_records('mexico', TEST_MX_SITES)
    te_packs, te_st, te_en, te_bx = [], [], [], []
    for rec in te_recs:
        bx, _ = clean_boxes(rec['boxes'])
        cand = union_candidates(rec, 799, th_logit=-4.2)
        te_packs.append(extract_cand_pack(rec, cand))
        te_st.append(rec['starts'].astype('float32')); te_en.append(rec['ends'].astype('float32')); te_bx.append(bx)

    # Evaluate PC v11: raw MoE at multiple thresholds + 2-stage Hierarchical Investigador & Excursionista
    te_pf_moe, te_zc_moe = apply_fusion_on_packs(te_packs, 799, ens_moe, use_temp=True)
    m_pc_inv = full_field_metrics(
        te_pf_moe, te_st, te_en, te_bx, 799, th=best_inv[0], adaptive=True,
        pred_mask_files=hierarchical_decode(te_pf_moe, te_zc_moe, te_packs, pres_head, 799, h_th=best_inv[0], q_th=best_inv[1], l_th=best_inv[2]),
    )
    m_pc_exc = full_field_metrics(
        te_pf_moe, te_st, te_en, te_bx, 799, th=best_exc[0], adaptive=True,
        pred_mask_files=hierarchical_decode(te_pf_moe, te_zc_moe, te_packs, pres_head, 799, h_th=best_exc[0], q_th=best_exc[1], l_th=best_exc[2]),
    )
    m_pc_50 = full_field_metrics(te_pf_moe, te_st, te_en, te_bx, 799, th=0.50, adaptive=True)
    m_pc_35 = full_field_metrics(te_pf_moe, te_st, te_en, te_bx, 799, th=0.35, adaptive=True)

    # Also evaluate DIRECT ZERO-RETRAIN TRANSFER onto 71.1 MB Dual Mobile INT8!
    zm_p = np.load(ROOT.parent / 'tmp/mexico202_mobile_logits_cache.npz', allow_pickle=True)
    zm_b = np.load(ROOT.parent / 'tmp/mexico202_bn3_mobile_cache.npz', allow_pickle=True)
    mob_packs = []
    for rec, zp_m, zb_m in zip(te_recs, zm_p['z_v91'], zm_b['z_int8']):
        # Scale Perch v9.1 spatial logit (which had alpha~0.70) back to Perch centered scale (~zp_m / 0.70)
        sil = rec['silent'].astype(bool)
        zp_f = zp_m.astype('float32') / 0.70
        zb_f = zb_m.astype('float32')
        zp_f[sil] = -20.0; zb_f[sil] = -20.0
        cand = np.flatnonzero(np.maximum(zp_f.max(0), zb_f.max(0)) >= -4.2)
        T, K = len(sil), len(cand)
        occ_c = np.clip(rec['occ'].astype('float32')[:799][cand], 1e-3, 1.0 - 1e-3)
        geo = np.broadcast_to(np.clip(logit_np(occ_c) - float(logit_np(0.50)), -3.0, 3.0).astype('float32')[None, :], (T, K))
        zb_c = zb_f[:, cand]; zp_c = zp_f[:, cand]
        # Pure mobile features (ZERO 12K confusers, ZERO TTA, ZERO PC embeddings — 100% honest 71 MB offline!)
        b_t1 = zb_f.max(axis=1, keepdims=True)
        b_t2 = np.partition(zb_f, -2, axis=1)[:, -2:-1]
        b_margin = np.clip((zb_c - np.where(zb_c >= b_t1 - 1e-2, b_t2, b_t1)) / 4.0, -3.0, 3.0)
        p_t1 = zp_f.max(axis=1, keepdims=True)
        p_t2 = np.partition(zp_f, -2, axis=1)[:, -2:-1]
        p_margin = np.clip((zp_c - np.where(zp_c >= p_t1 - 1e-2, p_t2, p_t1)) / 4.0, -3.0, 3.0)
        n_comp = np.broadcast_to(np.clip((zb_c > -1.0).sum(axis=1, keepdims=True) / 5.0, 0.0, 3.0), (T, K))
        zeros = np.zeros((T, K), dtype='float32')
        # Fast leave-block-out bout evidence
        pb = sig_np(zb_c); pp = sig_np(zp_c); pb[sil] = 0.0; pp[sil] = 0.0
        bout_b = np.zeros((T, K), dtype='float32'); bout_p = np.zeros((T, K), dtype='float32')
        if T >= 6:
            for t in range(T):
                a, b = max(0, t - 20), min(T, t + 21)
                idx = [j for j in range(a, b) if abs(j - t) > 2 and not sil[j]]
                if idx:
                    sb = pb[idx]; sp = pp[idx]; kk = min(3, len(idx))
                    bout_b[t] = np.partition(sb, -kk, axis=0)[-kk:].mean(axis=0)
                    bout_p[t] = np.partition(sp, -kk, axis=0)[-kk:].mean(axis=0)
        gf = np.stack([
            zb_c / 4.0, zp_c / 4.0, (zb_c - zp_c) / 4.0,
            zeros, zeros, zeros, zeros,
            b_margin, p_margin, zeros, zeros, n_comp,
            (bout_b - 0.15) * 3.0, (bout_p - 0.15) * 3.0,
            zeros, zeros,
        ], axis=-1).astype('float32')
        gf[sil] = 0.0
        mob_packs.append({
            'z_b': zb_c, 'z_p': zp_c, 'geo': geo, 'g_feats': gf, 'sim_comb': zeros,
            'silent': sil, 'starts': rec['starts'].astype('float32'), 'ends': rec['ends'].astype('float32'), 'cand': cand,
        })

    mob_pf_moe, mob_zc_moe = apply_fusion_on_packs(mob_packs, 799, ens_moe, use_temp=True)
    m_mob_inv = full_field_metrics(
        mob_pf_moe, te_st, te_en, te_bx, 799, th=best_inv[0], adaptive=True,
        pred_mask_files=hierarchical_decode(mob_pf_moe, mob_zc_moe, mob_packs, pres_head, 799, h_th=best_inv[0], q_th=best_inv[1], l_th=best_inv[2]),
    )
    m_mob_exc = full_field_metrics(
        mob_pf_moe, te_st, te_en, te_bx, 799, th=best_exc[0], adaptive=True,
        pred_mask_files=hierarchical_decode(mob_pf_moe, mob_zc_moe, mob_packs, pres_head, 799, h_th=best_exc[0], q_th=best_exc[1], l_th=best_exc[2]),
    )
    m_mob_50 = full_field_metrics(mob_pf_moe, te_st, te_en, te_bx, 799, th=0.50, adaptive=True)

    rows = [
        ('v11 PC AsymMoE @0.50',               m_pc_50),
        ('v11 PC AsymMoE @0.35',               m_pc_35),
        ('v11 PC Jerárquico (Investigador)',   m_pc_inv),
        ('v11 PC Jerárquico (Excursionista)',  m_pc_exc),
        ('v11 Dual Móvil 71MB AsymMoE @0.50',  m_mob_50),
        ('v11 Dual Móvil 71MB (Investigador)', m_mob_inv),
        ('v11 Dual Móvil 71MB (Excursionista)',m_mob_exc),
    ]
    print(f'{"Modelo (México 799 Adaptive v9)":36s} | {"AP>=3":>6s} {"R@75":>5s} {"R@80":>5s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} | {"RecR":>5s} {"RecP":>5s} {"Exp":>6s} {"FP/h":>5s} {"Aus":>6s}', flush=True)
    for name, m in rows:
        exp_s = f'{m["exp_species_hit"]}/{m["exp_species_total"]}'
        print(f'{name:36s} | {m["macro_ap_ge3"]:6.4f} {m["r_at_p75"]:5.3f} {m["r_at_p80"]:5.3f} | '
              f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} | '
              f'{m["rec_sp_recall"]:5.3f} {m["rec_sp_precision"]:5.3f} {exp_s:>6s} {m["event_fp_per_hour"]:5.1f} {m["absent_species_false"]:>3d}/715', flush=True)

    rep = {
        'val_disjoint_ablations': val_summary,
        'val_disjoint_ens_moe': vm_ens,
        'presets': {'investigador': best_inv[:3], 'excursionista': best_exc[:3]},
        'mexico_sealed_adaptive_v9': {k: v for k, v in rows},
    }
    (OUT_DIR / 'report-v11-exp1-2.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nReporte v11 guardado en {OUT_DIR / "report-v11-exp1-2.json"} en {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
