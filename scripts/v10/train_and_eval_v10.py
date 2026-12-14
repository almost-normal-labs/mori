"""Avescopio v10 — Entrenamiento Cero-Fuga (Américas Disjuntas) y Evaluación Sellada (México 799):
Combina 4 avances ortogonales 100% Apache 2.0 @ 32 kHz:
  1. Multi-Hop Dense TTA (BirdNET+ V3.0 cada 0.50 s + Perch 2.0 cada 0.75 s)
  2. Supresión de Confusores 12K/14.8K + Margen Competitivo exacto por ventana
  3. Propagación de Prototipos por Grabación Leave-Block-Out en espacio dual (Perch 1536-d + BN3 1280-d)
  4. Red Secuencial Agnóstica de Especie (AvescopioV10SeqNet: BiGRU bidireccional 2 capas + Conv1D dilatada,
     ~75K parámetros compartidos para TODAS las especies -> cero sobreajuste por especie!)

Protocolo estricto 0% fuga:
  - Train : 4 sitios WABAD NO-México (ARD Argentina, CRUZ Costa Rica, DUNAS Brasil, PUUL Hawái)
  - Val   : 2 sitios WABAD NO-México (SPMCO Colombia nube, CB Canadá boreal)
  - Test  : 4 sitios SELLADOS México (SBN, CRAT, QR, MAPIMI — 202 archivos, 5.42 h, 76/83 spp.)
            evaluado UNA SOLA VEZ al final con ablaciones paso a paso + bootstrap pareado por grabación!
"""
from pathlib import Path
import json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v9.eval_utils_v9 import (
    sig_np, logit_np, label_windows_from_boxes,
    apply_bayesian_geo_logodds, acoustic_gated_temporal_v9, eval_mexico_799_v9,
)

FEAT_DIR = ROOT.parent / 'tmp/v10_features'
OUT_DIR = ROOT / 'models/sota-v10'

TRAIN_SITES = ('ARD', 'CRUZ', 'DUNAS', 'PUUL')
VAL_SITES = ('SPMCO', 'CB')
TEST_MX_SITES = ('SBN', 'CRAT', 'QR', 'MAPIMI')


def load_site_records(tag, sites):
    recs = []
    for s in sites:
        p = FEAT_DIR / f'{tag}_{s}.npz'
        with np.load(p, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
        n = len(data['stem'])
        for i in range(n):
            recs.append({k: data[k][i] for k in data})
    return recs


def compute_recording_features_for_species(rec, cand_cols, w_p_tta=0.20, w_b3_tta=0.20, max_w=0.0, excl_radius=2):
    """Calcula el tensor secuencial [T, K, 18] para las K especies candidatas de una grabación.
    100% vectorizado, O(T) para archivos largos (CRAT 2h usa bloques locales de 128 ventanas!),
    y estrictamente leave-block-out (|j - t| > excl_radius) en contexto y prototipos!
    """
    starts = rec['starts'].astype('float32')
    silent = rec['silent'].astype(bool)
    occ = rec['occ'].astype('float32')[cand_cols]
    T = len(starts)
    K = len(cand_cols)

    p_c = rec['p_c'][:, cand_cols].astype('float32') - 9.6
    p_l = rec['p_l'][:, cand_cols].astype('float32') - 9.6
    p_r = rec['p_r'][:, cand_cols].astype('float32') - 9.6
    b3_c = rec['b3_c'][:, cand_cols].astype('float32')
    b3_l = rec['b3_l'][:, cand_cols].astype('float32')
    b3_r = rec['b3_r'][:, cand_cols].astype('float32')

    p_lr_mean = 0.5 * (p_l + p_r)
    p_max_sh = np.maximum(p_c, np.maximum(p_l, p_r))
    b3_lr_mean = 0.5 * (b3_l + b3_r)
    b3_max_sh = np.maximum(b3_c, np.maximum(b3_l, b3_r))

    p_tta = (1.0 - 2.0 * w_p_tta) * p_c + 2.0 * w_p_tta * p_lr_mean + max_w * (p_max_sh - p_c)
    b3_tta = (1.0 - 2.0 * w_b3_tta) * b3_c + 2.0 * w_b3_tta * b3_lr_mean + max_w * (b3_max_sh - b3_c)

    # Exact competitive rank margin (self vs strongest rival across ALL 14,795 Perch / 10,258 BN3 birds)
    p_t1 = (rec['p_t1'].astype('float32') - 9.6)[:, None]
    p_t2 = (rec['p_t2'].astype('float32') - 9.6)[:, None]
    p_rival = np.where(p_c >= p_t1 - 1e-2, p_t2, p_t1)
    p_margin = np.clip((p_c - p_rival) / 4.0, -3.0, 3.0)

    b3_t1b = rec['b3_t1b'].astype('float32')[:, None]
    b3_t2b = rec['b3_t2b'].astype('float32')[:, None]
    b3_rival = np.where(b3_c >= b3_t1b - 1e-2, b3_t2b, b3_t1b)
    b3_margin = np.clip((b3_c - b3_rival) / 4.0, -3.0, 3.0)

    b3_ia = np.broadcast_to(np.clip(rec['b3_ia'].astype('float32') / 4.0, -3.0, 3.0)[:, None], (T, K))
    b3_na = np.broadcast_to(np.clip(rec['b3_na'].astype('float32') / 4.0, -3.0, 3.0)[:, None], (T, K))

    occ_c = np.clip(occ, 1e-3, 1.0 - 1e-3)
    geo_delta = np.clip(logit_np(occ_c) - float(logit_np(0.50)), -3.0, 3.0).astype('float32')
    geo_b = np.broadcast_to(geo_delta[None, :], (T, K))

    # Base anchor probability for leave-block-out context & prototype weighting
    z_anchor = 0.45 * p_tta + 0.70 * b3_tta + 0.45 * geo_b
    p_act = sig_np(z_anchor)
    p_act[silent] = 0.0

    # --- Leave-block-out temporal context + dual-embedding prototype propagation ---
    bout_ev = np.zeros((T, K), dtype='float32')
    rec_ev = np.zeros((T, K), dtype='float32')
    proto_ev_p = np.zeros((T, K), dtype='float32')
    proto_ev_b3 = np.zeros((T, K), dtype='float32')
    proto_sim_p = np.zeros((T, K), dtype='float32')
    proto_sim_b3 = np.zeros((T, K), dtype='float32')

    if T >= 6:
        p_emb = rec['p_emb'].astype('float32')   # [T, 1536] L2-norm
        b3_emb = rec['b3_emb'].astype('float32') # [T, 1280] L2-norm
        valid_f = (~silent).astype('float32')

        # Process in local chunks of up to 160 windows (4 minutes) so 2-hour recordings stay O(T) & locally adapted!
        chunk = 160
        for s0 in range(0, T, chunk):
            e0 = min(T, s0 + chunk)
            # Context window includes ±32 halo windows for chunk boundaries
            ha = max(0, s0 - 32)
            hb = min(T, e0 + 32)
            L_q = e0 - s0
            L_k = hb - ha
            q_idx = np.arange(s0, e0)[:, None]
            k_idx = np.arange(ha, hb)[None, :]
            dist = np.abs(q_idx - k_idx)
            allow = (dist > excl_radius) & (valid_f[ha:hb][None, :] > 0.5)  # [L_q, L_k]
            allow_bout = allow & (dist <= 20)

            pk = p_act[ha:hb]  # [L_k, K]

            # 1. Bout top-3 and chunk top-5 (strictly excluding |t-j|<=2)
            for qi in range(L_q):
                mb = allow_bout[qi]
                if mb.any():
                    sub = pk[mb]
                    kk = min(3, len(sub))
                    bout_ev[s0 + qi] = np.partition(sub, -kk, axis=0)[-kk:].mean(axis=0)
                mr = allow[qi]
                if mr.any():
                    sub = pk[mr]
                    kk = min(5, len(sub))
                    rec_ev[s0 + qi] = np.partition(sub, -kk, axis=0)[-kk:].mean(axis=0)

            # 2. Dual-embedding attention neighbor propagation (Perch 1536-d & BN3 1280-d)
            Sp = p_emb[s0:e0] @ p_emb[ha:hb].T     # [L_q, L_k]
            Sb = b3_emb[s0:e0] @ b3_emb[ha:hb].T   # [L_q, L_k]

            Sp_m = np.where(allow, Sp / 0.12, -1e9)
            Sp_m = Sp_m - Sp_m.max(axis=1, keepdims=True)
            Wp = np.where(allow, np.exp(np.clip(Sp_m, -50, 0)), 0.0)
            Wp = Wp / np.maximum(Wp.sum(axis=1, keepdims=True), 1e-8)
            proto_ev_p[s0:e0] = Wp @ pk

            Sb_m = np.where(allow, Sb / 0.12, -1e9)
            Sb_m = Sb_m - Sb_m.max(axis=1, keepdims=True)
            Wb = np.where(allow, np.exp(np.clip(Sb_m, -50, 0)), 0.0)
            Wb = Wb / np.maximum(Wb.sum(axis=1, keepdims=True), 1e-8)
            proto_ev_b3[s0:e0] = Wb @ pk

            # 3. Leave-block-out species prototype cosine similarity (centered vs background mean cosine!)
            # Weight each window j by p_act[j, c]^2 -> mu_c(t) = sum_{allow} w[j, c] * e[j]
            # Notice: dot(e[t], sum_j w[j,c]*e[j]) == sum_j S[t,j] * w[j,c] !!
            # And norm(mu_c) ≈ sqrt(sum w^2) or exact using embeddings — using normalized S-weighted average is EXACT & O(L_q*L_k*K)!
            w_sp = pk ** 2  # [L_k, K]
            w_sum = allow.astype('float32') @ w_sp  # [L_q, K]
            has_proto = w_sum > 0.04  # requires meaningful evidence elsewhere in chunk
            mean_sp = np.where(allow, Sp, 0.0).sum(axis=1, keepdims=True) / np.maximum(allow.sum(axis=1, keepdims=True), 1.0)
            mean_sb = np.where(allow, Sb, 0.0).sum(axis=1, keepdims=True) / np.maximum(allow.sum(axis=1, keepdims=True), 1.0)
            sim_p = ((np.where(allow, Sp, 0.0) @ w_sp) / np.maximum(w_sum, 1e-6)) - mean_sp
            sim_b = ((np.where(allow, Sb, 0.0) @ w_sp) / np.maximum(w_sum, 1e-6)) - mean_sb
            proto_sim_p[s0:e0] = np.where(has_proto, sim_p * 3.0, 0.0)
            proto_sim_b3[s0:e0] = np.where(has_proto, sim_b * 3.0, 0.0)

    # Zero out silent frames
    feats = np.stack([
        p_c / 4.0,
        p_lr_mean / 4.0,
        (p_max_sh - p_c) / 4.0,
        b3_c / 4.0,
        b3_lr_mean / 4.0,
        (b3_max_sh - b3_c) / 4.0,
        (b3_tta - p_tta) / 4.0,
        p_margin,
        b3_margin,
        b3_ia,
        b3_na,
        geo_b / 3.0,
        (bout_ev - 0.15) * 3.0,
        (rec_ev - 0.15) * 3.0,
        (proto_ev_p - 0.15) * 3.0,
        (proto_ev_b3 - 0.15) * 3.0,
        proto_sim_p,
        proto_sim_b3,
    ], axis=-1).astype('float32')  # [T, K, 18]
    feats[silent] = 0.0

    # Anchor base logits [T, K] (exact v9.0 + TTA + GeoV3 Bayes)
    return feats, z_anchor.astype('float32'), p_tta, b3_tta, geo_b, proto_ev_p, proto_ev_b3, proto_sim_p, proto_sim_b3


class AvescopioV10SeqNet(nn.Module):
    """Red secuencial 100% agnóstica de especie (BiGRU bidireccional + Conv1D multi-escala + gate suave).
    Arranca exactamente en el ancla v9+TTA (residuo 0) con gradiente 100% activo garantizado!
    """
    def __init__(self, in_dim=18, hidden=64, dropout=0.25):
        super().__init__()
        self.w_p = nn.Parameter(torch.tensor(0.45))
        self.w_b3 = nn.Parameter(torch.tensor(0.70))
        self.w_geo = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.conv_d1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.conv_d3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=3, dilation=3)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.out_norm = nn.LayerNorm(hidden * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        # Residual gate initialized gently small (NOT zero-gradient!)
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x, p_tta, b3_tta, geo_b):
        # x: [B, T, 18]; p_tta, b3_tta, geo_b: [B, T]
        base = (torch.clamp(self.w_p, 0.15, 1.20) * p_tta
                + torch.clamp(self.w_b3, 0.20, 1.40) * b3_tta
                + torch.clamp(self.w_geo, 0.10, 0.90) * geo_b
                + self.bias)
        h = self.in_proj(self.in_norm(x))  # [B, T, H]
        ht = h.transpose(1, 2)
        hc = F.gelu(self.conv_d1(ht)) + F.gelu(self.conv_d3(ht))
        h = h + 0.5 * hc.transpose(1, 2)
        g, _ = self.gru(h)
        raw_delta = self.head(self.out_norm(g)).squeeze(-1)
        # Smooth bounded residual (ZERO dead-gradient bug!)
        delta = torch.clamp(self.res_scale, 0.0, 2.5) * (2.5 * torch.tanh(raw_delta / 2.5))
        return base + delta, delta


def verify_nonzero_gradient(model, device):
    model.train()
    x = torch.randn(4, 32, 18, device=device)
    p = torch.randn(4, 32, device=device)
    b = torch.randn(4, 32, device=device)
    g = torch.randn(4, 32, device=device)
    y = (torch.rand(4, 32, device=device) > 0.85).float()
    z, _ = model(x, p, b, g)
    loss = F.binary_cross_entropy_with_logits(z, y)
    loss.backward()
    gnorm = max(float(par.grad.abs().max()) for par in model.parameters() if par.grad is not None)
    model.zero_grad()
    assert gnorm > 1e-5, f'Dead gradient detected! max|grad|={gnorm}'
    print(f'  [UNIT TEST] Gradiente AvescopioV10SeqNet verificado OK: max|grad|={gnorm:.5f}', flush=True)


def build_training_sequences(recs, n_cat, max_neg_per_rec=18, adaptive=True, w_p_tta=0.20, w_b3_tta=0.20, max_w=0.0):
    """Construye secuencias reales de especies positivas + negativos difíciles de las grabaciones de Américas."""
    seqs = []
    for rec in recs:
        T = len(rec['starts'])
        if T < 6:
            continue
        y_full = label_windows_from_boxes(rec['starts'], rec['ends'], rec['boxes'], n_cat, adaptive=adaptive)
        pos_cols = np.flatnonzero(y_full.sum(0) >= 1)
        # Hard negatives: top scoring absent species in this recording
        z_rough = 0.45 * (rec['p_c'].astype('float32') - 9.6) + 0.70 * rec['b3_c'].astype('float32')
        z_rough[rec['silent'].astype(bool)] = -20.0
        mx = z_rough.max(axis=0)
        mx[pos_cols] = -1e9
        neg_cols = np.argsort(-mx)[:max_neg_per_rec]
        cand = np.concatenate([pos_cols, neg_cols])
        if len(cand) == 0:
            continue
        feats, _, p_tta, b3_tta, geo_b, *_ = compute_recording_features_for_species(
            rec, cand, w_p_tta=w_p_tta, w_b3_tta=w_b3_tta, max_w=max_w
        )
        sil = rec['silent'].astype(bool)
        for ci, c in enumerate(cand):
            # Slice long recordings into windows of max length 128 for GPU batching
            for s0 in range(0, T, 128):
                e0 = min(T, s0 + 128)
                if e0 - s0 < 6:
                    continue
                seqs.append({
                    'x': feats[s0:e0, ci],
                    'p': p_tta[s0:e0, ci],
                    'b': b3_tta[s0:e0, ci],
                    'g': geo_b[s0:e0, ci],
                    'y': y_full[s0:e0, c].astype('float32'),
                    'valid': (~sil[s0:e0]).astype('float32'),
                    'is_pos': bool(y_full[s0:e0, c].sum() > 0),
                })
    return seqs


def precompute_split_cache(recs, n_cat, w_p_tta=0.20, w_b3_tta=0.20, max_w=0.0):
    """Precalcula los tensores candidatos [T, K, 18] una sola vez para validación ultra-rápida."""
    items = []
    for rec in recs:
        starts = rec['starts'].astype('float32')
        ends = rec['ends'].astype('float32')
        silent = rec['silent'].astype(bool)
        occ = rec['occ'].astype('float32')[:n_cat]
        p_c = rec['p_c'][:, :n_cat].astype('float32') - 9.6
        p_l = rec['p_l'][:, :n_cat].astype('float32') - 9.6
        p_r = rec['p_r'][:, :n_cat].astype('float32') - 9.6
        b3_c = rec['b3_c'][:, :n_cat].astype('float32')
        b3_l = rec['b3_l'][:, :n_cat].astype('float32')
        b3_r = rec['b3_r'][:, :n_cat].astype('float32')
        p_max_sh = np.maximum(p_c, np.maximum(p_l, p_r))
        b3_max_sh = np.maximum(b3_c, np.maximum(b3_l, b3_r))
        p_tta = (1.0 - 2.0 * w_p_tta) * p_c + w_p_tta * (p_l + p_r) + max_w * (p_max_sh - p_c)
        b3_tta = (1.0 - 2.0 * w_b3_tta) * b3_c + w_b3_tta * (b3_l + b3_r) + max_w * (b3_max_sh - b3_c)
        z_all = apply_bayesian_geo_logodds(0.45 * p_tta + 0.70 * b3_tta, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        z_tmp = z_all.copy(); z_tmp[silent] = -20.0
        cand = np.flatnonzero(z_tmp.max(axis=0) >= -4.2)
        pack = compute_recording_features_for_species(rec, cand, w_p_tta=w_p_tta, w_b3_tta=w_b3_tta, max_w=max_w) if len(cand) > 0 else None
        items.append({'starts': starts, 'ends': ends, 'silent': silent, 'boxes': rec['boxes'], 'z_all': z_all, 'cand': cand, 'pack': pack})
    return items


def eval_from_cache(items, n_cat, models, device, use_seqnet=True, proto_w=0.0, sim_w=0.0, use_temp=True, adaptive=True, th=0.50):
    probs_files, starts_l, ends_l, boxes_l = [], [], [], []
    for it in items:
        starts_l.append(it['starts']); ends_l.append(it['ends']); boxes_l.append(it['boxes'])
        silent = it['silent']
        z_all = it['z_all'].copy()
        cand = it['cand']
        T = len(it['starts'])
        if len(cand) > 0 and it['pack'] is not None and (use_seqnet or proto_w > 0 or sim_w > 0):
            feats, _, pt_c, b3t_c, gb_c, pev_p, pev_b3, psim_p, psim_b3 = it['pack']
            if use_seqnet and models:
                z_seq = np.zeros((T, len(cand)), dtype='float32')
                with torch.no_grad():
                    for s0 in range(0, T, 256):
                        e0 = min(T, s0 + 256)
                        xt = torch.tensor(feats[s0:e0].transpose(1, 0, 2), dtype=torch.float32, device=device)
                        pt = torch.tensor(pt_c[s0:e0].T, dtype=torch.float32, device=device)
                        bt = torch.tensor(b3t_c[s0:e0].T, dtype=torch.float32, device=device)
                        gt = torch.tensor(gb_c[s0:e0].T, dtype=torch.float32, device=device)
                        out_m = sum(m(xt, pt, bt, gt)[0] for m in models) / len(models)
                        z_seq[s0:e0] = out_m.cpu().numpy().T
                z_all[:, cand] = z_seq
            else:
                p_cur = sig_np(z_all[:, cand])
                gate = np.clip((p_cur - 0.06) / 0.18, 0.0, 1.0)
                d_proto = proto_w * (((0.45 * pev_p + 0.55 * pev_b3) - 0.15) * 4.0)
                d_sim = sim_w * (0.45 * psim_p + 0.55 * psim_b3)
                z_all[:, cand] = z_all[:, cand] + np.where(d_proto > 0, d_proto * gate, d_proto) + np.where(d_sim > 0, d_sim * gate, d_sim * 0.5)
        p = acoustic_gated_temporal_v9(z_all, silent) if use_temp else sig_np(z_all)
        p[silent] = 0.0
        probs_files.append(p.astype('float32'))
    m = eval_mexico_799_v9(probs_files, starts_l, ends_l, boxes_l, n_sp=n_cat, th=th, adaptive=adaptive)
    return m, probs_files


def eval_split_with_models(recs, n_cat, models, device, use_seqnet=True,
                           w_p_tta=0.20, w_b3_tta=0.20, max_w=0.0,
                           proto_w=0.0, sim_w=0.0, use_temp=True,
                           adaptive=True, th=0.50):
    items = precompute_split_cache(recs, n_cat, w_p_tta=w_p_tta, w_b3_tta=w_b3_tta, max_w=max_w)
    return eval_from_cache(items, n_cat, models, device, use_seqnet=use_seqnet, proto_w=proto_w, sim_w=sim_w, use_temp=use_temp, adaptive=adaptive, th=th)


def train_v10_seqnet(train_seqs, val_cache, n_cat, device, seeds=(7, 19, 42), epochs=22):
    pos_idx = [i for i, s in enumerate(train_seqs) if s['is_pos']]
    neg_idx = [i for i, s in enumerate(train_seqs) if not s['is_pos']]
    print(f'  Secuencias Train (Américas disjuntas): {len(train_seqs):,} ({len(pos_idx):,} pos, {len(neg_idx):,} hard-neg)', flush=True)

    def collate(idxs):
        Tmax = max(len(train_seqs[i]['y']) for i in idxs)
        B = len(idxs)
        x = np.zeros((B, Tmax, 18), dtype='float32')
        p = np.zeros((B, Tmax), dtype='float32')
        b = np.zeros((B, Tmax), dtype='float32')
        g = np.zeros((B, Tmax), dtype='float32')
        y = np.zeros((B, Tmax), dtype='float32')
        v = np.zeros((B, Tmax), dtype='float32')
        for j, i in enumerate(idxs):
            s = train_seqs[i]
            L = len(s['y'])
            x[j, :L] = s['x']; p[j, :L] = s['p']; b[j, :L] = s['b']; g[j, :L] = s['g']
            y[j, :L] = s['y']; v[j, :L] = s['valid']
        return tuple(torch.tensor(a, device=device) for a in (x, p, b, g, y, v))

    def ranking_focal_loss(z, y, v, delta):
        # 1. Masked BCE + mild focal weighting on hard negatives
        prob = torch.sigmoid(z)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
        pt = torch.where(y > 0.5, prob, 1.0 - prob)
        focal = ((1.0 - pt) ** 1.5) * bce
        pos_w = torch.where(y > 0.5, 2.0, 1.0)
        l_bce = (focal * pos_w * v).sum() / torch.clamp(v.sum(), min=1.0)

        # 2. Pairwise ranking loss (directly maximizes Average Precision!)
        zf = z[v > 0.5]
        yf = y[v > 0.5]
        z_pos = zf[yf > 0.5]
        z_neg = zf[yf <= 0.5]
        if len(z_pos) > 0 and len(z_neg) > 0:
            # Sample up to 256 pos x 512 neg pairs
            if len(z_pos) > 256:
                z_pos = z_pos[torch.randperm(len(z_pos), device=z.device)[:256]]
            if len(z_neg) > 512:
                z_neg = z_neg[torch.randperm(len(z_neg), device=z.device)[:512]]
            diff = z_pos[:, None] - z_neg[None, :]
            l_rank = F.softplus(-diff + 0.5).mean()
        else:
            l_rank = torch.tensor(0.0, device=z.device)

        l_reg = 0.02 * (delta ** 2 * v).sum() / torch.clamp(v.sum(), min=1.0)
        return l_bce + 0.35 * l_rank + l_reg

    models = []
    for seed in seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = AvescopioV10SeqNet().to(device)
        if seed == seeds[0]:
            verify_nonzero_gradient(m, device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

        best_val = -1.0
        best_st = None
        for ep in range(1, epochs + 1):
            m.train()
            for _ in range(90):
                opt.zero_grad()
                b_pos = rng.choice(pos_idx, size=24, replace=True)
                b_neg = rng.choice(neg_idx, size=40, replace=True)
                xb, pb, bb, gb, yb, vb = collate(np.concatenate([b_pos, b_neg]))
                zb, db = m(xb, pb, bb, gb)
                loss = ranking_focal_loss(zb, yb, vb, db)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 3.0)
                opt.step()
            sched.step()
            if ep in (1, 4, 8, 12, 16, 19, epochs):
                m.eval()
                vm, _ = eval_from_cache(val_cache, n_cat, [m], device, use_seqnet=True, use_temp=False, adaptive=True)
                score = vm['macro_ap_ge3']
                if score > best_val:
                    best_val = score
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                print(f'    [v10-SeqNet Seed {seed}] Ep {ep:2d}/{epochs} | Val Disjunta AP={score:.4f} WinF1={vm["win_f1"]:.3f} (best={best_val:.4f}) | res_scale={float(m.res_scale):.3f}', flush=True)
        m.load_state_dict(best_st); m.eval()
        models.append(m)
    return models


def fast_paired_bootstrap(pa_files, pb_files, y_files, n_boot=400, seed=2026):
    Y_full = np.concatenate(y_files, axis=0)
    act = np.flatnonzero(Y_full.sum(0) >= 3)
    ya = [y[:, act].astype('float32') for y in y_files]
    pa = [p[:, act].astype('float32') for p in pa_files]
    pb = [p[:, act].astype('float32') for p in pb_files]

    def b_ap(Y, P):
        valid = Y.sum(0) >= 1
        Yv, Pv = Y[:, valid], P[:, valid]
        order = np.argsort(-Pv, axis=0)
        Ys = np.take_along_axis(Yv, order, axis=0)
        tp = np.cumsum(Ys, axis=0)
        ranks = np.arange(1, len(Ys) + 1, dtype='float32')[:, None]
        return float(((tp / ranks * Ys).sum(0) / Ys.sum(0)).mean())

    rng = np.random.default_rng(seed)
    N = len(ya)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        Yb = np.concatenate([ya[i] for i in idx], 0)
        Pa = np.concatenate([pa[i] for i in idx], 0)
        Pb = np.concatenate([pb[i] for i in idx], 0)
        diffs.append(b_ap(Yb, Pb) - b_ap(Yb, Pa))
    arr = np.array(diffs)
    return {
        'delta_mean': round(float(arr.mean()), 4),
        'ci95_low': round(float(np.quantile(arr, 0.025)), 4),
        'ci95_high': round(float(np.quantile(arr, 0.975)), 4),
        'p_b_better': round(float((arr > 0).mean()), 4),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((FEAT_DIR / 'v10_unified_catalog.json').read_text(encoding='utf-8'))
    n_cat = len(catalog)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'=== AVESCOPIO v10 — ENTRENAMIENTO CERO-FUGA Y EVALUACIÓN SELLADA ({device}) ===', flush=True)

    va_recs = load_site_records('americas', VAL_SITES)
    print(f'  Val Disjunta cargada: {len(va_recs)} wavs en {time.time()-t0:.1f}s', flush=True)

    # --- STEP A: Tune analytic TTA & Proto weights strictly on DISJOINT VALIDATION (SPMCO + CB) ---
    print('\n=== FASE 1: ABLACIÓN EN VALIDACIÓN DISJUNTA (SPMCO Colombia + CB Canadá, 0% México) ===', flush=True)
    v_base, _ = eval_split_with_models(va_recs, n_cat, None, device, use_seqnet=False, w_p_tta=0.0, w_b3_tta=0.0, use_temp=True, adaptive=True)
    print(f'  [Val] v9.0 Base (sin TTA) + TempV9       | Adap AP={v_base["macro_ap_ge3"]:.4f} WinF1={v_base["win_f1"]:.3f} Aus={v_base["absent_species_false"]}', flush=True)

    best_tta = (0.0, 0.0, 0.0)
    best_tta_ap = v_base['macro_ap_ge3']
    for wp, wb, mw in [(0.15, 0.15, 0.0), (0.20, 0.20, 0.0), (0.25, 0.25, 0.0),
                       (0.30, 0.30, 0.0), (0.33, 0.33, 0.0), (0.25, 0.25, 0.15), (0.20, 0.20, 0.20)]:
        vm, _ = eval_split_with_models(va_recs, n_cat, None, device, use_seqnet=False, w_p_tta=wp, w_b3_tta=wb, max_w=mw, use_temp=True, adaptive=True)
        print(f'  [Val] Dense TTA (wp={wp:.2f}, wb={wb:.2f}, mw={mw:.2f}) + T | Adap AP={vm["macro_ap_ge3"]:.4f} WinF1={vm["win_f1"]:.3f} Aus={vm["absent_species_false"]}', flush=True)
        if vm['macro_ap_ge3'] > best_tta_ap:
            best_tta_ap = vm['macro_ap_ge3']; best_tta = (wp, wb, mw)

    wp_best, wb_best, mw_best = best_tta
    print(f'  >>> Mejor TTA en Val Disjunta: wp={wp_best:.2f}, wb={wb_best:.2f}, mw={mw_best:.2f} (AP={best_tta_ap:.4f})', flush=True)

    val_cache = precompute_split_cache(va_recs, n_cat, w_p_tta=wp_best, w_b3_tta=wb_best, max_w=mw_best)

    best_proto = (0.0, 0.0)
    best_proto_ap = best_tta_ap
    for pw, sw in [(0.15, 0.0), (0.25, 0.0), (0.15, 0.25), (0.25, 0.35), (0.35, 0.45)]:
        vm, _ = eval_from_cache(val_cache, n_cat, None, device, use_seqnet=False, proto_w=pw, sim_w=sw, use_temp=True, adaptive=True)
        print(f'  [Val] TTA + Proto(pw={pw:.2f}, sw={sw:.2f})+T | Adap AP={vm["macro_ap_ge3"]:.4f} WinF1={vm["win_f1"]:.3f} Aus={vm["absent_species_false"]}', flush=True)
        if vm['macro_ap_ge3'] > best_proto_ap:
            best_proto_ap = vm['macro_ap_ge3']; best_proto = (pw, sw)
    pw_best, sw_best = best_proto
    print(f'  >>> Mejor ProtoAnalítico en Val Disjunta: pw={pw_best:.2f}, sw={sw_best:.2f} (AP={best_proto_ap:.4f})', flush=True)

    # --- STEP B: Train 3-seed Species-Agnostic BiGRU AvescopioV10SeqNet strictly on Disjoint Americas ---
    print('\n=== FASE 2: ENTRENAMIENTO v10-SeqNet (3 semillas, 100% Américas Disjuntas) ===', flush=True)
    tr_seqs = []
    for s in TRAIN_SITES:
        site_recs = load_site_records('americas', (s,))
        tr_seqs.extend(build_training_sequences(site_recs, n_cat, max_neg_per_rec=18, adaptive=True, w_p_tta=wp_best, w_b3_tta=wb_best, max_w=mw_best))
        del site_recs
    v10_models = train_v10_seqnet(tr_seqs, val_cache, n_cat, device, seeds=(7, 19, 42), epochs=18)

    # Check v10-SeqNet + TempV9 vs without TempV9 on Val Disjunta
    v_seq_raw, _ = eval_from_cache(val_cache, n_cat, v10_models, device, use_seqnet=True, use_temp=False, adaptive=True)
    v_seq_t, _ = eval_from_cache(val_cache, n_cat, v10_models, device, use_seqnet=True, use_temp=True, adaptive=True)
    print(f'  [Val] v10-SeqNet (3 seeds) sin TempV9    | Adap AP={v_seq_raw["macro_ap_ge3"]:.4f} WinF1={v_seq_raw["win_f1"]:.3f} Aus={v_seq_raw["absent_species_false"]}', flush=True)
    print(f'  [Val] v10-SeqNet (3 seeds) + TempV9      | Adap AP={v_seq_t["macro_ap_ge3"]:.4f} WinF1={v_seq_t["win_f1"]:.3f} Aus={v_seq_t["absent_species_false"]}', flush=True)
    del tr_seqs, va_recs, val_cache

    # Save v10-SeqNet checkpoint
    ckpt_path = OUT_DIR / 'avescopio-v10-seqnet-apache.pt'
    torch.save({
        'version': 'avescopio-v10-seqnet-apache',
        'w_p_tta': wp_best, 'w_b3_tta': wb_best, 'max_w': mw_best,
        'proto_w': pw_best, 'sim_w': sw_best,
        'states': [{k: v.cpu() for k, v in m.state_dict().items()} for m in v10_models],
    }, ckpt_path)
    print(f'  Guardado checkpoint v10-SeqNet -> {ckpt_path}', flush=True)

    # --- STEP C: ONE-SHOT SEALED EVALUATION ON MEXICO 799 (202 RECORDINGS, 5.42 h, 76/83 SPP.) ---
    print('\n================ EVALUACIÓN SELLADA FINAL — MÉXICO 799 (202 ARCHIVOS, 5.42 h) ================', flush=True)
    te_recs = load_site_records('mexico', TEST_MX_SITES)
    print(f'  Test México Sellado cargado: {len(te_recs)} wavs', flush=True)
    te_base_cache = precompute_split_cache(te_recs, 799, w_p_tta=0.0, w_b3_tta=0.0, max_w=0.0)
    te_tta_cache = precompute_split_cache(te_recs, 799, w_p_tta=wp_best, w_b3_tta=wb_best, max_w=mw_best)
    eval_cfgs = [
        ('v9.0 Dual Apache PC (Baseline)',        te_base_cache, dict(models=None,       use_seqnet=False, proto_w=0.0,     sim_w=0.0,     use_temp=True)),
        ('v10-A: + Dense Multi-Hop TTA',          te_tta_cache,  dict(models=None,       use_seqnet=False, proto_w=0.0,     sim_w=0.0,     use_temp=True)),
        ('v10-B: + TTA + Dual-Emb ProtoAttn',     te_tta_cache,  dict(models=None,       use_seqnet=False, proto_w=pw_best, sim_w=sw_best, use_temp=True)),
        ('v10-C: + v10-SeqNet BiGRU (sin TempV9)',te_tta_cache,  dict(models=v10_models, use_seqnet=True,  proto_w=0.0,     sim_w=0.0,     use_temp=False)),
        ('v10-D: + v10-SeqNet BiGRU + TempV9',    te_tta_cache,  dict(models=v10_models, use_seqnet=True,  proto_w=0.0,     sim_w=0.0,     use_temp=True)),
    ]

    report = {
        'val_disjoint_best_tta': {'w_p': wp_best, 'w_b3': wb_best, 'max_w': mw_best, 'val_ap': best_tta_ap},
        'val_disjoint_best_proto': {'proto_w': pw_best, 'sim_w': sw_best, 'val_ap': best_proto_ap},
        'val_disjoint_seqnet': {'raw': v_seq_raw, 'plus_temp': v_seq_t},
        'historical_300ms': {},
        'adaptive_v9': {},
        'bootstrap_vs_v9_0': {},
    }
    prob_store = {}
    for proto_name, adap in [('historical_300ms', False), ('adaptive_v9', True)]:
        print(f'\n--- {proto_name.upper()} ---', flush=True)
        print(f'{"Modelo":40s} | {"AP>=3":>6s} {"Med":>5s} {"AP>=1":>6s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} {"EvF1":>5s} {"FP/h":>5s} {"Aus":>7s}', flush=True)
        for name, cache_obj, kw in eval_cfgs:
            if name not in prob_store:
                m, pf = eval_from_cache(cache_obj, 799, device=device, adaptive=adap, **kw)
                prob_store[name] = pf
            else:
                m = eval_mexico_799_v9(prob_store[name], [r['starts'].astype('float32') for r in te_recs],
                                       [r['ends'].astype('float32') for r in te_recs],
                                       [r['boxes'] for r in te_recs], n_sp=799, th=0.50, adaptive=adap)
            report[proto_name][name] = m
            aus = f"{m['absent_species_false']}/{m['absent_species_total']}"
            print(f'{name:40s} | {m["macro_ap_ge3"]:6.4f} {m["median_ap_ge3"]:5.3f} {m["macro_ap_ge1"]:6.4f} | '
                  f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} {m["event_f1"]:5.3f} {m["event_fp_per_hour"]:5.1f} {aus:>7s}', flush=True)

    # Also evaluate 50/50 blend of (v10-B Analytic + v10-D SeqNet)!
    pf_blend = [0.5 * a + 0.5 * b for a, b in zip(prob_store['v10-B: + TTA + Dual-Emb ProtoAttn'], prob_store['v10-D: + v10-SeqNet BiGRU + TempV9'])]
    prob_store['v10-SUPER: Blend (ProtoAttn + SeqNet)'] = pf_blend
    for proto_name, adap in [('historical_300ms', False), ('adaptive_v9', True)]:
        m = eval_mexico_799_v9(pf_blend, [r['starts'].astype('float32') for r in te_recs],
                               [r['ends'].astype('float32') for r in te_recs],
                               [r['boxes'] for r in te_recs], n_sp=799, th=0.50, adaptive=adap)
        report[proto_name]['v10-SUPER: Blend (ProtoAttn + SeqNet)'] = m
        aus = f"{m['absent_species_false']}/{m['absent_species_total']}"
        print(f'[{proto_name:16s}] v10-SUPER Blend       | {m["macro_ap_ge3"]:6.4f} {m["median_ap_ge3"]:5.3f} {m["macro_ap_ge1"]:6.4f} | '
              f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} {m["event_f1"]:5.3f} {m["event_fp_per_hour"]:5.1f} {aus:>7s}', flush=True)

    # Paired file bootstrap vs v9.0 (adaptive protocol, 300 draws)
    print('\n=== BOOTSTRAP PAREADO POR GRABACIÓN VS v9.0 (n=300, Adaptive v9, 76 spp.) ===', flush=True)
    y_adap = [label_windows_from_boxes(r['starts'].astype('float32'), r['ends'].astype('float32'), r['boxes'], 799, adaptive=True) for r in te_recs]
    ref = prob_store['v9.0 Dual Apache PC (Baseline)']
    for cand in [
        'v10-A: + Dense Multi-Hop TTA',
        'v10-B: + TTA + Dual-Emb ProtoAttn',
        'v10-C: + v10-SeqNet BiGRU (sin TempV9)',
        'v10-D: + v10-SeqNet BiGRU + TempV9',
        'v10-SUPER: Blend (ProtoAttn + SeqNet)',
    ]:
        b = fast_paired_bootstrap(ref, prob_store[cand], y_adap, n_boot=300, seed=2026)
        report['bootstrap_vs_v9_0'][cand] = b
        print(f'  {cand:40s} | Δ={b["delta_mean"]:+.4f} CI95=[{b["ci95_low"]:+.4f}, {b["ci95_high"]:+.4f}] P(>0)={b["p_b_better"]:.3f}', flush=True)

    rep_path = OUT_DIR / 'report-mexico-799-v10.json'
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nReporte v10 guardado en {rep_path} en {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
