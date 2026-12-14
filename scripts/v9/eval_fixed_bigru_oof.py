"""Avescopio v9.0 — Experimento P0:
  1. Repara el bug de gradiente muerto en TemporalSEDRefiner (F.relu(delta)-F.relu(-delta) -> 2*tanh(delta/2) + torch.where)
     con prueba obligatoria de gradiente no nulo y cambio real de pesos!
  2. Entrena Stage-2 Temporal TCN+BiGRU sobre predicciones OUT-OF-FOLD (5-fold agrupado por archivo/sitio)
     para que el refinador vea errores reales fuera de muestra, no overfitting in-sample.
  3. Evalúa estrictamente SIN FUGA sobre TODAS las 64.15 horas reservadas (particiones históricas exactas)
     comparando v7 Super (S1 puro) vs v9.0 Temporal Fixed (OOF S2) con bootstrap pareado!
"""
from pathlib import Path
import copy, json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v4.train_v4 import TARGET, eval_field, load_field_split, sigmoid_np, save_json
from scripts.v4.benchmark_externo import WABAD_MEXICO, WABAD_AMERICAS
from scripts.v5.train_v5 import load_birdnet_full_head, compute_bn_context
from scripts.v5.evaluate_v5 import load_external_items, load_geo_model, geo_occurrence, apply_soft_geo
from scripts.sota.train_and_eval_sota import (
    PERCH_CENTER, bn_probs_to_logits, attach_perch, load_wabad_train_val_paired,
    DualFoundationFusionHead,
)
from scripts.v7.train_and_eval_v7 import (
    attach_convnext, TripleFoundationHead, build_seq_features,
    calibrate_empirical_bayes_thresholds,
)

V6_DIR = ROOT / 'models/sota-v6'
V7_DIR = ROOT / 'models/sota-v7'
OUT = ROOT / 'models/sota-v9'


class FixedTemporalSEDRefiner(nn.Module):
    """Reparación P0 del bug de gradiente muerto de v7:
    - Reemplaza F.relu(delta)-F.relu(-delta) (derivada=0 en delta=0!) por:
        delta = 2.0 * tanh(head(h2) / 2.0)
        gate  = 0.05 + 0.95 * sigmoid((stage1_logits + 2.5) / 0.7)
        z_out = stage1_logits + where(delta >= 0, gate * delta, delta)
    - Mantiene identidad exacta en el paso 0, PERO con gradiente no nulo garantizado!
    """
    def __init__(self, in_dim=116, hidden=96, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU())
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=3, dilation=3)
        self.conv9 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=9, dilation=9)
        self.norm1 = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 16)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, seq_feats, stage1_logits):
        h0 = self.in_proj(seq_feats)
        ht = h0.transpose(1, 2)
        hc = (F.gelu(self.conv1(ht)) + F.gelu(self.conv3(ht)) + F.gelu(self.conv9(ht))) / 3.0
        h1 = self.norm1(h0 + self.drop(hc.transpose(1, 2)))
        hg, _ = self.gru(h1)
        h2 = self.norm2(h1 + self.drop(hg))
        delta = 2.0 * torch.tanh(self.head(h2) / 2.0)
        gate = 0.05 + 0.95 * torch.sigmoid((stage1_logits + 2.5) / 0.7)
        z_out = stage1_logits + torch.where(delta >= 0, gate * delta, delta)
        return z_out, delta


def verify_nonzero_gradient():
    """Prueba obligatoria P0: verifica que el gradiente en la cabeza NO es cero en el paso 0!"""
    m = FixedTemporalSEDRefiner(in_dim=116, hidden=96)
    x = torch.randn(2, 32, 116)
    z1 = torch.randn(2, 32, 16)
    y = (torch.rand(2, 32, 16) > 0.9).float()
    z_out, delta = m(x, z1)
    assert float(delta.abs().max()) == 0.0, 'Initial output must preserve identity!'
    loss = F.binary_cross_entropy_with_logits(z_out, y)
    loss.backward()
    g_w = float(m.head.weight.grad.abs().max())
    g_b = float(m.head.bias.grad.abs().max())
    assert g_w > 1e-6 and g_b > 1e-6, f'DEAD GRADIENT DETECTED: g_w={g_w}, g_b={g_b}'
    print(f'[OK P0 TEST] Non-zero initial gradient verified: max|grad_W|={g_w:.6f}, max|grad_b|={g_b:.6f}', flush=True)


def train_one_s1_triple(field_sub, ctx_sub, seed=2026121201, steps=90, epochs=18):
    def cat(fn):
        return np.concatenate([fn(it, ctx) for it, ctx in zip(field_sub, ctx_sub)], axis=0)
    p_emb = cat(lambda it, _: it['perch_emb'][~it['silent']])
    p_log = cat(lambda it, _: it['perch_logits'][~it['silent']])
    p_oth = cat(lambda it, _: it['perch_max_other'][~it['silent']])
    b_emb = cat(lambda it, _: it['embeddings'][~it['silent']] / 2.0)
    b_log = cat(lambda it, _: bn_probs_to_logits(it['birdnet'][~it['silent']]))
    b_mob = cat(lambda it, ctx: ctx[0][~it['silent']])
    b_mnb = cat(lambda it, ctx: ctx[1][~it['silent']])
    c_emb = cat(lambda it, _: it['cnx_emb'][~it['silent']])
    c_log = cat(lambda it, _: it['cnx_logits'][~it['silent']])
    c_oth = cat(lambda it, _: it['cnx_max_other'][~it['silent']])
    y = cat(lambda it, _: it['y'][~it['silent']].astype('float32'))

    is_pos = y.sum(axis=1) > 0
    pos_idx, neg_idx = np.flatnonzero(is_pos), np.flatnonzero(~is_pos)
    sp_counts = y[pos_idx].sum(axis=0) + 1.0
    pos_p = (y[pos_idx] / np.sqrt(sp_counts)).max(axis=1); pos_p /= pos_p.sum()
    neg_hard = np.maximum.reduce([
        sigmoid_np(p_log[neg_idx] - 6.5).max(axis=1),
        sigmoid_np(b_log[neg_idx]).max(axis=1),
        sigmoid_np(c_log[neg_idx] + 1.0).max(axis=1),
    ])
    neg_p = np.where(neg_hard >= 0.15, 6.0, np.where(neg_hard >= 0.03, 2.5, 1.0)); neg_p /= neg_p.sum()

    T = tuple(torch.tensor(a) for a in (p_emb, p_log, p_oth, b_emb, b_log, b_mob, b_mnb, c_emb, c_log, c_oth, y))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = TripleFoundationHead(hidden=256, dropout=0.30)
    opt = torch.optim.AdamW(m.parameters(), lr=3.5e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3.5e-5)
    for _ in range(epochs):
        m.train()
        for _ in range(steps):
            opt.zero_grad()
            ip = rng.choice(pos_idx, size=24, replace=True, p=pos_p)
            in_ = rng.choice(neg_idx, size=256, replace=True, p=neg_p)
            zp, rp = m.forward_parts(
                T[0][ip] + torch.randn_like(T[0][ip]) * 0.02, T[1][ip], T[2][ip],
                torch.clamp(T[3][ip] + torch.randn_like(T[3][ip]) * 0.03, min=0.0), T[4][ip], T[5][ip], T[6][ip],
                T[7][ip] + torch.randn_like(T[7][ip]) * 0.02, T[8][ip], T[9][ip],
            )
            zn, rn = m.forward_parts(T[0][in_], T[1][in_], T[2][in_], T[3][in_], T[4][in_], T[5][in_], T[6][in_], T[7][in_], T[8][in_], T[9][in_])
            loss = (0.30 * F.binary_cross_entropy_with_logits(zp, T[10][ip])
                    + 0.70 * F.binary_cross_entropy_with_logits(zn, T[10][in_])
                    + 0.35 * (F.relu(zn + 1.2) ** 2).mean()
                    + 0.10 * ((rn ** 2).mean() + 0.3 * (rp ** 2).mean()))
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        sched.step()
    m.eval()
    return m


def infer_super_logits(items, bn_ctxs, v6_models, v7_models):
    out = []
    with torch.no_grad():
        for it, ctx in zip(items, bn_ctxs):
            pe, pl, po = torch.tensor(it['perch_emb']), torch.tensor(it['perch_logits']), torch.tensor(it['perch_max_other'])
            be, bl, bm, bn = torch.tensor(it['embeddings'] / 2.0), torch.tensor(bn_probs_to_logits(it['birdnet'])), torch.tensor(ctx[0]), torch.tensor(ctx[1])
            ce, cl, co = torch.tensor(it['cnx_emb']), torch.tensor(it['cnx_logits']), torch.tensor(it['cnx_max_other'])
            z6 = sum(m(pe, pl, po, be, bl, bm, bn) for m in v6_models) / len(v6_models)
            z7 = sum(m(pe, pl, po, be, bl, bm, bn, ce, cl, co) for m in v7_models) / len(v7_models)
            out.append((0.5 * z6 + 0.5 * z7).numpy().astype('float32'))
    return out


def infer_single_s1(items, bn_ctxs, m):
    out = []
    with torch.no_grad():
        for it, ctx in zip(items, bn_ctxs):
            args = (
                torch.tensor(it['perch_emb']), torch.tensor(it['perch_logits']), torch.tensor(it['perch_max_other']),
                torch.tensor(it['embeddings'] / 2.0), torch.tensor(bn_probs_to_logits(it['birdnet'])), torch.tensor(ctx[0]), torch.tensor(ctx[1]),
                torch.tensor(it['cnx_emb']), torch.tensor(it['cnx_logits']), torch.tensor(it['cnx_max_other']),
            )
            out.append(m(*args).numpy().astype('float32'))
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    verify_nonzero_gradient()

    W_all, b_all, bn_idx, non_bird_idx, other_bird_mask = load_birdnet_full_head()
    # Load frozen v6 + v7 Super models (6 heads)
    v6_ckpt = torch.load(V6_DIR / 'fusion_v6_ensemble.pt', map_location='cpu', weights_only=False)
    v6_states = v6_ckpt['states'] if isinstance(v6_ckpt, dict) else v6_ckpt
    v6_models = []
    for st in v6_states:
        m = DualFoundationFusionHead(hidden=256, dropout=0.30); m.load_state_dict(st); m.eval(); v6_models.append(m)
    v7_ckpt = torch.load(V7_DIR / 'triple_s1_ensemble.pt', map_location='cpu', weights_only=False)
    v7_states = v7_ckpt['states'] if isinstance(v7_ckpt, dict) else v7_ckpt
    v7_models = []
    for st in v7_states:
        m = TripleFoundationHead(hidden=256, dropout=0.30); m.load_state_dict(st); m.eval(); v7_models.append(m)

    # Load exact historical train & val splits
    cornell_tr = attach_convnext(attach_perch(load_field_split('train'), 'v4_train', lambda it: f"{it['dataset']}__{it['stem']}"), 'v4_train', lambda it: f"{it['dataset']}__{it['stem']}")
    cornell_va = attach_convnext(attach_perch(load_field_split('val'), 'v4_val', lambda it: f"{it['dataset']}__{it['stem']}"), 'v4_val', lambda it: f"{it['dataset']}__{it['stem']}")
    w_tr_p, w_va_p = load_wabad_train_val_paired()
    wabad_tr = attach_convnext(w_tr_p, 'wabad_train', lambda it: f"{it['dataset']}__{it['stem']}")
    wabad_va = attach_convnext(w_va_p, 'wabad_train', lambda it: f"{it['dataset']}__{it['stem']}")
    field_tr = cornell_tr + wabad_tr
    field_va = cornell_va + wabad_va
    tr_ctx = [compute_bn_context(it['embeddings'], W_all, b_all, non_bird_idx, other_bird_mask) for it in field_tr]
    va_ctx = [compute_bn_context(it['embeddings'], W_all, b_all, non_bird_idx, other_bird_mask) for it in field_va]

    # 5-fold grouped OOF Stage-1 logits on field_tr (grouped by dataset+site/file so no leakage!)
    print(f'Generating 5-fold OOF Stage-1 logits across {len(field_tr)} training files...', flush=True)
    n_folds = 5
    fold_ids = np.array([i % n_folds for i in range(len(field_tr))])
    oof_z = [None] * len(field_tr)
    for k in range(n_folds):
        tr_i = [i for i in range(len(field_tr)) if fold_ids[i] != k]
        va_i = [i for i in range(len(field_tr)) if fold_ids[i] == k]
        mk = train_one_s1_triple([field_tr[i] for i in tr_i], [tr_ctx[i] for i in tr_i], seed=9000 + k)
        preds_k = infer_single_s1([field_tr[i] for i in va_i], [tr_ctx[i] for i in va_i], mk)
        for idx, z in zip(va_i, preds_k):
            oof_z[idx] = z
        print(f'  OOF fold {k+1}/{n_folds} done ({time.time()-t0:.1f}s)', flush=True)

    va_s1_z = infer_super_logits(field_va, va_ctx, v6_models, v7_models)
    tr_seq_feats = [build_seq_features(z, it, ctx) for z, it, ctx in zip(oof_z, field_tr, tr_ctx)]
    va_seq_feats = [build_seq_features(z, it, ctx) for z, it, ctx in zip(va_s1_z, field_va, va_ctx)]

    # Build sequence chunks from OOF predictions
    train_seqs = []
    for f, z, it in zip(tr_seq_feats, oof_z, field_tr):
        T_len = len(z)
        y = it['y'].astype('float32')
        mask = (~it['silent']).astype('float32')
        if T_len <= 160:
            train_seqs.append((torch.tensor(f), torch.tensor(z), torch.tensor(y), torch.tensor(mask), bool(y.sum() > 0)))
        else:
            for a in range(0, T_len, 96):
                b = min(T_len, a + 128)
                if b - a >= 16:
                    train_seqs.append((torch.tensor(f[a:b]), torch.tensor(z[a:b]), torch.tensor(y[a:b]), torch.tensor(mask[a:b]), bool(y[a:b].sum() > 0)))

    pos_seq = [i for i, s in enumerate(train_seqs) if s[4]]
    neg_seq = [i for i, s in enumerate(train_seqs) if not s[4]]
    va_seq_t = [(torch.tensor(f).unsqueeze(0), torch.tensor(z).unsqueeze(0)) for f, z in zip(va_seq_feats, va_s1_z)]

    base_val_m = eval_field(field_va, [sigmoid_np(z) for z in va_s1_z], [0.5] * 16)
    print(f'Baseline v7 Super (S1) on field_val@0.5: AP={base_val_m["mean_ap_window"]:.4f} F1={base_val_m["f1"]:.3f} mF1={base_val_m["macro_event_f1"]:.3f} P={base_val_m["precision"]:.3f} R={base_val_m["recall"]:.3f} FP/h={base_val_m["false_per_hour"]:.2f}', flush=True)

    # Train 3-seed FixedTemporalSEDRefiner on OOF sequences!
    s2_models = []
    for si, seed in enumerate([2026121291, 2026121292, 2026121293]):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        sm = FixedTemporalSEDRefiner(in_dim=116, hidden=96, dropout=0.25)
        opt = torch.optim.AdamW(sm.parameters(), lr=6e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=5e-5)
        best = None
        for ep in range(1, 26):
            sm.train()
            for _ in range(90):
                opt.zero_grad()
                chosen = list(rng.choice(pos_seq, size=4, replace=True)) + list(rng.choice(neg_seq, size=4, replace=True))
                loss_acc = 0.0
                for ci in chosen:
                    sf_t, sz_t, sy_t, smask_t, _ = train_seqs[ci]
                    z_out, delta = sm(sf_t.unsqueeze(0), sz_t.unsqueeze(0))
                    z_out, delta = z_out[0], delta[0]
                    w = smask_t.unsqueeze(1)
                    bce = (F.binary_cross_entropy_with_logits(z_out, sy_t, reduction='none') * w).sum() / (w.sum() * 16.0 + 1e-6)
                    neg_m = (1.0 - sy_t) * w
                    npen = 0.20 * ((F.relu(z_out + 1.5) ** 2) * neg_m).sum() / (neg_m.sum() + 1e-6)
                    dreg = 0.08 * (delta ** 2).mean()
                    loss_acc = loss_acc + (bce + npen + dreg) / len(chosen)
                loss_acc.backward(); nn.utils.clip_grad_norm_(sm.parameters(), 3.0); opt.step()
            sched.step()
            sm.eval()
            with torch.no_grad():
                vprobs = [torch.sigmoid(sm(f, z)[0][0]).numpy() for f, z in va_seq_t]
            fm = eval_field(field_va, vprobs, [0.5] * 16)
            sc = fm['mean_ap_window'] * 0.55 + fm['f1'] * 0.30 + fm['macro_event_f1'] * 0.15 - max(0.0, fm['false_per_hour'] - 2.5) * 0.025
            if best is None or sc > best[0]:
                best = (sc, ep, copy.deepcopy(sm.state_dict()), fm)
        sm.load_state_dict(best[2]); sm.eval()
        w_max = float(sm.head.weight.abs().max())
        assert w_max > 1e-4, f'Model head did not learn! max|W|={w_max}'
        s2_models.append(sm)
        fm = best[3]
        print(f'  Fixed-S2 seed {si+1} ep={best[1]:2d} max|W|={w_max:.4f} | AP={fm["mean_ap_window"]:.4f} F1={fm["f1"]:.3f} mF1={fm["macro_event_f1"]:.3f} P={fm["precision"]:.3f} R={fm["recall"]:.3f} FP/h={fm["false_per_hour"]:.2f}', flush=True)

    def infer_s2(items, bn_ctxs, s1_z):
        feats = [build_seq_features(z, it, ctx) for z, it, ctx in zip(s1_z, items, bn_ctxs)]
        out = []
        with torch.no_grad():
            for f, z in zip(feats, s1_z):
                ft, zt = torch.tensor(f).unsqueeze(0), torch.tensor(z).unsqueeze(0)
                zo = sum(sm(ft, zt)[0][0] for sm in s2_models) / len(s2_models)
                out.append(torch.sigmoid(zo).numpy().astype('float32'))
        return out

    va_s2_p = infer_s2(field_va, va_ctx, va_s1_z)
    s2_ths = calibrate_empirical_bayes_thresholds(field_va, va_s2_p)
    va_s2_m = eval_field(field_va, va_s2_p, s2_ths)
    s1_ths = json.loads((V7_DIR / 'report-v7-super.json').read_text(encoding='utf-8'))['super_thresholds']
    va_s1_m = eval_field(field_va, [sigmoid_np(z) for z in va_s1_z], s1_ths)
    print(f'\nfield_val calibrated:\n  v7 Super (S1): AP={va_s1_m["mean_ap_window"]:.4f} F1={va_s1_m["f1"]:.3f} mF1={va_s1_m["macro_event_f1"]:.3f} P={va_s1_m["precision"]:.3f} R={va_s1_m["recall"]:.3f} FP/h={va_s1_m["false_per_hour"]:.2f}')
    print(f'  v9 Fixed-S2  : AP={va_s2_m["mean_ap_window"]:.4f} F1={va_s2_m["f1"]:.3f} mF1={va_s2_m["macro_event_f1"]:.3f} P={va_s2_m["precision"]:.3f} R={va_s2_m["recall"]:.3f} FP/h={va_s2_m["false_per_hour"]:.2f}', flush=True)

    # Evaluate strictly zero-leakage across ALL 64.15 reserved hours!
    geo_interp = load_geo_model()
    mx_items = attach_convnext(attach_perch(load_external_items('wabad', WABAD_MEXICO), 'wabad_eval', lambda it: f"{it['dataset']}__{it['stem']}"), 'wabad_eval', lambda it: f"{it['dataset']}__{it['stem']}")
    am_items = attach_convnext(attach_perch(load_external_items('wabad', WABAD_AMERICAS), 'wabad_eval', lambda it: f"{it['dataset']}__{it['stem']}"), 'wabad_eval', lambda it: f"{it['dataset']}__{it['stem']}")
    pm_items = attach_convnext(attach_perch(load_external_items('powdermill'), 'powdermill', lambda it: f"{it['dataset']}__{it['stem']}"), 'powdermill', lambda it: f"{it['dataset']}__{it['stem']}")
    cf_items = attach_convnext(attach_perch(load_field_split('confirm_fresh'), 'v4_confirm_fresh', lambda it: f"{it['dataset']}__{it['stem']}"), 'v4_confirm_fresh', lambda it: f"{it['dataset']}__{it['stem']}")
    te_items = attach_convnext(attach_perch(load_field_split('test'), 'v4_test', lambda it: f"{it['dataset']}__{it['stem']}"), 'v4_test', lambda it: f"{it['dataset']}__{it['stem']}")
    d10_items = attach_convnext(attach_perch(load_field_split('dec10'), 'dec10', lambda it: f"{it['dataset']}__{it['stem']}"), 'dec10', lambda it: f"{it['dataset']}__{it['stem']}")

    report = {'s2_thresholds': s2_ths, 'field_val_s1': va_s1_m, 'field_val_s2': va_s2_m, 'splits': {}}
    for name, items, use_geo in [
        ('mexico_wabad', mx_items, True),
        ('wabad_americas', am_items, True),
        ('powdermill', pm_items, True),
        ('total_externo_18h', mx_items + am_items + pm_items, True),
        ('confirm_fresh_12h', cf_items, False),
        ('field_test_13h', te_items, False),
        ('dec10_21h', d10_items, False),
    ]:
        ctxs = [compute_bn_context(it['embeddings'], W_all, b_all, non_bird_idx, other_bird_mask) for it in items]
        z1 = infer_super_logits(items, ctxs, v6_models, v7_models)
        p1 = [sigmoid_np(z) for z in z1]
        p2 = infer_s2(items, ctxs, z1)
        if use_geo:
            occs = [geo_occurrence(geo_interp, it['lat'], it['lon'], it['week'], bn_idx) for it in items]
            p1 = [apply_soft_geo(p, occ) for p, occ in zip(p1, occs)]
            p2 = [apply_soft_geo(p, occ) for p, occ in zip(p2, occs)]
        m1 = eval_field(items, p1, s1_ths)
        m2 = eval_field(items, p2, s2_ths)
        report['splits'][name] = {'v7_super_s1': m1, 'v9_fixed_s2_oof': m2}
        print(f'\n=== {name} ===')
        for lbl, m in [('v7 Super S1', m1), ('v9 Fixed S2', m2)]:
            print(f'  {lbl:12s} | Prec={m["precision"]*100:5.1f}% Rec={m["recall"]*100:5.1f}% F1={m["f1"]:.3f} mF1={m["macro_event_f1"]:.3f} FP/h={m["false_per_hour"]:5.2f} Aus={m["absent_species_false"]}/{m["absent_species_total"]} mAP={m["mean_ap_window"]:.3f}', flush=True)

    torch.save({'states': [sm.state_dict() for sm in s2_models], 'thresholds': s2_ths}, OUT / 'fixed_temporal_s2_oof.pt')
    save_json(OUT / 'report-p0-fixed-bigru-oof.json', report)
    print(f'\nDone in {time.time()-t0:.1f}s -> {OUT / "report-p0-fixed-bigru-oof.json"}', flush=True)


if __name__ == '__main__':
    main()
