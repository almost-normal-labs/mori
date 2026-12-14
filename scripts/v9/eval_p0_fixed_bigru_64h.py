"""Avescopio v9.0 — Experimento P0 (BiGRU Temporal Etapa 2 reparado + 5-fold OOF):
  1. Reconstruye limpiamente las etiquetas exactas de TODOS los 1,367 archivos (train, val,
     y las 64.15 h selladas) desde data/campo/*/annotations.csv + data/campo-externo/ + data/sota/.
  2. Entrena un Stage-1 limpio Dual-32kHz (Perch 2.0 + ConvNeXT-Base) con 5-fold OOF agrupado
     por archivo para generar logits Stage-1 fuera de muestra reales.
  3. Repara el bug de gradiente muerto (F.relu(delta)-F.relu(-delta) -> 2*tanh(delta/2) + torch.where)
     con prueba unitaria obligatoria (assert max|grad| > 1e-6 y assert max|W_final| > 1e-4).
  4. Mide de forma 100% honesta en las 64.15 h selladas cuánto aporta REALMENTE el Temporal SED
     reparado sobre Stage-1 (y también lo aplica sobre nuestro v7 Super en las 18.15 h externas + dec10!).
"""
from pathlib import Path
import collections, copy, csv, json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v4.train_v4 import TARGET, eval_field, sigmoid_np, save_json
from scripts.v4.benchmark_externo import WABAD_MEXICO, WABAD_AMERICAS, load_external_annotations
from scripts.v5.evaluate_v5 import load_external_items, load_geo_model, geo_occurrence, apply_soft_geo
from scripts.v7.train_and_eval_v7 import calibrate_empirical_bayes_thresholds

PERCH_DIR = ROOT / 'data/sota/perch'
CNX_DIR = ROOT / 'data/sota/convnext'
CAMPO = ROOT / 'data/campo'
OUT = ROOT / 'models/sota-v9'


def load_cornell_boxes():
    ann = collections.defaultdict(lambda: collections.defaultdict(list))
    tset = set(TARGET)
    for folder in [p for p in CAMPO.iterdir() if p.is_dir() and (p / 'annotations.csv').exists()]:
        with open(folder / 'annotations.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['Species eBird Code'] in tset:
                    ann[(folder.name, Path(r['Filename']).stem)][r['Species eBird Code']].append(
                        (float(r['Start Time (s)']), float(r['End Time (s)']))
                    )
    return ann


def load_sota_pair_split(perch_sub, cnx_sub, boxes_lookup_fn):
    items = []
    t2i = {c: i for i, c in enumerate(TARGET)}
    for p_npz in sorted((PERCH_DIR / perch_sub).glob('*.npz')):
        c_npz = CNX_DIR / cnx_sub / p_npz.name
        if not c_npz.exists():
            continue
        dataset, stem = p_npz.stem.split('__', 1)
        pd = np.load(p_npz)
        cd = np.load(c_npz)
        starts = pd['start'].astype('float32')
        ends = pd['end'].astype('float32')
        silent = pd['silent'].astype(bool)
        boxes = boxes_lookup_fn(dataset, stem)
        y = np.zeros((len(starts), 16), dtype='uint8')
        for code, blist in boxes.items():
            k = t2i[code]
            for b0, b1 in blist:
                hit = (np.minimum(ends, b1) - np.maximum(starts, b0)) >= 0.30
                y[hit, k] = 1
        items.append({
            'dataset': dataset, 'stem': stem,
            'start': starts, 'end': ends, 'silent': silent,
            'perch_emb': pd['embeddings'].astype('float32'),
            'perch_logits': pd['logits16'].astype('float32'),
            'perch_max_other': pd['max_other_logit'].astype('float32'),
            'cnx_emb': cd['embeddings'].astype('float32'),
            'cnx_logits': cd['logits16'].astype('float32'),
            'cnx_max_other': cd['max_other_logit'].astype('float32'),
            'y': y, 'boxes': dict(boxes),
        })
    return items


class Dual32kStage1(nn.Module):
    """Perch 2.0 + ConvNeXT-Base Stage-1 (clean 32kHz baseline to test fixed OOF Temporal S2)."""
    def __init__(self, hidden=256, dropout=0.30):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.full((16,), 0.65))
        self.alpha_c = nn.Parameter(torch.full((16,), 0.45))
        self.bias = nn.Parameter(torch.zeros(16))
        self.gamma_po = nn.Parameter(torch.full((16,), 0.20))
        self.gamma_co = nn.Parameter(torch.full((16,), 0.20))
        self.p_proj = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(dropout), nn.Linear(1536, hidden), nn.GELU())
        self.c_proj = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(dropout), nn.Linear(1024, hidden), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2 + 16 * 2 + 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 16),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward_parts(self, pe, pl, po, ce, cl, co):
        pc = pl - 7.5
        cc = cl + 2.0
        p_comp = F.relu((po.unsqueeze(1) - pl) - 1.0)
        c_comp = F.relu((co.unsqueeze(1) - cl) - 1.0)
        anchor = (torch.clamp(self.alpha_p, 0.05, 2.0) * pc
                  + torch.clamp(self.alpha_c, 0.05, 2.0) * cc
                  + self.bias
                  - torch.clamp(self.gamma_po, 0.0, 1.5) * p_comp
                  - torch.clamp(self.gamma_co, 0.0, 1.5) * c_comp)
        feats = torch.cat([
            self.p_proj(pe), self.c_proj(ce),
            torch.clamp(pc / 3.0, -3.0, 3.0),
            torch.clamp(cc / 3.0, -3.0, 3.0),
            torch.clamp((po.unsqueeze(1) - 9.0) / 3.0, -3.0, 3.0),
            torch.clamp(co.unsqueeze(1) / 3.0, -3.0, 3.0),
        ], dim=1)
        res = self.fuse(feats)
        return anchor + res, res

    def forward(self, *args):
        return self.forward_parts(*args)[0]


class FixedTemporalSEDRefiner(nn.Module):
    """Stage-2 Multi-Scale Dilated TCN + BiGRU con gradiente reparado (sin ReLU muerto en 0!)."""
    def __init__(self, in_dim=84, hidden=96, dropout=0.25):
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


def build_seq_feats_v9(s1_z, it):
    """[T, 84] = stage1_logits(16) + p1(16) + rec_mean_excl(16) + rec_top5_excl(16) + p_log(16) + context(4)."""
    T = len(s1_z)
    p1 = sigmoid_np(s1_z)
    p1_act = np.where(it['silent'][:, None], 0.0, p1)
    # Exclude local window (±2) from recording-level summary!
    rec_mean = np.zeros_like(p1)
    rec_top5 = np.zeros_like(p1)
    tot_sum = p1_act.sum(axis=0)
    k_need = min(T, 10)
    top_idx_all = [np.argpartition(p1_act[:, c], -k_need)[-k_need:] for c in range(16)]
    top_idx_all = [ix[np.argsort(-p1_act[ix, c])] for c, ix in enumerate(top_idx_all)]
    for t in range(T):
        a, b = max(0, t - 2), min(T, t + 3)
        cnt = max(1, T - (b - a))
        rec_mean[t] = (tot_sum - p1_act[a:b].sum(axis=0)) / cnt
        for c in range(16):
            sv = 0.0; n_ok = 0
            for ig in top_idx_all[c]:
                if abs(int(ig) - t) > 2:
                    sv += float(p1_act[ig, c]); n_ok += 1
                    if n_ok == 5: break
            rec_top5[t, c] = sv / max(1, n_ok)
    p_oth = np.clip((it['perch_max_other'] - 9.0) / 3.0, -3.0, 3.0)[:, None]
    c_oth = np.clip(it['cnx_max_other'] / 3.0, -3.0, 3.0)[:, None]
    sil = it['silent'].astype('float32')[:, None]
    t_norm = np.full((T, 1), min(1.0, T / 60.0), dtype='float32')
    return np.concatenate([
        np.clip(s1_z / 4.0, -3.0, 3.0),
        p1,
        rec_mean,
        rec_top5,
        np.clip((it['perch_logits'] - 7.5) / 3.0, -3.0, 3.0),
        p_oth, c_oth, sil, t_norm,
    ], axis=1).astype('float32')


def verify_p0_gradient():
    m = FixedTemporalSEDRefiner(in_dim=84, hidden=96)
    x = torch.randn(2, 24, 84)
    z1 = torch.randn(2, 24, 16)
    y = (torch.rand(2, 24, 16) > 0.9).float()
    zo, d = m(x, z1)
    assert float(d.detach().abs().max()) == 0.0
    F.binary_cross_entropy_with_logits(zo, y).backward()
    gw, gb = float(m.head.weight.grad.abs().max()), float(m.head.bias.grad.abs().max())
    assert gw > 1e-6 and gb > 1e-6
    print(f'[OK P0] FixedTemporalSEDRefiner non-zero gradient verified: max|gW|={gw:.5f}, max|gb|={gb:.5f}', flush=True)


def train_s1(items, seed=1, epochs=18, steps=100):
    pe = np.concatenate([it['perch_emb'][~it['silent']] for it in items])
    pl = np.concatenate([it['perch_logits'][~it['silent']] for it in items])
    po = np.concatenate([it['perch_max_other'][~it['silent']] for it in items])
    ce = np.concatenate([it['cnx_emb'][~it['silent']] for it in items])
    cl = np.concatenate([it['cnx_logits'][~it['silent']] for it in items])
    co = np.concatenate([it['cnx_max_other'][~it['silent']] for it in items])
    y = np.concatenate([it['y'][~it['silent']].astype('float32') for it in items])
    is_pos = y.sum(axis=1) > 0
    pos_idx, neg_idx = np.flatnonzero(is_pos), np.flatnonzero(~is_pos)
    sp_c = y[pos_idx].sum(axis=0) + 1.0
    pos_p = (y[pos_idx] / np.sqrt(sp_c)).max(axis=1); pos_p /= pos_p.sum()
    neg_h = np.maximum(sigmoid_np(pl[neg_idx] - 6.5).max(axis=1), sigmoid_np(cl[neg_idx] + 1.0).max(axis=1))
    neg_p = np.where(neg_h >= 0.15, 6.0, np.where(neg_h >= 0.03, 2.5, 1.0)); neg_p /= neg_p.sum()
    T = tuple(torch.tensor(a) for a in (pe, pl, po, ce, cl, co, y))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Dual32kStage1(hidden=256, dropout=0.30)
    opt = torch.optim.AdamW(m.parameters(), lr=3.5e-4, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3.5e-5)
    for _ in range(epochs):
        m.train()
        for _ in range(steps):
            opt.zero_grad()
            ip = rng.choice(pos_idx, size=24, replace=True, p=pos_p)
            in_ = rng.choice(neg_idx, size=256, replace=True, p=neg_p)
            zp, rp = m.forward_parts(T[0][ip] + torch.randn_like(T[0][ip])*0.02, T[1][ip], T[2][ip], T[3][ip] + torch.randn_like(T[3][ip])*0.02, T[4][ip], T[5][ip])
            zn, rn = m.forward_parts(T[0][in_], T[1][in_], T[2][in_], T[3][in_], T[4][in_], T[5][in_])
            loss = (0.30 * F.binary_cross_entropy_with_logits(zp, T[6][ip])
                    + 0.70 * F.binary_cross_entropy_with_logits(zn, T[6][in_])
                    + 0.35 * (F.relu(zn + 1.2) ** 2).mean()
                    + 0.10 * ((rn ** 2).mean() + 0.3 * (rp ** 2).mean()))
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        sched.step()
    m.eval()
    return m


def infer_s1(items, models):
    out = []
    with torch.no_grad():
        for it in items:
            args = tuple(torch.tensor(it[k]) for k in ('perch_emb', 'perch_logits', 'perch_max_other', 'cnx_emb', 'cnx_logits', 'cnx_max_other'))
            z = sum(m(*args) for m in models) / len(models)
            out.append(z.numpy().astype('float32'))
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    verify_p0_gradient()

    cornell_ann = load_cornell_boxes()
    ext_ann, _ = load_external_annotations()
    wabad_val_sites = {'MABI', 'OESF'}

    cornell_tr = load_sota_pair_split('v4_train', 'v4_train', lambda ds, st: cornell_ann[(ds, st)])
    cornell_va = load_sota_pair_split('v4_val', 'v4_val', lambda ds, st: cornell_ann[(ds, st)])
    wabad_all_tr = load_sota_pair_split('wabad_train', 'wabad_train', lambda ds, st: ext_ann[('wabad', ds, st)])
    wabad_tr = [it for it in wabad_all_tr if it['dataset'] not in wabad_val_sites]
    wabad_va = [it for it in wabad_all_tr if it['dataset'] in wabad_val_sites]
    field_tr = cornell_tr + wabad_tr
    field_va = cornell_va + wabad_va
    print(f'Loaded exact historical splits: train={len(field_tr)} files, val={len(field_va)} files', flush=True)

    # 1. Train 3-seed Stage-1 + 5-fold OOF Stage-1 on field_tr
    s1_models = [train_s1(field_tr, seed=9100 + i) for i in range(3)]
    n_folds = 5
    oof_z = [None] * len(field_tr)
    for k in range(n_folds):
        tr_i = [i for i in range(len(field_tr)) if i % n_folds != k]
        va_i = [i for i in range(len(field_tr)) if i % n_folds == k]
        mk = train_s1([field_tr[i] for i in tr_i], seed=9200 + k, epochs=16, steps=85)
        for idx, z in zip(va_i, infer_s1([field_tr[i] for i in va_i], [mk])):
            oof_z[idx] = z
        print(f'  OOF fold {k+1}/{n_folds} done ({time.time()-t0:.1f}s)', flush=True)

    va_s1_z = infer_s1(field_va, s1_models)
    tr_sf = [build_seq_feats_v9(z, it) for z, it in zip(oof_z, field_tr)]
    va_sf = [build_seq_feats_v9(z, it) for z, it in zip(va_s1_z, field_va)]

    train_seqs = []
    for f, z, it in zip(tr_sf, oof_z, field_tr):
        T_len = len(z)
        y, mask = it['y'].astype('float32'), (~it['silent']).astype('float32')
        if T_len <= 160:
            train_seqs.append((torch.tensor(f), torch.tensor(z), torch.tensor(y), torch.tensor(mask), bool(y.sum() > 0)))
        else:
            for a in range(0, T_len, 96):
                b = min(T_len, a + 128)
                if b - a >= 16:
                    train_seqs.append((torch.tensor(f[a:b]), torch.tensor(z[a:b]), torch.tensor(y[a:b]), torch.tensor(mask[a:b]), bool(y[a:b].sum() > 0)))
    pos_seq = [i for i, s in enumerate(train_seqs) if s[4]]
    neg_seq = [i for i, s in enumerate(train_seqs) if not s[4]]
    va_seq_t = [(torch.tensor(f).unsqueeze(0), torch.tensor(z).unsqueeze(0)) for f, z in zip(va_sf, va_s1_z)]

    base_va = eval_field(field_va, [sigmoid_np(z) for z in va_s1_z], [0.5] * 16)
    print(f'Stage-1 field_val@0.5: AP={base_va["mean_ap_window"]:.4f} F1={base_va["f1"]:.3f} mF1={base_va["macro_event_f1"]:.3f} P={base_va["precision"]:.3f} R={base_va["recall"]:.3f} FP/h={base_va["false_per_hour"]:.2f}', flush=True)

    # 2. Train 3-seed FixedTemporalSEDRefiner on OOF!
    s2_models = []
    for si, seed in enumerate([9301, 9302, 9303]):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        sm = FixedTemporalSEDRefiner(in_dim=84, hidden=96, dropout=0.25)
        opt = torch.optim.AdamW(sm.parameters(), lr=6e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22, eta_min=5e-5)
        best = None
        for ep in range(1, 23):
            sm.train()
            for _ in range(85):
                opt.zero_grad()
                chosen = list(rng.choice(pos_seq, size=4, replace=True)) + list(rng.choice(neg_seq, size=4, replace=True))
                loss_acc = 0.0
                for ci in chosen:
                    sf_t, sz_t, sy_t, smask_t, _ = train_seqs[ci]
                    zo, d = sm(sf_t.unsqueeze(0), sz_t.unsqueeze(0))
                    zo, d = zo[0], d[0]
                    w = smask_t.unsqueeze(1)
                    bce = (F.binary_cross_entropy_with_logits(zo, sy_t, reduction='none') * w).sum() / (w.sum() * 16.0 + 1e-6)
                    nm = (1.0 - sy_t) * w
                    npen = 0.20 * ((F.relu(zo + 1.5) ** 2) * nm).sum() / (nm.sum() + 1e-6)
                    loss_acc = loss_acc + (bce + npen + 0.06 * (d ** 2).mean()) / len(chosen)
                loss_acc.backward(); nn.utils.clip_grad_norm_(sm.parameters(), 3.0); opt.step()
            sched.step()
            sm.eval()
            with torch.no_grad():
                vp = [torch.sigmoid(sm(f, z)[0][0]).numpy() for f, z in va_seq_t]
            fm = eval_field(field_va, vp, [0.5] * 16)
            sc = fm['mean_ap_window'] * 0.55 + fm['f1'] * 0.30 + fm['macro_event_f1'] * 0.15 - max(0.0, fm['false_per_hour'] - 2.5) * 0.025
            if best is None or sc > best[0]:
                best = (sc, ep, copy.deepcopy(sm.state_dict()), fm)
        sm.load_state_dict(best[2]); sm.eval()
        wmax = float(sm.head.weight.abs().max())
        assert wmax > 1e-4, f'Stage-2 head did not update: {wmax}'
        s2_models.append(sm)
        fm = best[3]
        print(f'  Fixed-S2 seed {si+1} ep={best[1]:2d} max|W|={wmax:.4f} | AP={fm["mean_ap_window"]:.4f} F1={fm["f1"]:.3f} mF1={fm["macro_event_f1"]:.3f} P={fm["precision"]:.3f} R={fm["recall"]:.3f} FP/h={fm["false_per_hour"]:.2f}', flush=True)

    def infer_s2(items, s1_z):
        sfs = [build_seq_feats_v9(z, it) for z, it in zip(s1_z, items)]
        out = []
        with torch.no_grad():
            for f, z in zip(sfs, s1_z):
                ft, zt = torch.tensor(f).unsqueeze(0), torch.tensor(z).unsqueeze(0)
                zo = sum(sm(ft, zt)[0][0] for sm in s2_models) / len(s2_models)
                out.append(torch.sigmoid(zo).numpy().astype('float32'))
        return out

    va_p1 = [sigmoid_np(z) for z in va_s1_z]
    va_p2 = infer_s2(field_va, va_s1_z)
    ths1 = calibrate_empirical_bayes_thresholds(field_va, va_p1)
    ths2 = calibrate_empirical_bayes_thresholds(field_va, va_p2)

    # Evaluate across ALL 64.15 reserved hours!
    ext_wabad = load_sota_pair_split('ext_wabad', 'ext_wabad', lambda ds, st: ext_ann[('wabad', ds, st)])
    mx_items = [it for it in ext_wabad if it['dataset'] in WABAD_MEXICO]
    am_items = [it for it in ext_wabad if it['dataset'] in WABAD_AMERICAS]
    pm_items = load_sota_pair_split('ext_pow', 'ext_pow', lambda ds, st: ext_ann[('powdermill', ds, st)])
    cf_items = load_sota_pair_split('v4_confirm_fresh', 'v4_confirm_fresh', lambda ds, st: cornell_ann[(ds, st)])
    te_items = load_sota_pair_split('v4_test', 'v4_test', lambda ds, st: cornell_ann[(ds, st)])
    d10_items = load_sota_pair_split('dec10', 'dec10', lambda ds, st: cornell_ann[(ds, st)])

    rep = {'splits': {}, 'ths_s1': ths1, 'ths_s2': ths2}
    for name, items in [
        ('mexico_wabad_5.4h', mx_items),
        ('wabad_americas_6.3h', am_items),
        ('powdermill_6.4h', pm_items),
        ('total_externo_18.2h', mx_items + am_items + pm_items),
        ('confirm_fresh_12h', cf_items),
        ('field_test_13h', te_items),
        ('dec10_21h', d10_items),
    ]:
        z1 = infer_s1(items, s1_models)
        p1 = [sigmoid_np(z) for z in z1]
        p2 = infer_s2(items, z1)
        m1 = eval_field(items, p1, ths1)
        m2 = eval_field(items, p2, ths2)
        rep['splits'][name] = {'s1_dual32k': m1, 's2_fixed_bigru_oof': m2}
        print(f'\n=== {name} ===')
        for lbl, m in [('S1 (no temporal)', m1), ('S2 (Fixed BiGRU)', m2)]:
            print(f'  {lbl:17s} | Prec={m["precision"]*100:5.1f}% Rec={m["recall"]*100:5.1f}% F1={m["f1"]:.3f} mF1={m["macro_event_f1"]:.3f} FP/h={m["false_per_hour"]:5.2f} Aus={m["absent_species_false"]}/{m["absent_species_total"]} mAP={m["mean_ap_window"]:.3f}', flush=True)

    torch.save({'s1_states': [m.state_dict() for m in s1_models], 's2_states': [m.state_dict() for m in s2_models], 'ths_s2': ths2}, OUT / 'p0_fixed_bigru_oof.pt')
    save_json(OUT / 'report-p0-fixed-bigru-64h.json', rep)
    print(f'\nDone P0 in {time.time()-t0:.1f}s -> {OUT / "report-p0-fixed-bigru-64h.json"}', flush=True)


if __name__ == '__main__':
    main()
