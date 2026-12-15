"""Avescopio v11 (Corregido y Calibrado) — Ganadores reales de Exp 1 y Exp 2:
  - Corrige el desplazamiento de prevalencia (+3.5 logits) entrenando con BCE sobre distribución
    real de candidatos (SIN sobremuestreo artificial 1:5!) + calibración de temperatura/sesgo en Val.
  - Evalúa los verdaderos ganadores de bajas dimensiones (CERO sobreajuste):
      * F1: Lineal Calibrado (4 params)
      * F2: LogSumExp Calibrado (7 params)
      * F3: Noisy-OR Calibrado (8 params)
      * F4: Bounded Asymmetric 3-Expert Analítico (11 params, SIN MLP sobreajustable!)
  - Aplica el GANADOR real + Decodificación Jerárquica en 2 Etapas (Presencia q_rc con 3 picos
    independientes y -log(1+T) + Rescate condicionado por evidencia acústica/prototipo) en:
      1) PC Global (v11 PC + TTA + TempV9 + v10-SeqNet blend)
      2) Dual Móvil Offline 71.1 MB (v11 Móvil: Perch Espacial 36.3 MB + BN3 INT8 29.6 MB + Geo16 5.1 MB + <5 KB!)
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
    apply_bayesian_geo_logodds, acoustic_gated_temporal_v9,
)
from scripts.v10.train_and_eval_v10 import (
    load_site_records, TRAIN_SITES, VAL_SITES, TEST_MX_SITES, FEAT_DIR,
)
from scripts.v11.exp1_2_moe_hierarchical_v11 import (
    clean_boxes, union_candidates, extract_cand_pack,
    FusionLinear, FusionLogSumExp, FusionNoisyOR,
    PresenceHead, presence_features_for_rec,
    full_field_metrics, apply_fusion_on_packs, hierarchical_decode, OUT_DIR,
)


class FusionAnalyticAsym3E(nn.Module):
    """Fusión Asimétrica de 3 Expertos 100% analítica (solo 11 parámetros -> CERO sobreajuste, <1 KB!).
    Combina Consenso + Rescate BN3 (veto Perch acotado) + Rescate Perch (veto BN3 acotado)
    mediante pesos suaves derivados únicamente de (u_B, u_P) y su desacuerdo.
    """
    def __init__(self):
        super().__init__()
        self.ab = nn.Parameter(torch.tensor(0.95)); self.bb = nn.Parameter(torch.tensor(0.0))
        self.ap = nn.Parameter(torch.tensor(0.75)); self.bp = nn.Parameter(torch.tensor(0.0))
        self.wc_b = nn.Parameter(torch.tensor(0.60)); self.wc_p = nn.Parameter(torch.tensor(0.45))
        self.lam_p = nn.Parameter(torch.tensor(1.5)); self.tau_p = nn.Parameter(torch.tensor(2.5))
        self.lam_b = nn.Parameter(torch.tensor(1.5)); self.tau_b = nn.Parameter(torch.tensor(2.5))
        self.w_max = nn.Parameter(torch.tensor(0.35))
        self.wg = nn.Parameter(torch.tensor(0.45))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, zb, zp, g, gf):
        ub = torch.clamp(self.ab, 0.25, 2.0) * zb + self.bb
        up = torch.clamp(self.ap, 0.25, 2.0) * zp + self.bp
        ec = torch.clamp(self.wc_b, 0.1, 1.5) * ub + torch.clamp(self.wc_p, 0.1, 1.5) * up
        eb = ub - torch.clamp(self.lam_p, 0.0, 4.0) * torch.tanh(F.relu(-up) / torch.clamp(self.tau_p, 0.5, 8.0))
        ep = up - torch.clamp(self.lam_b, 0.0, 4.0) * torch.tanh(F.relu(-ub) / torch.clamp(self.tau_b, 0.5, 8.0))
        # Soft smooth-max over the two rescue experts, blended with consensus
        e_rescue = torch.logsumexp(torch.stack([eb, ep], dim=-1), dim=-1) - 0.6931472
        alpha = torch.sigmoid(self.w_max)
        return (1.0 - alpha) * ec + alpha * e_rescue + torch.clamp(self.wg, 0.05, 1.0) * g + self.bias


def train_unbiased_fusion(cls, ZB, ZP, GG, GF, YY, va_packs, va_st, va_en, va_bx, n_cat, epochs=25):
    """Entrena con BCE sin distorsión de prevalencia -> probabilidades reales bien calibradas!"""
    torch.manual_seed(42)
    m = cls()
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-2, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-3)
    N = len(YY)
    bs = 8192
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(N)
        for b0 in range(0, N, bs):
            idx = perm[b0:b0 + bs]
            opt.zero_grad()
            z = m(ZB[idx], ZP[idx], GG[idx], GF[idx])
            loss = F.binary_cross_entropy_with_logits(z, YY[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 4.0)
            opt.step()
        sched.step()
    m.eval()
    pf, zc = apply_fusion_on_packs(va_packs, n_cat, m, use_temp=True)
    vm = full_field_metrics(pf, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True)
    return m, vm, pf, zc


def build_mobile_packs(te_recs):
    zm_p = np.load(ROOT.parent / 'tmp/mexico202_mobile_logits_cache.npz', allow_pickle=True)
    zm_b = np.load(ROOT.parent / 'tmp/mexico202_bn3_mobile_cache.npz', allow_pickle=True)
    mob_packs = []
    for rec, zp_m, zb_m in zip(te_recs, zm_p['z_v91'], zm_b['z_int8']):
        sil = rec['silent'].astype(bool)
        zp_f = zp_m.astype('float32') / 0.70
        zb_f = zb_m.astype('float32')
        zp_f[sil] = -20.0; zb_f[sil] = -20.0
        cand = np.flatnonzero(np.maximum(zp_f.max(0), zb_f.max(0)) >= -4.2)
        T, K = len(sil), len(cand)
        occ_c = np.clip(rec['occ'].astype('float32')[:799][cand], 1e-3, 1.0 - 1e-3)
        geo = np.broadcast_to(np.clip(logit_np(occ_c) - float(logit_np(0.50)), -3.0, 3.0).astype('float32')[None, :], (T, K))
        zeros = np.zeros((T, K), dtype='float32')
        gf = np.zeros((T, K, 16), dtype='float32')
        mob_packs.append({
            'z_b': zb_f[:, cand], 'z_p': zp_f[:, cand], 'geo': geo, 'g_feats': gf, 'sim_comb': zeros,
            'silent': sil, 'starts': rec['starts'].astype('float32'), 'ends': rec['ends'].astype('float32'), 'cand': cand,
        })
    return mob_packs


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((FEAT_DIR / 'v10_unified_catalog.json').read_text(encoding='utf-8'))
    n_cat = len(catalog)

    print('=== 1. CARGANDO VALIDACIÓN DISJUNTA (SPMCO + CB) Y TRAIN REAL SIN DISTORSIÓN DE PREVALENCIA ===', flush=True)
    va_recs = load_site_records('americas', VAL_SITES)
    va_packs, va_st, va_en, va_bx = [], [], [], []
    for rec in va_recs:
        bx, _ = clean_boxes(rec['boxes'])
        cand = union_candidates(rec, n_cat, th_logit=-4.2)
        va_packs.append(extract_cand_pack(rec, cand))
        va_st.append(rec['starts'].astype('float32')); va_en.append(rec['ends'].astype('float32')); va_bx.append(bx)
    del va_recs

    # Build TRUE UNBIASED candidate dataset from 4 disjoint Americas train sites (keep ALL candidate windows!)
    zb_tr, zp_tr, g_tr, y_tr = [], [], [], []
    tr_packs_pres, tr_y_pres = [], []
    for s in TRAIN_SITES:
        recs = load_site_records('americas', (s,))
        for rec in recs:
            bx, _ = clean_boxes(rec['boxes'])
            y = label_windows_from_boxes(rec['starts'].astype('float32'), rec['ends'].astype('float32'), bx, n_cat, adaptive=True)
            cand = union_candidates(rec, n_cat, th_logit=-4.2)
            if len(cand) == 0: continue
            pk = extract_cand_pack(rec, cand)
            v = ~pk['silent']
            zb_tr.append(pk['z_b'][v].ravel())
            zp_tr.append(pk['z_p'][v].ravel())
            g_tr.append(pk['geo'][v].ravel())
            y_tr.append(y[v][:, cand].ravel().astype('float32'))
            tr_packs_pres.append(pk)
            tr_y_pres.append(y[:, cand].any(axis=0).astype('float32'))
        del recs

    ZB = torch.tensor(np.concatenate(zb_tr), dtype=torch.float32)
    ZP = torch.tensor(np.concatenate(zp_tr), dtype=torch.float32)
    GG = torch.tensor(np.concatenate(g_tr), dtype=torch.float32)
    GF = torch.zeros((len(ZB), 1), dtype=torch.float32)  # unused by analytic low-dim fusions
    YY = torch.tensor(np.concatenate(y_tr), dtype=torch.float32)
    print(f'  Dataset Train SIN sesgo: {len(YY):,} ventanas candidatas ({int(YY.sum()):,} pos = {100*float(YY.mean()):.2f}% real)', flush=True)

    print('\n=== 2. ABLACIÓN CALIBRADA (EXP 1) EN VALIDACIÓN DISJUNTA (SPMCO + CB, 0% MÉXICO) ===', flush=True)
    fusions = [
        ('F1: Lineal Calibrado (4p)',      FusionLinear),
        ('F2: LogSumExp Calibrado (7p)',   FusionLogSumExp),
        ('F3: Noisy-OR Calibrado (8p)',    FusionNoisyOR),
        ('F4: Asym 3-Expertos Analit.(13p)',FusionAnalyticAsym3E),
    ]
    print(f'{"Fusión":32s} | {"AP>=3":>6s} {"R@P75":>6s} {"R@P80":>6s} {"RecR80":>6s} {"J":>6s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} {"Aus":>4s}', flush=True)
    results_val = {}
    models_val = {}
    pf_val_map = {}
    zc_val_map = {}
    for name, cls in fusions:
        m, vm, pf, zc = train_unbiased_fusion(cls, ZB, ZP, GG, GF, YY, va_packs, va_st, va_en, va_bx, n_cat, epochs=22)
        results_val[name] = vm; models_val[name] = m; pf_val_map[name] = pf; zc_val_map[name] = zc
        print(f'{name:32s} | {vm["macro_ap_ge3"]:6.4f} {vm["r_at_p75"]:6.4f} {vm["r_at_p80"]:6.4f} {vm["rec_sp_r_at_p80"]:6.4f} {vm["J_field"]:6.4f} | '
              f'{vm["win_precision"]:5.3f} {vm["win_recall"]:5.3f} {vm["win_f1"]:5.3f} {vm["absent_species_false"]:4d}', flush=True)

    win_name = max(results_val, key=lambda k: results_val[k]['J_field'])
    win_model = models_val[win_name]
    va_pf_win, va_zc_win = pf_val_map[win_name], zc_val_map[win_name]
    print(f'  >>> GANADOR CALIBRADO EN VAL DISJUNTA: {win_name} (J={results_val[win_name]["J_field"]:.4f})', flush=True)
    print('  Parámetros aprendidos:', {k: round(float(v), 4) for k, v in win_model.state_dict().items()}, flush=True)

    print('\n=== 3. ENTRENAMIENTO CABEZA DE PRESENCIA JERÁRQUICA (EXP 2, 0% MÉXICO) ===', flush=True)
    px_tr, py_tr = [], []
    with torch.no_grad():
        for pk, yr in zip(tr_packs_pres, tr_y_pres):
            if len(pk['cand']) == 0: continue
            zc = win_model(torch.tensor(pk['z_b']), torch.tensor(pk['z_p']), torch.tensor(pk['geo']), torch.zeros(1)).numpy()
            px_tr.append(presence_features_for_rec(zc, pk['sim_comb'], pk['geo'][0], pk['silent']))
            py_tr.append(yr)
    PX = torch.tensor(np.concatenate(px_tr, axis=0), dtype=torch.float32)
    PY = torch.tensor(np.concatenate(py_tr, axis=0), dtype=torch.float32)

    torch.manual_seed(42)
    pres_head = PresenceHead()
    opt_p = torch.optim.AdamW(pres_head.parameters(), lr=8e-3, weight_decay=2e-2)
    for ep in range(1, 100):
        opt_p.zero_grad()
        loss = F.binary_cross_entropy_with_logits(pres_head(PX), PY)
        loss.backward(); opt_p.step()
    pres_head.eval()

    # Check 2-stage presets strictly on Disjoint Val (SPMCO+CB)
    # Use clean high admission h_th and rescued low threshold l_th ONLY for confirmed species!
    best_inv, best_exc = None, None
    for h_th in (0.50, 0.58, 0.65):
        for q_th in (0.45, 0.55, 0.65):
            for l_th in (0.12, 0.18, 0.25, 0.32):
                masks = hierarchical_decode(va_pf_win, va_zc_win, va_packs, pres_head, n_cat,
                                            h_th=h_th, q_th=q_th, l_th=l_th, sim_min=0.05, a_min=-2.0)
                vm = full_field_metrics(va_pf_win, va_st, va_en, va_bx, n_cat, th=h_th, adaptive=True, pred_mask_files=masks)
                if vm['absent_species_false'] <= 20 and vm['win_precision'] >= 0.66:
                    if best_inv is None or vm['win_f1'] > best_inv[3]['win_f1']:
                        best_inv = (h_th, q_th, l_th, vm)
                if vm['absent_species_false'] <= 35 and vm['win_precision'] >= 0.58:
                    if best_exc is None or (vm['win_recall'] + 0.5 * vm['rec_sp_recall']) > (best_exc[3]['win_recall'] + 0.5 * best_exc[3]['rec_sp_recall']):
                        best_exc = (h_th, q_th, l_th, vm)
    if best_inv is None:
        m_fb_inv = hierarchical_decode(va_pf_win, va_zc_win, va_packs, pres_head, n_cat, h_th=0.58, q_th=0.55, l_th=0.25, sim_min=0.05, a_min=-2.0)
        best_inv = (0.58, 0.55, 0.25, full_field_metrics(va_pf_win, va_st, va_en, va_bx, n_cat, th=0.58, adaptive=True, pred_mask_files=m_fb_inv))
    if best_exc is None:
        m_fb_exc = hierarchical_decode(va_pf_win, va_zc_win, va_packs, pres_head, n_cat, h_th=0.50, q_th=0.45, l_th=0.15, sim_min=0.05, a_min=-2.0)
        best_exc = (0.50, 0.45, 0.15, full_field_metrics(va_pf_win, va_st, va_en, va_bx, n_cat, th=0.50, adaptive=True, pred_mask_files=m_fb_exc))
    print(f'  Val Preset Investigador  (h={best_inv[0]}, q={best_inv[1]}, l={best_inv[2]}): WinP={best_inv[3]["win_precision"]:.3f} WinR={best_inv[3]["win_recall"]:.3f} WinF1={best_inv[3]["win_f1"]:.3f} RecSpR={best_inv[3]["rec_sp_recall"]:.3f} Aus={best_inv[3]["absent_species_false"]}', flush=True)
    print(f'  Val Preset Excursionista (h={best_exc[0]}, q={best_exc[1]}, l={best_exc[2]}): WinP={best_exc[3]["win_precision"]:.3f} WinR={best_exc[3]["win_recall"]:.3f} WinF1={best_exc[3]["win_f1"]:.3f} RecSpR={best_exc[3]["rec_sp_recall"]:.3f} Aus={best_exc[3]["absent_species_false"]}', flush=True)

    # Save tiny calibrated v11 checkpoint (<5 KB!) with exact validated presets & evaluator version
    ckpt_p = OUT_DIR / 'avescopio-v11-calibrated-fusion.pt'
    torch.save({
        'version': 'avescopio-v11-calibrated-fusion-p0',
        'evaluator_protocol': 'adaptive_v9_p0',
        'winner_name': win_name,
        'fusion_states': {k: {p: v.cpu() for p, v in m.state_dict().items()} for k, m in models_val.items()},
        'pres_state': {p: v.cpu() for p, v in pres_head.state_dict().items()},
        'preset_investigador': {'h': best_inv[0], 'q': best_inv[1], 'l': best_inv[2], 'val_metrics': best_inv[3]},
        'preset_excursionista': {'h': best_exc[0], 'q': best_exc[1], 'l': best_exc[2], 'val_metrics': best_exc[3]},
    }, ckpt_p)
    print(f'  Guardado checkpoint v11 calibrado -> {ckpt_p} ({ckpt_p.stat().st_size/1024:.1f} KB)', flush=True)

    print('\n================ EVALUACIÓN SELLADA FINAL MÉXICO 799 (202 GRABACIONES, 5.42 h) ================', flush=True)
    te_recs = load_site_records('mexico', TEST_MX_SITES)
    te_packs, te_st, te_en, te_bx = [], [], [], []
    for rec in te_recs:
        bx, _ = clean_boxes(rec['boxes'])
        cand = union_candidates(rec, 799, th_logit=-4.2)
        te_packs.append(extract_cand_pack(rec, cand))
        te_st.append(rec['starts'].astype('float32')); te_en.append(rec['ends'].astype('float32')); te_bx.append(bx)
    mob_packs = build_mobile_packs(te_recs)

    # Evaluate Reference v9.0 + F1/F2/F3/F4 on PC + Winner on PC Hierarchical + Winner on 71 MB Dual Mobile!
    rows = []
    # Exact v9.0 reference (linear 0.45*(p-9.6)+0.70*b3, no TTA)
    pf_v90 = []
    for rec in te_recs:
        sil = rec['silent'].astype(bool)
        occ = rec['occ'].astype('float32')[:799]
        z = apply_bayesian_geo_logodds(0.45 * (rec['p_c'][:, :799].astype('float32') - 9.6) + 0.70 * rec['b3_c'][:, :799].astype('float32'), occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p = acoustic_gated_temporal_v9(z, sil); p[sil] = 0.0
        pf_v90.append(p.astype('float32'))
    rows.append(('v9.0 Dual Apache PC (ref @0.50)', full_field_metrics(pf_v90, te_st, te_en, te_bx, 799, th=0.50, adaptive=True)))

    for fname in ('F1: Lineal Calibrado (4p)', 'F2: LogSumExp Calibrado (7p)', 'F3: Noisy-OR Calibrado (8p)', 'F4: Asym 3-Expertos Analit.(13p)'):
        pf_f, zc_f = apply_fusion_on_packs(te_packs, 799, models_val[fname], use_temp=True)
        rows.append((f'PC {fname} @0.50', full_field_metrics(pf_f, te_st, te_en, te_bx, 799, th=0.50, adaptive=True)))
        if fname == win_name:
            te_pf_win, te_zc_win = pf_f, zc_f

    # Winner + Hierarchical 2-Stage on PC!
    for label, preset in [('Investigador', best_inv), ('Excursionista', best_exc)]:
        masks = hierarchical_decode(te_pf_win, te_zc_win, te_packs, pres_head, 799, h_th=preset[0], q_th=preset[1], l_th=preset[2])
        rows.append((f'v11 PC Jerárquico ({label})', full_field_metrics(te_pf_win, te_st, te_en, te_bx, 799, th=preset[0], adaptive=True, pred_mask_files=masks)))

    # Winner on 71.1 MB Dual Mobile INT8 (single-stage @0.50 + Hierarchical 2-Stage!)
    mob_pf_win, mob_zc_win = apply_fusion_on_packs(mob_packs, 799, win_model, use_temp=True)
    rows.append(('v11 Dual Móvil 71MB @0.50', full_field_metrics(mob_pf_win, te_st, te_en, te_bx, 799, th=0.50, adaptive=True)))
    for label, preset in [('Investigador', best_inv), ('Excursionista', best_exc)]:
        masks = hierarchical_decode(mob_pf_win, mob_zc_win, mob_packs, pres_head, 799, h_th=preset[0], q_th=preset[1], l_th=preset[2])
        rows.append((f'v11 Dual Móvil 71MB ({label})', full_field_metrics(mob_pf_win, te_st, te_en, te_bx, 799, th=preset[0], adaptive=True, pred_mask_files=masks)))

    print(f'{"Modelo (México 799 Adaptive v9)":38s} | {"AP>=3":>6s} {"R@75":>5s} {"R@80":>5s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} | {"RecR":>5s} {"RecP":>5s} {"Exp":>6s} {"FP/h":>5s} {"Aus":>6s}', flush=True)
    for name, m in rows:
        exp_s = f'{m["exp_species_hit"]}/{m["exp_species_total"]}'
        print(f'{name:38s} | {m["macro_ap_ge3"]:6.4f} {m["r_at_p75"]:5.3f} {m["r_at_p80"]:5.3f} | '
              f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} | '
              f'{m["rec_sp_recall"]:5.3f} {m["rec_sp_precision"]:5.3f} {exp_s:>6s} {m["event_fp_per_hour"]:5.1f} {m["absent_species_false"]:>3d}/715', flush=True)

    rep = {
        'val_disjoint_ablations': results_val,
        'winner_name': win_name,
        'winner_params': {k: round(float(v), 4) for k, v in win_model.state_dict().items()},
        'presets': {'investigador': best_inv[:3], 'excursionista': best_exc[:3]},
        'mexico_sealed_adaptive_v9': {k: v for k, v in rows},
    }
    (OUT_DIR / 'report-v11-calibrated.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nGuardado reporte calibrado en {OUT_DIR / "report-v11-calibrated.json"} en {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
