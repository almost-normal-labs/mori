"""Evaluación 100% CERO FUGA de Avescopio v9.0 (incorporando BirdNET+ V3.0 Global 12K + Geomodel V3.0.5)
sobre las 39.15 horas selladas con audio completo en disco para las 16 especies del álbum:
  - México real WABAD (5.42 h, 202 archivos)
  - WABAD Américas (6.32 h, 379 archivos)
  - Powdermill AudioMoth (6.42 h, 77 archivos)
  - TOTAL EXTERNO 0% CORNELL (18.15 h, 658 archivos)
  - Cuarentena 10/12 (dec10, 21.0 h, 21 archivos)

Compara cara a cara:
  1. BirdNET 2.4
  2. Perch 2.0 (crudo)
  3. BirdNET+ V3.0 (crudo, 100% Apache 2.0)
  4. Avescopio v7 Super (6 cabezas congeladas, sin tocar!)
  5. Avescopio v9.0 Dual Apache 2.0 (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes, 0 entrenamiento extra!)
  6. Avescopio v9.0 Super (v7 Super + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes + TempV9 sin auto-inclusión)
"""
from pathlib import Path
import json, sys, time
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v4.train_v4 import TARGET, eval_field, sigmoid_np, save_json
from scripts.v4.benchmark_externo import WABAD_MEXICO, WABAD_AMERICAS, load_external_annotations
from scripts.v5.train_v5 import load_birdnet_full_head, compute_bn_context
from scripts.v5.evaluate_v5 import load_external_items, load_geo_model, geo_occurrence, apply_soft_geo
from scripts.sota.train_and_eval_sota import bn_probs_to_logits, attach_perch, DualFoundationFusionHead
from scripts.v7.train_and_eval_v7 import attach_convnext, TripleFoundationHead
from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9, logit_np

BN3_DIR = ROOT / 'data/sota/birdnet_v3'
V6_DIR = ROOT / 'models/sota-v6'
V7_DIR = ROOT / 'models/sota-v7'
V9_DIR = ROOT / 'models/sota-v9'


def attach_bn3(items, grp, key_fn):
    out = []
    for it in items:
        key = key_fn(it)
        p = BN3_DIR / grp / f'{key}.npz'
        assert p.exists(), f'Missing BirdNET+ V3.0 feature: {p}'
        d = np.load(p)
        it2 = dict(it)
        it2['bn3_logits'] = d['logits16'].astype('float32')
        it2['bn3_mob'] = d['max_other_bird'].astype('float32')
        it2['bn3_mia'] = d['max_insect_amphib'].astype('float32')
        it2['bn3_mna'] = d['max_non_animal'].astype('float32')
        assert len(it2['bn3_logits']) == len(it2['start']), f'Len mismatch {key}'
        out.append(it2)
    return out


def load_dec10_items(W_all, b_all, bn_idx):
    import collections, csv
    ann = collections.defaultdict(lambda: collections.defaultdict(list))
    tset = set(TARGET)
    t2i = {c: i for i, c in enumerate(TARGET)}
    for folder in [p for p in (ROOT / 'data/campo').iterdir() if p.is_dir() and (p / 'annotations.csv').exists()]:
        with open(folder / 'annotations.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['Species eBird Code'] in tset:
                    ann[(folder.name, Path(r['Filename']).stem)][r['Species eBird Code']].append(
                        (float(r['Start Time (s)']), float(r['End Time (s)']))
                    )
    items = []
    for p_npz in sorted((ROOT / 'data/sota/perch/dec10').glob('*.npz')):
        ds, stem = p_npz.stem.split('__', 1)
        pd = np.load(p_npz)
        cd = np.load(ROOT / 'data/sota/convnext/dec10' / p_npz.name)
        b3d = np.load(BN3_DIR / 'dec10' / p_npz.name)
        sc = np.load(ROOT / 'data/campo/puntajes' / p_npz.name)
        starts, ends, silent = pd['start'].astype('float32'), pd['end'].astype('float32'), pd['silent'].astype(bool)
        boxes = dict(ann[(ds, stem)])
        y = np.zeros((len(starts), 16), dtype='uint8')
        for code, blist in boxes.items():
            k = t2i[code]
            for b0, b1 in blist:
                y[(np.minimum(ends, b1) - np.maximum(starts, b0)) >= 0.30, k] = 1
        items.append({
            'dataset': ds, 'stem': stem, 'start': starts, 'end': ends, 'silent': silent,
            'perch_emb': pd['embeddings'].astype('float32'),
            'perch_logits': pd['logits16'].astype('float32'),
            'perch_max_other': pd['max_other_logit'].astype('float32'),
            'cnx_emb': cd['embeddings'].astype('float32'),
            'cnx_logits': cd['logits16'].astype('float32'),
            'cnx_max_other': cd['max_other_logit'].astype('float32'),
            'bn3_logits': b3d['logits16'].astype('float32'),
            'bn3_mob': b3d['max_other_bird'].astype('float32'),
            'bn3_mia': b3d['max_insect_amphib'].astype('float32'),
            'bn3_mna': b3d['max_non_animal'].astype('float32'),
            'birdnet': sc['birdnet'].astype('float32'),
            'y': y, 'boxes': boxes, 'lat': None, 'lon': None, 'week': -1,
        })
    return items


def main():
    t0 = time.time()
    W_all, b_all, bn_idx, non_bird_idx, other_bird_mask = load_birdnet_full_head()
    geo2_interp = load_geo_model()

    # Load Geomodel V3.0.5 (Apache 2.0)
    cat = json.loads((V9_DIR / 'mexico_799_v9_catalog.json').read_text(encoding='utf-8'))
    code_to_g3 = {x['album_code']: x['geo3_idx'] for x in cat if x.get('album_code')}
    g3_idx16 = np.array([code_to_g3[c] for c in TARGET], dtype=np.int64)
    geo3_onnx = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'
    g3_sess = ort.InferenceSession(str(geo3_onnx), providers=['CPUExecutionProvider'])
    g3_in, g3_out = g3_sess.get_inputs()[0].name, g3_sess.get_outputs()[0].name

    def occ16_v3(lat, lon, week):
        p = g3_sess.run([g3_out], {g3_in: np.array([[float(lat), float(lon), float(week)]], dtype='float32')})[0][0]
        return p[g3_idx16].astype('float32')

    # Load frozen v6 + v7 Super (6 heads)
    v6_raw = torch.load(V6_DIR / 'fusion_v6_ensemble.pt', map_location='cpu', weights_only=False)
    v6_states = v6_raw['states'] if isinstance(v6_raw, dict) else v6_raw
    v6_models = [DualFoundationFusionHead(hidden=256, dropout=0.30) for _ in v6_states]
    for m, st in zip(v6_models, v6_states): m.load_state_dict(st); m.eval()

    v7_raw = torch.load(V7_DIR / 'triple_s1_ensemble.pt', map_location='cpu', weights_only=False)
    v7_states = v7_raw['states'] if isinstance(v7_raw, dict) else v7_raw
    v7_models = [TripleFoundationHead(hidden=256, dropout=0.30) for _ in v7_states]
    for m, st in zip(v7_models, v7_states): m.load_state_dict(st); m.eval()
    v7_ths = json.loads((V7_DIR / 'report-v7-super.json').read_text(encoding='utf-8'))['super_thresholds']

    # Load external items (18.15h) + dec10 (21h)
    by_site = load_external_items()
    mx_raw = [it for s in WABAD_MEXICO for it in by_site[s]]
    am_raw = [it for s in WABAD_AMERICAS for it in by_site[s]]
    pm_raw = list(by_site['POW'])
    kf = lambda it: f"{it['dataset']}__{it['stem']}"
    mx = attach_bn3(attach_convnext(attach_perch(mx_raw, 'ext_wabad', kf), 'ext_wabad', kf), 'ext_wabad', kf)
    am = attach_bn3(attach_convnext(attach_perch(am_raw, 'ext_wabad', kf), 'ext_wabad', kf), 'ext_wabad', kf)
    pm = attach_bn3(attach_convnext(attach_perch(pm_raw, 'ext_pow', kf), 'ext_pow', kf), 'ext_pow', kf)
    d10 = load_dec10_items(W_all, b_all, bn_idx)

    def infer_v7_super_logits(items):
        out = []
        with torch.no_grad():
            for it in items:
                mob, mnb = compute_bn_context(it['embeddings'], W_all, b_all, non_bird_idx, other_bird_mask)
                pe, pl, po = torch.tensor(it['perch_emb']), torch.tensor(it['perch_logits']), torch.tensor(it['perch_max_other'])
                be, bl, bm, bn = torch.tensor(it['embeddings']/2.0), torch.tensor(bn_probs_to_logits(it['birdnet'])), torch.tensor(mob), torch.tensor(mnb)
                ce, cl, co = torch.tensor(it['cnx_emb']), torch.tensor(it['cnx_logits']), torch.tensor(it['cnx_max_other'])
                z6 = sum(m(pe, pl, po, be, bl, bm, bn) for m in v6_models) / len(v6_models)
                z7 = sum(m(pe, pl, po, be, bl, bm, bn, ce, cl, co) for m in v7_models) / len(v7_models)
                out.append((0.5 * z6 + 0.5 * z7).numpy().astype('float32'))
        return out

    report = {}
    for name, items, has_emb_bn2, use_geo in [
        ('mexico_wabad_5.4h', mx, True, True),
        ('wabad_americas_6.3h', am, True, True),
        ('powdermill_6.4h', pm, True, True),
        ('total_externo_18.2h', mx + am + pm, True, True),
        ('dec10_21h', d10, False, False),
    ]:
        hrs = sum(float(it['end'][-1]) / 3600.0 for it in items)
        print(f'\n================ {name} ({hrs:.2f} h, {len(items)} files) ================', flush=True)
        print(f'{"Modelo":28s} | {"Prec":>6s} {"Rec":>6s} {"F1":>6s} {"mF1":>6s} {"FP/h":>6s} {"Ausentes":>11s} {"mAP":>6s}', flush=True)

        occs_v2 = [geo_occurrence(geo2_interp, it['lat'], it['lon'], it['week'], bn_idx) if (use_geo and it['lat'] is not None) else None for it in items]
        occs_v3 = [occ16_v3(it['lat'], it['lon'], it['week']) if (use_geo and it['lat'] is not None) else None for it in items]

        z_v7 = infer_v7_super_logits(items) if has_emb_bn2 else None

        models_eval = []
        # 1. BirdNET 2.4
        models_eval.append(('BirdNET 2.4', [it['birdnet'] for it in items], [0.5]*16))
        # 2. Perch 2.0 raw
        models_eval.append(('Perch 2.0 raw', [sigmoid_np(it['perch_logits'] - 10.75) for it in items], [0.5]*16))
        # 3. BirdNET+ V3.0 raw (th=0.50 & th=0.35)
        models_eval.append(('BirdNET+ V3.0 raw@0.50', [sigmoid_np(it['bn3_logits']) for it in items], [0.50]*16))
        # 4. v7 Super + geo2
        if z_v7 is not None:
            p_v7 = [apply_soft_geo(sigmoid_np(z), o) if o is not None else sigmoid_np(z) for z, o in zip(z_v7, occs_v2)]
            models_eval.append(('v7 Super (+Geo2)', p_v7, v7_ths))

        # 5. v9 Dual Apache 2.0 (Perch 2.0 + BirdNET+ V3.0 + Geo V3.0.5 Bayes, ZERO extra training!)
        p_v9_dual = []
        p_v9_dual_t = []
        for it, o3 in zip(items, occs_v3):
            zl = 0.45 * (it['perch_logits'] - 9.6) + 0.70 * it['bn3_logits']
            if o3 is not None:
                zl = apply_bayesian_geo_logodds(zl, o3, lam=0.45, pi_ref=0.50, clip_val=3.0)
            p0 = sigmoid_np(zl); p0[it['silent']] = 0.0
            pt = acoustic_gated_temporal_v9(zl, it['silent']); pt[it['silent']] = 0.0
            p_v9_dual.append(p0); p_v9_dual_t.append(pt)
        models_eval.append(('v9 Dual Apache @0.50', p_v9_dual, [0.50]*16))
        models_eval.append(('v9 Dual Apache+TempV9@0.50', p_v9_dual_t, [0.50]*16))
        models_eval.append(('v9 Dual Apache+TempV9@0.65', p_v9_dual_t, [0.65]*16))

        # 6. v9 Super (0.55 * v7_Super + 0.55 * BirdNET+_V3.0 + Geo V3.0.5 Bayes)
        if z_v7 is not None:
            p_v9_sup, p_v9_sup_t = [], []
            for it, z7, o3 in zip(items, z_v7, occs_v3):
                # v7_Super is calibrated around 0.0, BirdNET+ V3.0 logit centered around 0.0
                zl = 0.55 * z7 + 0.55 * it['bn3_logits']
                if o3 is not None:
                    zl = apply_bayesian_geo_logodds(zl, o3, lam=0.45, pi_ref=0.50, clip_val=3.0)
                p0 = sigmoid_np(zl); p0[it['silent']] = 0.0
                pt = acoustic_gated_temporal_v9(zl, it['silent']); pt[it['silent']] = 0.0
                p_v9_sup.append(p0); p_v9_sup_t.append(pt)
            models_eval.append(('v9 Super (+BN3+Geo3)@0.50', p_v9_sup, [0.50]*16))
            models_eval.append(('v9 Super+TempV9 @0.50', p_v9_sup_t, [0.50]*16))
            models_eval.append(('v9 Super+TempV9 @0.60', p_v9_sup_t, [0.60]*16))

        report[name] = {}
        for lbl, plist, ths in models_eval:
            m = eval_field(items, plist, ths)
            report[name][lbl] = m
            aus = f"{m['absent_species_false']}/{m['absent_species_total']}"
            print(f"{lbl:28s} | {m['precision']*100:5.1f}% {m['recall']*100:5.1f}% {m['f1']:6.3f} {m['macro_event_f1']:6.3f} {m['false_per_hour']:6.2f} {aus:>11s} {m['mean_ap_window']:6.3f}", flush=True)

    save_json(V9_DIR / 'report-v9-album-39h.json', report)
    print(f'\nSaved {V9_DIR / "report-v9-album-39h.json"} in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
