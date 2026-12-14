"""Avescopio v9.0 — Benchmark científico unificado sobre TODAS las 799 aves de México
(202 grabaciones reales selladas en Veracruz, Yucatán y Durango: SBN, CRAT, QR, MAPIMI).

Evalúa en GPU RTX 5050:
  - Modelos individuales: BirdNET 2.4, Perch 2.0, BirdSet ConvNeXT-Base, BirdNET+ V3.0 (Apache 2.0, 32 kHz)
  - Fusiones: v7 Triple (referencia), v9 Dual Apache 2.0 (Perch 2.0 + BirdNET+ 3.0),
              v9 Triple Apache 2.0 (+ ConvNeXT), v9 Quad (+ BirdNET 2.4)
  - Protocolo histórico (300 ms, 76/83 spp.) Y protocolo adaptativo v9 (rescatando llamadas <300 ms)
  - Prior geográfico binario viejo vs Prior log-odds bayesiano suave
  - Suavizado temporal v9 SIN auto-inclusión + Bootstrap pareado por grabación (95% CI)
"""
from pathlib import Path
from math import gcd
import collections, csv, datetime, json, sys, time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v7.export_birdset_convnext import wav32_to_birdset_melspec
from scripts.v9.eval_utils_v9 import (
    sig_np, logit_np, label_windows_from_boxes,
    apply_bayesian_geo_logodds, acoustic_gated_temporal_v9,
    eval_mexico_799_v9, paired_file_bootstrap_ap,
)

V9_DIR = ROOT / 'models/sota-v9'
CACHE_FILE = ROOT / 'data/sota/mexico799_v9_logits_cache.npz'


def run_and_cache_logits(catalog):
    if CACHE_FILE.exists():
        print(f'Loading cached 4-foundation logits from {CACHE_FILE}...', flush=True)
        z = np.load(CACHE_FILE, allow_pickle=True)
        return (
            list(z['z_bn2']), list(z['z_p']), list(z['z_c']), list(z['z_bn3']),
            list(z['starts']), list(z['ends']), list(z['silent']),
            list(z['occ_bn2']), list(z['boxes']), list(z['meta']),
        )

    sci_to_mx = {x['scientific'].strip().lower(): i for i, x in enumerate(catalog)}
    bn2_idx = np.array([x['birdnet_idx'] for x in catalog], dtype=np.int64)
    has_bn2 = bn2_idx >= 0
    cnx_idx = np.array([x['convnext_idx'] for x in catalog], dtype=np.int64)
    has_cnx = cnx_idx >= 0
    bn3_idx = np.array([x['bn3_idx'] for x in catalog], dtype=np.int64)
    assert (bn3_idx >= 0).all(), 'All 799 species must map to BirdNET+ V3.0'

    # BirdNET 2.4 linear head + meta-model
    interp = Interpreter(model_path=str(ROOT / 'models/birdnet/audio-model.tflite'))
    interp.allocate_tensors()
    W_all = interp.get_tensor(164).astype('float32')
    b_all = interp.get_tensor(142).astype('float32')
    W_799 = W_all[np.maximum(bn2_idx, 0)]
    b_799 = b_all[np.maximum(bn2_idx, 0)]

    geo_interp = Interpreter(model_path=str(ROOT / 'models/birdnet/meta-model.tflite'))
    geo_interp.allocate_tensors()
    meta_rows = list(csv.DictReader((ROOT / 'data/campo-externo/wabad/Metadata.csv').read_text(encoding='latin-1').splitlines()))
    site_loc = {r['Site ID'].strip().rstrip('*'): (float(r['Latitude']), float(r['Longitude'])) for r in meta_rows if r.get('Latitude')}

    ann = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(ROOT / 'data/campo-externo/wabad/Pooled annotations.csv', encoding='latin-1') as f:
        for r in csv.DictReader(f):
            site = r['Site'].strip().rstrip('*')
            if site not in ('SBN', 'CRAT', 'QR', 'MAPIMI'):
                continue
            sp = r['Species'].strip().lower()
            if sp in sci_to_mx:
                ann[(site, Path(r['Recording'].strip()).stem)][sci_to_mx[sp]].append(
                    (float(r['Begin_Time_(s)']), float(r['End_Time_(s)']))
                )

    ort.preload_dlls(cuda=True, cudnn=True)
    sess_p = ort.InferenceSession(str(ROOT / 'models/sota-v6/perch-v2-mexico-fp32.onnx'),
                                  providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    sess_c = ort.InferenceSession(str(ROOT / 'models/birdset-convnext/convnext-base-xcl.onnx'),
                                  providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    sess_b3 = ort.InferenceSession(str(ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'),
                                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    b3_in = sess_b3.get_inputs()[0].name
    b3_pred_name = max(sess_b3.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
    print(f'RTX GPU sessions ready! BirdNET+ V3.0 input={b3_in}, pred_out={b3_pred_name}', flush=True)

    z_bn2_l, z_p_l, z_c_l, z_bn3_l = [], [], [], []
    st_l, en_l, sil_l, occ_l, box_l, meta_l = [], [], [], [], [], []
    t0 = time.time()

    for site in ('SBN', 'CRAT', 'QR', 'MAPIMI'):
        lat, lon = site_loc[site]
        npzs = sorted((ROOT / 'data/campo-externo/features/wabad' / site).glob('*.npz'))
        for fi, npz in enumerate(npzs):
            d = np.load(npz)
            starts, ends, silent = d['start'].astype('float32'), d['end'].astype('float32'), d['silent'].astype(bool)
            z_bn2 = (d['embeddings'].astype('float32') @ W_799.T + b_799).astype('float32')
            z_bn2[:, ~has_bn2] = -10.0

            aud = ROOT / 'data/campo-externo/audio/wabad' / site / f'{npz.stem}.wav'
            wav, sr = sf.read(str(aud), dtype='float32', always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            if sr != 32000:
                g = gcd(32000, sr)
                wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')

            T, n = len(starts), len(wav)
            z_p = np.full((T, len(catalog)), -5.0, dtype='float32')
            z_c = np.full((T, len(catalog)), -8.0, dtype='float32')
            z_b3 = np.full((T, len(catalog)), -10.0, dtype='float32')
            act = np.flatnonzero(~silent)

            for b0 in range(0, len(act), 32):
                sel = act[b0:b0 + 32]
                b5 = np.zeros((len(sel), 160000), dtype='float32')  # 5s @ 32kHz centered
                b3 = np.zeros((len(sel), 96000), dtype='float32')   # 3s @ 32kHz exact window [start, end]
                for k, i in enumerate(sel):
                    tc = 0.5 * (float(starts[i]) + float(ends[i]))
                    a5 = int(round((tc - 2.5) * 32000)); e5 = a5 + 160000
                    sa, sb = max(0, a5), min(n, e5)
                    if sb > sa:
                        b5[k, sa - a5:sa - a5 + (sb - sa)] = wav[sa:sb]
                    a3 = int(round(float(starts[i]) * 32000)); e3 = a3 + 96000
                    s3a, s3b = max(0, a3), min(n, e3)
                    if s3b > s3a:
                        b3[k, s3a - a3:s3a - a3 + (s3b - s3a)] = wav[s3a:s3b]

                _, lp = sess_p.run(['embedding', 'label'], {'inputs': b5})
                z_p[sel] = lp
                ms = wav32_to_birdset_melspec(b5)
                _, lc = sess_c.run(['embedding', 'logits'], {'melspec': ms})
                z_c[sel] = np.where(has_cnx[None, :], lc[:, np.maximum(cnx_idx, 0)], -8.0)
                p_b3 = sess_b3.run([b3_pred_name], {b3_in: b3})[0][:, bn3_idx]
                z_b3[sel] = logit_np(p_b3, eps=1e-6).astype('float32')

            wk = 20
            for tok in npz.stem.split('_'):
                if len(tok) == 8 and tok.isdigit():
                    dt = datetime.date(int(tok[:4]), int(tok[4:6]), int(tok[6:8]))
                    wk = max(1, min(48, round(dt.timetuple().tm_yday / 365.0 * 48)))
            geo_interp.set_tensor(geo_interp.get_input_details()[0]['index'], np.array([[lat, lon, float(wk)]], dtype='float32'))
            geo_interp.invoke()
            occ_all = geo_interp.get_tensor(geo_interp.get_output_details()[0]['index'])[0]
            occ = np.where(has_bn2, occ_all[np.maximum(bn2_idx, 0)], 1.0).astype('float32')

            z_bn2_l.append(z_bn2.astype('float16'))
            z_p_l.append(z_p.astype('float16'))
            z_c_l.append(z_c.astype('float16'))
            z_bn3_l.append(z_b3.astype('float16'))
            st_l.append(starts); en_l.append(ends); sil_l.append(silent)
            occ_l.append(occ)
            box_l.append(dict(ann.get((site, npz.stem), {})))
            meta_l.append({'site': site, 'stem': npz.stem, 'lat': lat, 'lon': lon, 'week': wk})
        print(f'  Extracted {site} ({len(npzs)} files) in {time.time()-t0:.1f}s', flush=True)

    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_FILE,
        z_bn2=np.array(z_bn2_l, dtype=object),
        z_p=np.array(z_p_l, dtype=object),
        z_c=np.array(z_c_l, dtype=object),
        z_bn3=np.array(z_bn3_l, dtype=object),
        starts=np.array(st_l, dtype=object),
        ends=np.array(en_l, dtype=object),
        silent=np.array(sil_l, dtype=object),
        occ_bn2=np.array(occ_l, dtype=object),
        boxes=np.array(box_l, dtype=object),
        meta=np.array(meta_l, dtype=object),
    )
    print(f'Saved 4-foundation cache -> {CACHE_FILE} ({CACHE_FILE.stat().st_size/1e6:.1f} MB)', flush=True)
    return z_bn2_l, z_p_l, z_c_l, z_bn3_l, st_l, en_l, sil_l, occ_l, box_l, meta_l


def main():
    t0 = time.time()
    V9_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((V9_DIR / 'mexico_799_v9_catalog.json').read_text(encoding='utf-8'))
    z_bn2_l, z_p_l, z_c_l, z_bn3_l, st_l, en_l, sil_l, occ_l, box_l, meta_l = run_and_cache_logits(catalog)

    # Check BirdNET+ V3.0 logit distribution on real Mexico windows for clean centering!
    y_hist_files = [label_windows_from_boxes(s, e, b, len(catalog), adaptive=False) for s, e, b in zip(st_l, en_l, box_l)]
    y_flat = np.concatenate(y_hist_files, axis=0).astype(bool)
    b3_flat = np.concatenate([x.astype('float32') for x in z_bn3_l], axis=0)
    print('BirdNET+ V3.0 logit quantiles | POS [10,50,90]:', np.quantile(b3_flat[y_flat], [0.1, 0.5, 0.9]).round(2),
          '| NEG [50,95,99]:', np.quantile(b3_flat[~y_flat], [0.5, 0.95, 0.99]).round(2), flush=True)

    # Build normalized logit streams per file (centered around 0 for operating threshold ~0.5)
    # Note: BirdNET+ V3.0 docs say 0.25 (logit=-1.10) is standard threshold, 0.5 (logit=0.0) high precision.
    def make_probs(mode_fn, geo_mode='hard', temporal=False):
        out = []
        for zb2, zp, zc, zb3, sil, occ in zip(z_bn2_l, z_p_l, z_c_l, z_bn3_l, sil_l, occ_l):
            z = mode_fn(zb2.astype('float32'), zp.astype('float32'), zc.astype('float32'), zb3.astype('float32'))
            if geo_mode == 'bayes':
                z = apply_bayesian_geo_logodds(z, occ, lam=0.45, pi_ref=0.15, clip_val=3.0)
            p = acoustic_gated_temporal_v9(z, sil) if temporal else sig_np(z)
            p[sil] = 0.0
            if geo_mode == 'hard':
                p = p * np.where(occ >= 0.03, 1.0, 0.25)[None, :]
            out.append(p.astype('float32'))
        return out

    configs = [
        # Singles (geo hard)
        ('BirdNET 2.4 + geo_hard',           lambda b2, p, c, b3: b2,                                                       'hard',  False),
        ('Perch 2.0 + geo_hard',             lambda b2, p, c, b3: p - 10.0,                                                 'hard',  False),
        ('ConvNeXT-Base + geo_hard',         lambda b2, p, c, b3: c + 0.5,                                                  'hard',  False),
        ('BirdNET+ V3.0 (raw) + geo_hard',   lambda b2, p, c, b3: b3 + 1.1,                                                 'hard',  False),
        ('BirdNET+ V3.0 + geo_bayes',        lambda b2, p, c, b3: b3 + 1.1,                                                 'bayes', False),
        # Reference v7
        ('v7 Triple (P+BN2+C) + geo_hard',   lambda b2, p, c, b3: 0.55*(p-9.6) + 0.45*b2 + 0.45*(c+1.5),                    'hard',  False),
        # New v9 combinations!
        ('v9 Dual Apache (P+BN3) + hard',    lambda b2, p, c, b3: 0.45*(p-9.6) + 0.70*(b3+1.1),                             'hard',  False),
        ('v9 Dual Apache (P+BN3) + bayes',   lambda b2, p, c, b3: 0.45*(p-9.6) + 0.70*(b3+1.1),                             'bayes', False),
        ('v9 Dual Apache + TempV9 + bayes',  lambda b2, p, c, b3: 0.45*(p-9.6) + 0.70*(b3+1.1),                             'bayes', True),
        ('v9 Triple Apache (P+BN3+C)+hard',  lambda b2, p, c, b3: 0.40*(p-9.6) + 0.65*(b3+1.1) + 0.30*(c+1.5),              'hard',  False),
        ('v9 Triple Apache (P+BN3+C)+bayes', lambda b2, p, c, b3: 0.40*(p-9.6) + 0.65*(b3+1.1) + 0.30*(c+1.5),              'bayes', False),
        ('v9 Triple Apache+TempV9+bayes',    lambda b2, p, c, b3: 0.40*(p-9.6) + 0.65*(b3+1.1) + 0.30*(c+1.5),              'bayes', True),
        ('v9 Quad (P+BN3+C+BN2)+bayes',      lambda b2, p, c, b3: 0.35*(p-9.6) + 0.60*(b3+1.1) + 0.25*(c+1.5) + 0.25*b2,    'bayes', False),
        ('v9 Quad + TempV9 + bayes',         lambda b2, p, c, b3: 0.35*(p-9.6) + 0.60*(b3+1.1) + 0.25*(c+1.5) + 0.25*b2,    'bayes', True),
    ]

    results = {'historical_300ms': {}, 'adaptive_v9': {}, 'bootstrap_vs_v7': {}, 'bootstrap_ablations': {}}
    prob_store = {}

    for proto_name, adaptive in [('historical_300ms', False), ('adaptive_v9', True)]:
        print(f'\n================ MEXICO 799 BENCHMARK — {proto_name.upper()} ================', flush=True)
        print(f'{"Modelo":34s} | {"AP(>=3)":>7s} {"Med":>6s} {"AP(>=1)":>7s} | {"WinF1":>6s} {"EvF1":>6s} {"EvFP/h":>6s} {"FSp/r":>5s} {"Ausentes":>9s}', flush=True)
        for name, fn, gmode, temp in configs:
            if name not in prob_store:
                prob_store[name] = make_probs(fn, geo_mode=gmode, temporal=temp)
            m = eval_mexico_799_v9(prob_store[name], st_l, en_l, box_l, n_sp=len(catalog), th=0.5, adaptive=adaptive)
            results[proto_name][name] = m
            aus = f"{m['absent_species_false']}/{m['absent_species_total']}"
            print(f'{name:34s} | {m["macro_ap_ge3"]:7.4f} {m["median_ap_ge3"]:6.3f} {m["macro_ap_ge1"]:7.4f} | {m["win_f1"]:6.3f} {m["event_f1"]:6.3f} {m["event_fp_per_hour"]:6.1f} {m["false_species_per_rec"]:5.2f} {aus:>9s}', flush=True)

    # Paired bootstrap grouped by recording (95% CI!) on historical protocol
    print('\n=== PAIRED FILE BOOTSTRAP (n=400, 95% CI, historical 76 spp.) ===', flush=True)
    ref_v7 = prob_store['v7 Triple (P+BN2+C) + geo_hard']
    for cand in [
        'BirdNET+ V3.0 (raw) + geo_hard',
        'v9 Dual Apache (P+BN3) + hard',
        'v9 Dual Apache (P+BN3) + bayes',
        'v9 Triple Apache (P+BN3+C)+bayes',
        'v9 Quad (P+BN3+C+BN2)+bayes',
    ]:
        b = paired_file_bootstrap_ap(ref_v7, prob_store[cand], y_hist_files, n_boot=400, seed=42)
        results['bootstrap_vs_v7'][cand] = b
        print(f'  {cand:34s} vs v7 Triple: delta={b["delta_mean"]:+.4f} CI95=[{b["ci95_low"]:+.4f}, {b["ci95_high"]:+.4f}] P(>0)={b["p_b_better"]:.3f}', flush=True)

    # Ablations: does ConvNeXT or BirdNET 2.4 add statistically significant gain on top of (Perch 2.0 + BirdNET+ 3.0)?
    for a_name, b_name in [
        ('v9 Dual Apache (P+BN3) + bayes', 'v9 Triple Apache (P+BN3+C)+bayes'),
        ('v9 Triple Apache (P+BN3+C)+bayes', 'v9 Quad (P+BN3+C+BN2)+bayes'),
        ('v9 Dual Apache (P+BN3) + hard', 'v9 Dual Apache (P+BN3) + bayes'),
    ]:
        b = paired_file_bootstrap_ap(prob_store[a_name], prob_store[b_name], y_hist_files, n_boot=400, seed=43)
        results['bootstrap_ablations'][f'{b_name} vs {a_name}'] = b
        print(f'  ABLATION {b_name} vs {a_name}: delta={b["delta_mean"]:+.4f} CI95=[{b["ci95_low"]:+.4f}, {b["ci95_high"]:+.4f}] P(>0)={b["p_b_better"]:.3f}', flush=True)

    out_path = V9_DIR / 'report-mexico-799-v9.json'
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved {out_path} in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
