"""Avescopio v10 — Extractor de Características Ricas 100% Apache 2.0 @ 32 kHz (GPU RTX 5050):
  1. Multi-Hop Dense TTA:
       - BirdNET+ V3.0 (3.0 s) en rejilla densa de 0.50 s -> center (0.0s), left (-0.50s), right (+0.50s)
       - Perch 2.0 (5.0 s) en rejilla densa de 0.75 s -> center (0.0s), left (-0.75s), right (+0.75s)
  2. Señales completas de confusores (11,725 clases BN3 + 14,795 clases Perch):
       - p_top1_all, p_top2_all (margen competitivo exacto por ventana)
       - b3_top1_bird, b3_top2_bird, b3_max_ia (insectos/anfibios), b3_max_na (antropogénico/geofonía)
  3. Embeddings L2-normalizados duales por ventana:
       - p_emb [T, 1536] FP16 + b3_emb [T, 1280] FP16 (para propagación de prototipos por grabación!)
  4. Separación física estricta:
       - --split americas -> 6 sitios disjuntos NO-México (ARD, CB, CRUZ, DUNAS, PUUL, SPMCO; 379 wavs, 216 spp.)
       - --split mexico   -> 4 sitios SELLADOS de México (SBN, CRAT, QR, MAPIMI; 202 wavs, 799 spp.)
"""
from pathlib import Path
from math import gcd
import argparse, collections, csv, datetime, json, sys, time
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v9.eval_utils_v9 import logit_np

OUT_DIR = ROOT.parent / 'tmp/v10_features'
WABAD_DIR = ROOT / 'data/campo-externo/wabad'
WABAD_AUD = ROOT / 'data/campo-externo/audio/wabad'
WABAD_FEAT = ROOT / 'data/campo-externo/features/wabad'

AMERICAS_SITES = ('ARD', 'CB', 'CRUZ', 'DUNAS', 'PUUL', 'SPMCO')
MEXICO_SITES = ('SBN', 'CRAT', 'QR', 'MAPIMI')


def build_unified_catalog():
    """Catálogo unificado de 939 especies: [0..798] = exactas 799 aves de México, [799..938] = 140 especies extra de Américas."""
    p_lines = (ROOT / 'models/perch-v2/labels.txt').read_text(encoding='utf-8').splitlines()[1:]
    p_map = {l.strip().lower(): i for i, l in enumerate(p_lines)}

    bn3_rows = list(csv.DictReader((ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_Labels.csv').open(encoding='utf-8')))
    bn3_map = {r['scientific_name'].strip().lower(): i for i, r in enumerate(bn3_rows)}
    bn3_groups = np.array([(r.get('taxon_group') or '').strip() for r in bn3_rows])

    geo3_csv = list((ROOT / 'models/birdnet-v3/geomodel').rglob('*Labels*.csv'))[0]
    geo3_rows = list(csv.DictReader(geo3_csv.open(encoding='utf-8')))
    geo3_col = 'scientific_name' if 'scientific_name' in geo3_rows[0] else list(geo3_rows[0].keys())[1]
    geo3_map = {r[geo3_col].strip().lower(): i for i, r in enumerate(geo3_rows)}

    mx799 = json.loads((ROOT / 'models/sota-v9/mexico_799_v9_catalog.json').read_text(encoding='utf-8'))
    catalog = []
    seen = set()
    for sp in mx799:
        sci_l = sp['scientific'].strip().lower()
        seen.add(sci_l)
        catalog.append({
            'scientific': sp['scientific'],
            'perch_idx': int(sp['perch_idx']),
            'bn3_idx': int(sp['bn3_idx']),
            'geo3_idx': int(sp.get('geo3_idx', -1)),
            'is_mx799': True,
        })

    # Add extra annotated species from 6 Americas sites
    extra_spp = set()
    with open(WABAD_DIR / 'Pooled annotations.csv', encoding='latin-1') as f:
        for r in csv.DictReader(f):
            if r['Site'].strip().rstrip('*') in AMERICAS_SITES:
                s = r['Species'].strip().lower()
                if s not in seen and s in p_map and s in bn3_map:
                    extra_spp.add(s)
    for s in sorted(extra_spp):
        catalog.append({
            'scientific': s,
            'perch_idx': int(p_map[s]),
            'bn3_idx': int(bn3_map[s]),
            'geo3_idx': int(geo3_map.get(s, -1)),
            'is_mx799': False,
        })

    return catalog, bn3_groups


def load_wabad_meta_and_boxes(sites, sci_to_idx):
    meta_rows = list(csv.DictReader((WABAD_DIR / 'Metadata.csv').read_text(encoding='latin-1').splitlines()))
    site_loc = {r['Site ID'].strip().rstrip('*'): (float(r['Latitude']), float(r['Longitude']))
                for r in meta_rows if r.get('Latitude')}
    ann = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(WABAD_DIR / 'Pooled annotations.csv', encoding='latin-1') as f:
        for r in csv.DictReader(f):
            site = r['Site'].strip().rstrip('*')
            if site not in sites:
                continue
            sp = r['Species'].strip().lower()
            if sp in sci_to_idx:
                ann[(site, Path(r['Recording'].strip()).stem)][sci_to_idx[sp]].append(
                    (float(r['Begin_Time_(s)']), float(r['End_Time_(s)']))
                )
    return site_loc, ann


def extract_sites(sites, catalog, bn3_groups, n_cat_keep, tag):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_idx = np.array([x['perch_idx'] for x in catalog[:n_cat_keep]], dtype=np.int64)
    b3_idx = np.array([x['bn3_idx'] for x in catalog[:n_cat_keep]], dtype=np.int64)
    g3_idx = np.array([x['geo3_idx'] for x in catalog[:n_cat_keep]], dtype=np.int64)
    has_g3 = g3_idx >= 0
    sci_to_idx = {x['scientific'].strip().lower(): i for i, x in enumerate(catalog[:n_cat_keep])}

    bn3_bird_mask = (bn3_groups == 'Aves')
    bn3_ia_mask = np.isin(bn3_groups, ['Insecta', 'Amphibia'])
    bn3_na_mask = np.isin(bn3_groups, ['Anthropogenic', 'Geophony', 'Music'])

    site_loc, ann = load_wabad_meta_and_boxes(sites, sci_to_idx)

    ort.preload_dlls(cuda=True, cudnn=True)
    provs = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    sess_p = ort.InferenceSession(str(ROOT / 'models/perch-v2/perch-v2-fp32-no-dft.onnx'), providers=provs)
    sess_b3 = ort.InferenceSession(str(ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'), providers=provs)
    b3_in = sess_b3.get_inputs()[0].name
    b3_pred_n = max(sess_b3.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
    b3_emb_n = min(sess_b3.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 999999).name

    geo_onnx = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'
    sess_geo = ort.InferenceSession(str(geo_onnx), providers=['CPUExecutionProvider'])
    geo_in, geo_out = sess_geo.get_inputs()[0].name, sess_geo.get_outputs()[0].name
    geo_cache = {}

    def get_occ(lat, lon, wk):
        k = (round(lat, 4), round(lon, 4), int(wk))
        if k not in geo_cache:
            p = sess_geo.run([geo_out], {geo_in: np.array([[k[0], k[1], float(k[2])]], dtype='float32')})[0][0]
            geo_cache[k] = np.where(has_g3, p[np.maximum(g3_idx, 0)], 0.5).astype('float32')
        return geo_cache[k]

    for site in sites:
        out_site = OUT_DIR / f'{tag}_{site}.npz'
        if out_site.exists():
            print(f'  [SKIP] Ya existe {out_site.name}', flush=True)
            continue
        t0 = time.time()
        lat, lon = site_loc[site]
        # Prefer existing feature window grids (exact match to sealed benchmarks!); fallback to wavs
        feat_dir = WABAD_FEAT / site
        wavs = sorted((WABAD_AUD / site).glob('*.wav'))

        recs = []
        for wi, aud in enumerate(wavs):
            stem = aud.stem
            wav, sr = sf.read(str(aud), dtype='float32', always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            if sr != 32000:
                g = gcd(32000, sr)
                wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')
            n = len(wav)
            dur = n / 32000.0

            f_npz = feat_dir / f'{stem}.npz'
            if f_npz.exists():
                fd = np.load(f_npz)
                starts = fd['start'].astype('float32')
                ends = fd['end'].astype('float32')
                silent = fd['silent'].astype(bool)
            else:
                # Standard 3.0s window, 1.5s hop matching WABAD features
                starts = np.arange(0.0, max(0.01, dur - 1.5), 1.5, dtype='float32')
                ends = np.minimum(starts + 3.0, dur).astype('float32')
                silent = np.zeros(len(starts), dtype=bool)
                for i, s0 in enumerate(starts):
                    a = int(round(float(s0) * 32000))
                    seg = wav[a:min(n, a + 96000)]
                    if len(seg) < 16000 or float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
                        silent[i] = True

            T = len(starts)
            C = n_cat_keep

            # --- 1. BirdNET+ V3.0 on uniform 0.50s dense grid ---
            # Grid index k corresponds to start_time = k * 0.50s; standard window i (starts[i] ~ 1.5*i) maps to k = round(starts[i]*2)
            k_center = np.round(starts * 2.0).astype(np.int64)
            k_needed = set()
            for i in range(T):
                if not silent[i]:
                    kc = int(k_center[i])
                    k_needed.add(kc)
                    if kc - 1 >= 0:
                        k_needed.add(kc - 1)
                    if (kc + 1) * 0.50 < dur - 0.50:
                        k_needed.add(kc + 1)
            k_list = sorted(k_needed)
            k_to_pos = {k: j for j, k in enumerate(k_list)}
            K = len(k_list)

            b3_grid_z = np.full((K, C), -10.0, dtype='float32')
            b3_grid_emb = np.zeros((K, 1280), dtype='float16')
            b3_grid_t1b = np.full(K, -10.0, dtype='float16')
            b3_grid_t2b = np.full(K, -10.0, dtype='float16')
            b3_grid_ia = np.full(K, -10.0, dtype='float16')
            b3_grid_na = np.full(K, -10.0, dtype='float16')

            for b0 in range(0, K, 64):
                ks = k_list[b0:b0 + 64]
                B = len(ks)
                x3 = np.zeros((B, 96000), dtype='float32')
                for j, kv in enumerate(ks):
                    a3 = int(round(kv * 0.50 * 32000))
                    sa, sb = max(0, a3), min(n, a3 + 96000)
                    if sb > sa:
                        x3[j, sa - a3:sa - a3 + (sb - sa)] = wav[sa:sb]
                p_all, emb_all = sess_b3.run([b3_pred_n, b3_emb_n], {b3_in: x3})
                z_all = logit_np(p_all, eps=1e-6).astype('float32')
                b3_grid_z[b0:b0 + B] = z_all[:, b3_idx]
                enorm = np.linalg.norm(emb_all, axis=1, keepdims=True) + 1e-8
                b3_grid_emb[b0:b0 + B] = (emb_all / enorm).astype('float16')
                # Top-2 bird logits across ALL 10,258 bird classes
                zb = z_all[:, bn3_bird_mask]
                t2 = np.partition(zb, -2, axis=1)[:, -2:]
                b3_grid_t1b[b0:b0 + B] = t2.max(axis=1).astype('float16')
                b3_grid_t2b[b0:b0 + B] = t2.min(axis=1).astype('float16')
                b3_grid_ia[b0:b0 + B] = z_all[:, bn3_ia_mask].max(axis=1).astype('float16')
                b3_grid_na[b0:b0 + B] = z_all[:, bn3_na_mask].max(axis=1).astype('float16')

            # Assemble per-window BN3 tensors
            b3_c = np.full((T, C), -10.0, dtype='float16')
            b3_l = np.full((T, C), -10.0, dtype='float16')
            b3_r = np.full((T, C), -10.0, dtype='float16')
            b3_emb = np.zeros((T, 1280), dtype='float16')
            b3_t1b = np.full(T, -10.0, dtype='float16')
            b3_t2b = np.full(T, -10.0, dtype='float16')
            b3_ia = np.full(T, -10.0, dtype='float16')
            b3_na = np.full(T, -10.0, dtype='float16')
            for i in range(T):
                if silent[i]:
                    continue
                kc = int(k_center[i])
                pc = k_to_pos[kc]
                pl = k_to_pos.get(kc - 1, pc)
                pr = k_to_pos.get(kc + 1, pc)
                b3_c[i] = b3_grid_z[pc].astype('float16')
                b3_l[i] = b3_grid_z[pl].astype('float16')
                b3_r[i] = b3_grid_z[pr].astype('float16')
                b3_emb[i] = b3_grid_emb[pc]
                b3_t1b[i] = b3_grid_t1b[pc]
                b3_t2b[i] = b3_grid_t2b[pc]
                b3_ia[i] = b3_grid_ia[pc]
                b3_na[i] = b3_grid_na[pc]

            # --- 2. Perch 2.0 on 0.75s half-hop dense grid ---
            # Standard center tc = 0.5*(starts[i]+ends[i]); half-hop index q = round(tc / 0.75)
            q_center = np.round(0.5 * (starts + ends) / 0.75).astype(np.int64)
            q_needed = set()
            for i in range(T):
                if not silent[i]:
                    qc = int(q_center[i])
                    q_needed.add(qc)
                    if qc - 1 >= 0:
                        q_needed.add(qc - 1)
                    if (qc + 1) * 0.75 < dur:
                        q_needed.add(qc + 1)
            q_list = sorted(q_needed)
            q_to_pos = {q: j for j, q in enumerate(q_list)}
            Q = len(q_list)

            p_grid_z = np.full((Q, C), -5.0, dtype='float32')
            p_grid_emb = np.zeros((Q, 1536), dtype='float16')
            p_grid_t1 = np.full(Q, -5.0, dtype='float16')
            p_grid_t2 = np.full(Q, -5.0, dtype='float16')

            for b0 in range(0, Q, 32):
                qs = q_list[b0:b0 + 32]
                B = len(qs)
                x5 = np.zeros((B, 160000), dtype='float32')
                for j, qv in enumerate(qs):
                    tc = qv * 0.75
                    a5 = int(round((tc - 2.5) * 32000))
                    sa, sb = max(0, a5), min(n, a5 + 160000)
                    if sb > sa:
                        x5[j, sa - a5:sa - a5 + (sb - sa)] = wav[sa:sb]
                emb_p, log_p = sess_p.run(['embedding', 'label'], {'inputs': x5})
                p_grid_z[b0:b0 + B] = log_p[:, p_idx]
                enorm = np.linalg.norm(emb_p, axis=1, keepdims=True) + 1e-8
                p_grid_emb[b0:b0 + B] = (emb_p / enorm).astype('float16')
                t2 = np.partition(log_p, -2, axis=1)[:, -2:]
                p_grid_t1[b0:b0 + B] = t2.max(axis=1).astype('float16')
                p_grid_t2[b0:b0 + B] = t2.min(axis=1).astype('float16')

            p_c = np.full((T, C), -5.0, dtype='float16')
            p_l = np.full((T, C), -5.0, dtype='float16')
            p_r = np.full((T, C), -5.0, dtype='float16')
            p_emb = np.zeros((T, 1536), dtype='float16')
            p_t1 = np.full(T, -5.0, dtype='float16')
            p_t2 = np.full(T, -5.0, dtype='float16')
            for i in range(T):
                if silent[i]:
                    continue
                qc = int(q_center[i])
                pc = q_to_pos[qc]
                pl = q_to_pos.get(qc - 1, pc)
                pr = q_to_pos.get(qc + 1, pc)
                p_c[i] = p_grid_z[pc].astype('float16')
                p_l[i] = p_grid_z[pl].astype('float16')
                p_r[i] = p_grid_z[pr].astype('float16')
                p_emb[i] = p_grid_emb[pc]
                p_t1[i] = p_grid_t1[pc]
                p_t2[i] = p_grid_t2[pc]

            # Week from filename YYYYMMDD
            wk = 20
            for tok in stem.split('_'):
                if len(tok) == 8 and tok.isdigit():
                    try:
                        dt = datetime.date(int(tok[:4]), int(tok[4:6]), int(tok[6:8]))
                        wk = max(1, min(48, round(dt.timetuple().tm_yday / 365.0 * 48)))
                    except ValueError:
                        pass
            occ = get_occ(lat, lon, wk)

            recs.append({
                'site': site, 'stem': stem, 'lat': lat, 'lon': lon, 'week': wk,
                'starts': starts, 'ends': ends, 'silent': silent, 'occ': occ.astype('float16'),
                'boxes': dict(ann.get((site, stem), {})),
                'b3_c': b3_c, 'b3_l': b3_l, 'b3_r': b3_r, 'b3_emb': b3_emb,
                'b3_t1b': b3_t1b, 'b3_t2b': b3_t2b, 'b3_ia': b3_ia, 'b3_na': b3_na,
                'p_c': p_c, 'p_l': p_l, 'p_r': p_r, 'p_emb': p_emb, 'p_t1': p_t1, 'p_t2': p_t2,
            })
            if (wi + 1) % 25 == 0 or wi + 1 == len(wavs):
                print(f'  [{tag}/{site}] {wi+1}/{len(wavs)} wavs en {time.time()-t0:.1f}s', flush=True)

        # Save per-site npz cleanly
        keys = list(recs[0].keys())
        save_d = {k: np.array([r[k] for r in recs], dtype=object) for k in keys}
        np.savez_compressed(out_site, **save_d)
        print(f'  Guardado {out_site.name} ({out_site.stat().st_size/1e6:.1f} MB) en {time.time()-t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['americas', 'mexico', 'all'], default='all')
    args = ap.parse_args()
    catalog, bn3_groups = build_unified_catalog()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'v10_unified_catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Catálogo v10 listo: {len(catalog)} spp (799 México + {len(catalog)-799} Américas extra)', flush=True)

    if args.split in ('americas', 'all'):
        extract_sites(AMERICAS_SITES, catalog, bn3_groups, len(catalog), 'americas')
    if args.split in ('mexico', 'all'):
        extract_sites(MEXICO_SITES, catalog, bn3_groups, 799, 'mexico')


if __name__ == '__main__':
    main()
