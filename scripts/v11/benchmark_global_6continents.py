"""Paso 2 Mundial — Benchmark Global Sellado en 6 Continentes (0% fuga, 100% Apache 2.0 @ 32 kHz):
Descarga 5 sitios 100% INÉDITOS de WABAD v4 (Zenodo 20513304) cubriendo 5 continentes/biomas:
  - Oceanía     : DEVA  (Nueva Caledonia, -21.59, 165.38, 19 spp., 115.5 MB)
  - Sudamérica  : BMT   (Pantanal Brasil, -16.51, -56.39, 94 spp., 174.6 MB)
  - Asia        : DONG  (Cát Tiên Vietnam, 11.44, 107.40, 61 spp., 268.1 MB)
  - Europa      : BOLIN (Doñana España,    36.99,  -6.44, 42 spp., 280.2 MB)
  - África      : BUR   (Burkina Faso,     12.50,  -1.72, 45 spp., 404.4 MB)
(Más nuestros resultados ya sellados de México 799: 4 sitios, 84 spp., 5.42 h!)

Evalúa el MISMO pipeline global de 11,377 taxones (sin ningún ajuste por sitio/continente!) comparando:
  1. Google Perch 2.0 + GeoV3 (solo)
  2. Cornell BirdNET+ V3.0 + GeoV3 (solo)
  3. v9.0 Dual Apache Lineal + GeoV3 + TempV9
  4. Avescopio v11 Global Noisy-OR Calibrado (8p) + Dense TTA + TempV9 (@0.50)
  5. Avescopio v11 Global Jerárquico (h=0.55, q=0.55, l=0.22)
"""
from pathlib import Path
from math import gcd
import collections, csv, datetime, json, sys, time, urllib.request, zipfile
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v9.eval_utils_v9 import (
    sig_np, logit_np, apply_bayesian_geo_logodds, acoustic_gated_temporal_v9,
)
from scripts.v11.exp1_2_moe_hierarchical_v11 import (
    clean_boxes, FusionNoisyOR, PresenceHead, presence_features_for_rec, full_field_metrics,
)

V11_DIR = ROOT / 'models/sota-v11'
WABAD_DIR = ROOT / 'data/campo-externo/wabad'
TMP_DL = ROOT.parent / 'tmp/wabad_global_eval'

GLOBAL_SITES = [
    ('DEVA',  'Oceanía (Nueva Caledonia)', 'https://zenodo.org/api/records/20513304/files/DEVA.zip/content'),
    ('BMT',   'Sudamérica (Pantanal, Brasil)', 'https://zenodo.org/api/records/20513304/files/BMT.zip/content'),
    ('DONG',  'Asia (Cát Tiên, Vietnam)', 'https://zenodo.org/api/records/20513304/files/DONG.zip/content'),
    ('BOLIN', 'Europa (Doñana, España)', 'https://zenodo.org/api/records/20513304/files/BOLIN.zip/content'),
    ('BUR',   'África (Burkina Faso)', 'https://zenodo.org/api/records/20513304/files/BUR.zip/content'),
]


def download_and_extract(site, url):
    TMP_DL.mkdir(parents=True, exist_ok=True)
    site_dir = TMP_DL / site
    wavs = list(site_dir.rglob('*.wav')) + list(site_dir.rglob('*.WAV')) + list(site_dir.rglob('*.flac'))
    if wavs:
        return sorted(wavs)
    zpath = TMP_DL / f'{site}.zip'
    if not zpath.exists():
        print(f'  Descargando {site}.zip desde Zenodo...', flush=True)
        req = urllib.request.Request(url, headers={'User-Agent': 'Avescopio-Global/11'})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zpath, 'wb') as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    site_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(site_dir)
    wavs = sorted(list(site_dir.rglob('*.wav')) + list(site_dir.rglob('*.WAV')) + list(site_dir.rglob('*.flac')))
    print(f'  Extraído {site}: {len(wavs)} archivos de audio ({zpath.stat().st_size/1e6:.1f} MB zip)', flush=True)
    return wavs


def eval_one_site(site, region_label, url, catalog, synonyms, sess_p, sess_b3, b3_in, b3_pred_n, sess_geo, geo_in, geo_out, m_or, pres_head):
    t0 = time.time()
    print(f'\n=== EVALUANDO CONTINENTE INÉDITO: {site} — {region_label} ===', flush=True)
    wavs = download_and_extract(site, url)
    if not wavs:
        print(f'  [WARN] Sin wavs en {site}', flush=True)
        return None

    # Metadata & annotations
    meta_rows = list(csv.DictReader((WABAD_DIR / 'Metadata.csv').read_text(encoding='latin-1').splitlines()))
    mrow = next(r for r in meta_rows if r['Site ID'].strip().rstrip('*') == site)
    lat, lon = float(mrow['Latitude']), float(mrow['Longitude'])

    cat_map = {x['scientific'].lower(): x['id'] for x in catalog}
    ann_raw = collections.defaultdict(lambda: collections.defaultdict(list))
    ann_stems = set()
    with open(WABAD_DIR / 'Pooled annotations.csv', encoding='latin-1') as f:
        for r in csv.DictReader(f):
            if r['Site'].strip().rstrip('*') != site:
                continue
            stem = Path(r['Recording'].strip()).stem
            ann_stems.add(stem)
            sp = r['Species'].strip().lower()
            cid = cat_map.get(sp, -1)
            if cid < 0 and sp in synonyms:
                cid = cat_map.get(synonyms[sp], -1)
            if cid >= 0:
                ann_raw[stem][cid].append((float(r['Begin_Time_(s)']), float(r['End_Time_(s)'])))

    # Keep only annotated wavs (or all wavs matching WABAD stems, up to 100 for huge sites)
    wav_by_stem = {w.stem: w for w in wavs}
    eval_wavs = [wav_by_stem[s] for s in sorted(ann_stems) if s in wav_by_stem]
    if not eval_wavs:
        # Try case-insensitive match
        wl = {w.stem.lower(): w for w in wavs}
        eval_wavs = [wl[s.lower()] for s in sorted(ann_stems) if s.lower() in wl]
    if not eval_wavs:
        eval_wavs = wavs
    print(f'  {site}: {len(eval_wavs)} grabaciones anotadas | lat={lat:.2f}, lon={lon:.2f}', flush=True)

    # Determine regional evaluation species universe:
    # All global taxa with Geomodel occ >= 0.01 at this site (any season week=-1) UNION all annotated species!
    occ_year = sess_geo.run([geo_out], {geo_in: np.array([[lat, lon, -1.0]], dtype='float32')})[0][0]
    g_all = np.array([x['geo3_idx'] for x in catalog], dtype=np.int64)
    has_g_all = g_all >= 0
    occ_cat = np.where(has_g_all, occ_year[np.maximum(g_all, 0)], 0.0)
    ann_cids = set()
    for d in ann_raw.values():
        ann_cids.update(d.keys())
    univ_ids = sorted(set(np.flatnonzero(occ_cat >= 0.01).tolist()) | ann_cids)
    # Cap distractors at 800 if massive tropical site to keep evaluation fast & comparable to Mexico 799!
    if len(univ_ids) > 850:
        must = sorted(ann_cids)
        others = [i for i in univ_ids if i not in ann_cids]
        others.sort(key=lambda i: -float(occ_cat[i]))
        univ_ids = sorted(must + others[:max(0, 800 - len(must))])

    uid_to_loc = {u: i for i, u in enumerate(univ_ids)}
    C = len(univ_ids)
    p_idx = np.array([catalog[u]['perch_idx'] for u in univ_ids], dtype=np.int64)
    has_p = p_idx >= 0
    b3_idx = np.array([catalog[u]['bn3_idx'] for u in univ_ids], dtype=np.int64)
    g3_idx = np.array([catalog[u]['geo3_idx'] for u in univ_ids], dtype=np.int64)
    has_g = g3_idx >= 0
    print(f'  Universo regional evaluado: {C} especies ({len(ann_cids)} anotadas presentes, {int((~has_p).sum())} solo BN3)', flush=True)

    # Extract dense multi-hop Perch 2.0 (0.75s) + BirdNET+ V3.0 (0.50s) on RTX 5050 GPU!
    st_l, en_l, sil_l, bx_l = [], [], [], []
    pf_p2, pf_bn3, pf_v9, pf_v11, zc_v11_l, packs_l = [], [], [], [], [], []
    geo_cache = {}
    tot_dur = 0.0

    for wi, aud in enumerate(eval_wavs):
        wav, sr = sf.read(str(aud), dtype='float32', always_2d=False)
        if wav.ndim == 2: wav = wav.mean(axis=1)
        if sr != 32000:
            g = gcd(32000, sr)
            wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')
        n = len(wav)
        dur = n / 32000.0
        tot_dur += dur

        starts = np.arange(0.0, max(0.01, dur - 1.5), 1.5, dtype='float32')
        ends = np.minimum(starts + 3.0, dur).astype('float32')
        T = len(starts)
        silent = np.zeros(T, dtype=bool)
        for i, s0 in enumerate(starts):
            a = int(round(float(s0) * 32000))
            seg = wav[a:min(n, a + 96000)]
            if len(seg) < 16000 or float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
                silent[i] = True

        # Week from filename YYYYMMDD if present
        wk = -1
        for tok in aud.stem.split('_'):
            if len(tok) == 8 and tok.isdigit():
                try:
                    dt = datetime.date(int(tok[:4]), int(tok[4:6]), int(tok[6:8]))
                    wk = max(1, min(48, round(dt.timetuple().tm_yday / 365.0 * 48)))
                except ValueError:
                    pass
        if wk not in geo_cache:
            gp = sess_geo.run([geo_out], {geo_in: np.array([[lat, lon, float(wk)]], dtype='float32')})[0][0]
            geo_cache[wk] = np.where(has_g, gp[np.maximum(g3_idx, 0)], 0.5).astype('float32')
        occ = geo_cache[wk]

        # 1. BirdNET+ V3.0 dense 0.50s grid
        k_center = np.round(starts * 2.0).astype(np.int64)
        k_set = set()
        for i in range(T):
            if not silent[i]:
                kc = int(k_center[i]); k_set.add(kc)
                if kc - 1 >= 0: k_set.add(kc - 1)
                if (kc + 1) * 0.50 < dur - 0.50: k_set.add(kc + 1)
        k_list = sorted(k_set); k_pos = {k: j for j, k in enumerate(k_list)}
        K_g = len(k_list)
        b3_gz = np.full((K_g, C), -10.0, dtype='float32')
        for b0 in range(0, K_g, 64):
            ks = k_list[b0:b0 + 64]
            x3 = np.zeros((len(ks), 96000), dtype='float32')
            for j, kv in enumerate(ks):
                a3 = int(round(kv * 0.50 * 32000))
                sa, sb = max(0, a3), min(n, a3 + 96000)
                if sb > sa: x3[j, sa - a3:sa - a3 + (sb - sa)] = wav[sa:sb]
            p_all = sess_b3.run([b3_pred_n], {b3_in: x3})[0][:, b3_idx]
            b3_gz[b0:b0 + len(ks)] = logit_np(p_all, eps=1e-6).astype('float32')

        b3_c = np.full((T, C), -10.0, dtype='float32')
        b3_tta = np.full((T, C), -10.0, dtype='float32')
        for i in range(T):
            if silent[i]: continue
            kc = int(k_center[i]); pc = k_pos[kc]
            pl = k_pos.get(kc - 1, pc); pr = k_pos.get(kc + 1, pc)
            b3_c[i] = b3_gz[pc]
            b3_tta[i] = (b3_gz[pc] + b3_gz[pl] + b3_gz[pr]) / 3.0

        # 2. Perch 2.0 dense 0.75s grid
        q_center = np.round(0.5 * (starts + ends) / 0.75).astype(np.int64)
        q_set = set()
        for i in range(T):
            if not silent[i]:
                qc = int(q_center[i]); q_set.add(qc)
                if qc - 1 >= 0: q_set.add(qc - 1)
                if (qc + 1) * 0.75 < dur: q_set.add(qc + 1)
        q_list = sorted(q_set); q_pos = {q: j for j, q in enumerate(q_list)}
        Q_g = len(q_list)
        p_gz = np.full((Q_g, C), -5.0, dtype='float32')
        for b0 in range(0, Q_g, 32):
            qs = q_list[b0:b0 + 32]
            x5 = np.zeros((len(qs), 160000), dtype='float32')
            for j, qv in enumerate(qs):
                tc = qv * 0.75; a5 = int(round((tc - 2.5) * 32000))
                sa, sb = max(0, a5), min(n, a5 + 160000)
                if sb > sa: x5[j, sa - a5:sa - a5 + (sb - sa)] = wav[sa:sb]
            lp = sess_p.run(['label'], {'inputs': x5})[0]
            p_gz[b0:b0 + len(qs)] = np.where(has_p[None, :], lp[:, np.maximum(p_idx, 0)], -5.0)

        p_c = np.full((T, C), -15.0, dtype='float32')
        p_tta = np.full((T, C), -15.0, dtype='float32')
        for i in range(T):
            if silent[i]: continue
            qc = int(q_center[i]); pc = q_pos[qc]
            pl = q_pos.get(qc - 1, pc); pr = q_pos.get(qc + 1, pc)
            p_c[i] = p_gz[pc] - 9.6
            p_tta[i] = (p_gz[pc] + p_gz[pl] + p_gz[pr]) / 3.0 - 9.6

        # Map annotations to local [0..C-1]
        raw_b = ann_raw.get(aud.stem, {})
        loc_b = {uid_to_loc[cid]: bl for cid, bl in raw_b.items() if cid in uid_to_loc}
        loc_b, _ = clean_boxes(loc_b)
        st_l.append(starts); en_l.append(ends); sil_l.append(silent); bx_l.append(loc_b)

        # Compute all 4 models cleanly!
        # 1) Perch 2.0 + GeoV3 + TempV9
        zp_g = apply_bayesian_geo_logodds(p_c, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        pp2 = acoustic_gated_temporal_v9(zp_g, silent); pp2[silent] = 0.0; pf_p2.append(pp2)

        # 2) BirdNET+ V3.0 + GeoV3 + TempV9
        zb_g = apply_bayesian_geo_logodds(b3_c, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        pbn3 = acoustic_gated_temporal_v9(zb_g, silent); pbn3[silent] = 0.0; pf_bn3.append(pbn3)

        # 3) v9.0 Dual Apache Linear + GeoV3 + TempV9 (with mask for BN3-only birds!)
        z9 = np.where(has_p[None, :], 0.45 * p_c + 0.70 * b3_c, b3_c)
        z9_g = apply_bayesian_geo_logodds(z9, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        pv9 = acoustic_gated_temporal_v9(z9_g, silent); pv9[silent] = 0.0; pf_v9.append(pv9)

        # 4) v11 Global Noisy-OR Calibrado (8p) + Dense TTA + TempV9 (masked for BN3-only!)
        occ_c = np.clip(occ, 1e-3, 1.0 - 1e-3)
        geo_d = np.clip(logit_np(occ_c) - float(logit_np(0.50)), -3.0, 3.0).astype('float32')
        geo_b = np.broadcast_to(geo_d[None, :], (T, C))
        with torch.no_grad():
            z11_dual = m_or(torch.tensor(b3_tta), torch.tensor(p_tta), torch.tensor(geo_b), torch.zeros(1)).numpy()
        # For BN3-only taxa (has_p=False), fall back cleanly to calibrated BN3 + geo (ZERO Perch penalty!)
        z11 = np.where(has_p[None, :], z11_dual, b3_tta + 0.2566 * geo_b)
        pv11 = acoustic_gated_temporal_v9(z11, silent); pv11[silent] = 0.0
        pf_v11.append(pv11)

        # Prepare pack for hierarchical 2-stage decoding
        z11_m = z11.copy(); z11_m[silent] = -20.0
        cand = np.flatnonzero(np.maximum(p_tta.max(0), b3_tta.max(0)) >= -4.2)
        zc_v11_l.append(z11[:, cand])
        packs_l.append({
            'z_b': b3_tta[:, cand], 'z_p': p_tta[:, cand], 'geo': geo_b[:, cand],
            'sim_comb': np.zeros((T, len(cand)), dtype='float32'),
            'silent': silent, 'starts': starts, 'ends': ends, 'cand': cand,
        })

        if (wi + 1) % 25 == 0 or wi + 1 == len(eval_wavs):
            print(f'  [{site}] {wi+1}/{len(eval_wavs)} wavs ({tot_dur/60:.1f} min) en {time.time()-t0:.1f}s', flush=True)

    # Hierarchical 2-stage decoding (h=0.55, q=0.55, l=0.22)
    h_masks = []
    with torch.no_grad():
        for p_mat, zc, pk in zip(pf_v11, zc_v11_l, packs_l):
            sil = pk['silent']; cand = pk['cand']
            mask = (p_mat >= 0.55)
            if len(cand) > 0:
                pf_rec = presence_features_for_rec(zc, pk['sim_comb'], pk['geo'][0], sil)
                q_rc = sig_np(pres_head(torch.tensor(pf_rec, dtype=torch.float32)).numpy())
                admitted = q_rc >= 0.55
                if admitted.any():
                    ev_loc = np.maximum(pk['z_b'], pk['z_p'])
                    mask[:, cand] = mask[:, cand] | (admitted[None, :] & (p_mat[:, cand] >= 0.22) & (ev_loc >= -2.0))
            mask[sil] = False
            h_masks.append(mask)

    res = {
        'site': site, 'region': region_label, 'n_wavs': len(eval_wavs), 'hours': round(tot_dur / 3600.0, 2),
        'n_univ_species': C, 'n_annotated_species': len(ann_cids),
        'models': {
            'Perch 2.0 + GeoV3':                full_field_metrics(pf_p2,  st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'BirdNET+ V3.0 + GeoV3':            full_field_metrics(pf_bn3, st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'v9.0 Dual Apache Lineal':          full_field_metrics(pf_v9,  st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'v11 Global Noisy-OR (@0.50)':      full_field_metrics(pf_v11, st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'v11 Global Jerárquico (h=.55,l=.22)': full_field_metrics(pf_v11, st_l, en_l, bx_l, C, th=0.55, adaptive=True, pred_mask_files=h_masks),
        }
    }
    print(f'--- RESULTADOS SELLADOS {site} ({region_label}, {res["hours"]:.2f} h) ---', flush=True)
    print(f'{"Modelo":36s} | {"AP>=3":>6s} {"R@75":>5s} {"R@80":>5s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} | {"RecR":>5s} {"Exp":>6s} {"Aus":>6s}', flush=True)
    for k, m in res['models'].items():
        exp_s = f'{m["exp_species_hit"]}/{m["exp_species_total"]}'
        print(f'{k:36s} | {m["macro_ap_ge3"]:6.4f} {m["r_at_p75"]:5.3f} {m["r_at_p80"]:5.3f} | '
              f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} | '
              f'{m["rec_sp_recall"]:5.3f} {exp_s:>6s} {m["absent_species_false"]:>3d}/{m["absent_species_total"]}', flush=True)
    return res


def main():
    t0 = time.time()
    catalog = json.loads((V11_DIR / 'avescopio_global_catalog.json').read_text(encoding='utf-8'))
    reconc = json.loads((V11_DIR / 'taxonomic_reconciliation.json').read_text(encoding='utf-8'))
    synonyms = reconc['synonyms_table']

    ck11 = torch.load(V11_DIR / 'avescopio-v11-calibrated-fusion.pt', map_location='cpu', weights_only=False)
    m_or = FusionNoisyOR(); m_or.load_state_dict(ck11['fusion_states']['F3: Noisy-OR Calibrado (8p)']); m_or.eval()
    pres = PresenceHead(); pres.load_state_dict(ck11['pres_state']); pres.eval()

    ort.preload_dlls(cuda=True, cudnn=True)
    provs = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    sess_p = ort.InferenceSession(str(ROOT / 'models/perch-v2/perch-v2-fp32-no-dft.onnx'), providers=provs)
    sess_b3 = ort.InferenceSession(str(ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'), providers=provs)
    b3_in = sess_b3.get_inputs()[0].name
    b3_pred_n = max(sess_b3.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name

    geo_onnx = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'
    sess_geo = ort.InferenceSession(str(geo_onnx), providers=['CPUExecutionProvider'])
    geo_in, geo_out = sess_geo.get_inputs()[0].name, sess_geo.get_outputs()[0].name

    out_path = V11_DIR / 'report-global-6continents.json'
    full_rep = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else {'sites': {}}

    for site, reg, url in GLOBAL_SITES:
        if site in full_rep['sites']:
            print(f'[SKIP] Ya evaluado {site}', flush=True)
            continue
        r = eval_one_site(site, reg, url, catalog, synonyms, sess_p, sess_b3, b3_in, b3_pred_n, sess_geo, geo_in, geo_out, m_or, pres)
        if r:
            full_rep['sites'][site] = r
            out_path.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding='utf-8')

    # Print grand multi-continent macro summary!
    print('\n================ RESUMEN MULTI-CONTINENTE (5 SITIOS GLOBALES 100% INÉDITOS) ================', flush=True)
    model_names = ['Perch 2.0 + GeoV3', 'BirdNET+ V3.0 + GeoV3', 'v9.0 Dual Apache Lineal', 'v11 Global Noisy-OR (@0.50)', 'v11 Global Jerárquico (h=.55,l=.22)']
    summary = {}
    for mn in model_names:
        ms = [full_rep['sites'][s]['models'][mn] for s in full_rep['sites']]
        summary[mn] = {
            'mean_ap': round(float(np.mean([x['macro_ap_ge3'] for x in ms])), 4),
            'mean_r75': round(float(np.mean([x['r_at_p75'] for x in ms])), 4),
            'mean_r80': round(float(np.mean([x['r_at_p80'] for x in ms])), 4),
            'mean_winp': round(float(np.mean([x['win_precision'] for x in ms])), 4),
            'mean_winr': round(float(np.mean([x['win_recall'] for x in ms])), 4),
            'mean_winf1': round(float(np.mean([x['win_f1'] for x in ms])), 4),
            'mean_recr': round(float(np.mean([x['rec_sp_recall'] for x in ms])), 4),
            'total_exp_hit': int(sum(x['exp_species_hit'] for x in ms)),
            'total_exp_tot': int(sum(x['exp_species_total'] for x in ms)),
            'total_aus': int(sum(x['absent_species_false'] for x in ms)),
        }
        sm = summary[mn]
        print(f'{mn:36s} | AP={sm["mean_ap"]:.4f} R@75={sm["mean_r75"]:.3f} R@80={sm["mean_r80"]:.3f} | '
              f'WinP={sm["mean_winp"]:.3f} WinR={sm["mean_winr"]:.3f} WinF1={sm["mean_winf1"]:.3f} | '
              f'RecR={sm["mean_recr"]:.3f} Exp={sm["total_exp_hit"]}/{sm["total_exp_tot"]} Aus={sm["total_aus"]}', flush=True)
    full_rep['macro_summary_5_unseen_continents'] = summary
    out_path.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nGuardado reporte global 6 continentes en {out_path} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
