"""Paso 2 Mundial (P0 Corregido) — Benchmark Global Equitativo en WABAD v4 (100% Apache 2.0 @ 32 kHz):
Correcciones P0 integradas:
  1. Pista TTA equitativa (E00-E08): compara Perch 2.0, BirdNET+ V3.0 y v9 tanto en 1 vista nativa
     como en 3 vistas dense multi-hop TTA frente a v11 (eliminando la asimetría de cómputo).
  2. Agregación anual de 48 semanas en Geomodel V3.0.5 (reemplaza week=-1).
  3. Universo geográfico sin inyección silenciosa del ground truth (`--universe-mode geo48_strict`
     por defecto, o `global_full` sobre los 11,377 taxones), reportando cobertura taxonómica real.
  4. Embeddings reales de Perch 2.0 y BN3 para alimentar `sim_comb` en `PresenceHead` (sin feature muerta).
  5. Presets leídos del checkpoint validado + variante estricta (0 especies nuevas vs h_th) + evaluación
     desacoplada de 3 salidas (ventana, presencia q_rc y máscara binaria).
  6. Manifiesto seguro de grabaciones (sin colisiones de stem, case-insensitive consistente, soporte para
     negativos verificados) e invalidación de caché por hash experimental.
"""
from pathlib import Path
from math import gcd
import argparse
import collections
import csv
import datetime
import json
import sys
import time
import urllib.request
import zipfile

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from avescopio.p0_core import (
    PERCH_TTA_EXCL_RADIUS,
    compute_silent_mask,
    compute_lbo_prototype_sim,
    geo_annual_occurrence,
    geo_logodds_delta,
    experimental_config_hash,
)
from scripts.v9.eval_utils_v9 import (
    sig_np,
    logit_np,
    apply_bayesian_geo_logodds,
    acoustic_gated_temporal_v9,
)
from scripts.v11.exp1_2_moe_hierarchical_v11 import (
    clean_boxes,
    FusionNoisyOR,
    PresenceHead,
    presence_features_for_rec,
    full_field_metrics,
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
        req = urllib.request.Request(url, headers={'User-Agent': 'Mori-Global/11-P0'})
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


def build_site_manifest(wavs, ann_stems_low, include_verified_negatives=False):
    """Construye manifiesto seguro sin colisiones silenciosas de stem y con emparejamiento consistente."""
    wav_by_low = {}
    duplicates = []
    for w in wavs:
        key = w.stem.lower()
        if key in wav_by_low:
            duplicates.append((key, str(wav_by_low[key]), str(w)))
        else:
            wav_by_low[key] = w
    if duplicates:
        raise RuntimeError(f'Colisión de stems duplicados en audios: {duplicates[:5]}')

    matched = [wav_by_low[s] for s in sorted(ann_stems_low) if s in wav_by_low]
    if not matched:
        raise RuntimeError('Ningún archivo de audio coincide con las anotaciones del sitio (abortando evaluación).')

    if include_verified_negatives:
        negatives = [wav_by_low[k] for k in sorted(wav_by_low) if k not in ann_stems_low]
        eval_wavs = matched + negatives
    else:
        negatives = []
        eval_wavs = matched

    return eval_wavs, {
        'total_audio_files': len(wavs),
        'annotated_stems_in_csv': len(ann_stems_low),
        'matched_annotated_files': len(matched),
        'verified_negative_files_included': len(negatives),
    }


def eval_one_site(
    site,
    region_label,
    url,
    catalog,
    synonyms,
    sess_p,
    sess_b3,
    b3_in,
    b3_pred_n,
    b3_emb_n,
    sess_geo,
    geo_in,
    geo_out,
    m_or,
    pres_head,
    preset_inv,
    universe_mode='geo48_strict',
    include_verified_negatives=False,
):
    t0 = time.time()
    print(f'\n=== EVALUANDO SITIO (P0 EQUITATIVO): {site} — {region_label} ===', flush=True)
    wavs = download_and_extract(site, url)
    if not wavs:
        print(f'  [WARN] Sin wavs en {site}', flush=True)
        return None

    meta_rows = list(csv.DictReader((WABAD_DIR / 'Metadata.csv').read_text(encoding='latin-1').splitlines()))
    mrow = next(r for r in meta_rows if r['Site ID'].strip().rstrip('*') == site)
    lat, lon = float(mrow['Latitude']), float(mrow['Longitude'])

    cat_map = {x['scientific'].lower(): x['id'] for x in catalog}
    ann_raw_low = collections.defaultdict(lambda: collections.defaultdict(list))
    ann_stems_low = set()
    unmapped_species = set()
    with open(WABAD_DIR / 'Pooled annotations.csv', encoding='latin-1') as f:
        for r in csv.DictReader(f):
            if r['Site'].strip().rstrip('*') != site:
                continue
            stem_low = Path(r['Recording'].strip()).stem.lower()
            ann_stems_low.add(stem_low)
            sp = r['Species'].strip().lower()
            cid = cat_map.get(sp, -1)
            if cid < 0 and sp in synonyms:
                cid = cat_map.get(synonyms[sp], -1)
            if cid >= 0:
                ann_raw_low[stem_low][cid].append((float(r['Begin_Time_(s)']), float(r['End_Time_(s)'])))
            else:
                unmapped_species.add(sp)

    eval_wavs, manifest_stats = build_site_manifest(wavs, ann_stems_low, include_verified_negatives=include_verified_negatives)
    print(f'  {site}: {len(eval_wavs)} grabaciones ({manifest_stats["matched_annotated_files"]} anotadas, '
          f'{manifest_stats["verified_negative_files_included"]} neg) | lat={lat:.2f}, lon={lon:.2f}', flush=True)

    # P0 fix: 48-week reference aggregation for annual presence (replaces week=-1)
    occ_year = geo_annual_occurrence(sess_geo, geo_in, geo_out, lat, lon, agg='max')
    g_all = np.array([x['geo3_idx'] for x in catalog], dtype=np.int64)
    has_g_all = g_all >= 0
    occ_cat = np.where(has_g_all, occ_year[np.maximum(g_all, 0)], 0.0)
    ann_cids = set()
    for d in ann_raw_low.values():
        ann_cids.update(d.keys())

    if universe_mode == 'global_full':
        univ_ids = list(range(len(catalog)))
    elif universe_mode == 'legacy_gt_union':
        univ_ids = sorted(set(np.flatnonzero(occ_cat >= 0.01).tolist()) | ann_cids)
        if len(univ_ids) > 850:
            must = sorted(ann_cids)
            others = [i for i in univ_ids if i not in ann_cids]
            others.sort(key=lambda i: -float(occ_cat[i]))
            univ_ids = sorted(must + others[:max(0, 800 - len(must))])
    else:
        # geo48_strict: NEVER consults ann_cids to build the candidate species universe!
        univ_ids = sorted(np.flatnonzero(occ_cat >= 0.01).tolist())
        if len(univ_ids) > 850:
            univ_ids = sorted(univ_ids, key=lambda i: -float(occ_cat[i]))[:800]
            univ_ids = sorted(univ_ids)

    uid_to_loc = {u: i for i, u in enumerate(univ_ids)}
    covered_ann = ann_cids & set(univ_ids)
    missed_by_geo = sorted(ann_cids - set(univ_ids))
    C = len(univ_ids)
    p_idx = np.array([catalog[u]['perch_idx'] for u in univ_ids], dtype=np.int64)
    has_p = p_idx >= 0
    b3_idx = np.array([catalog[u]['bn3_idx'] for u in univ_ids], dtype=np.int64)
    g3_idx = np.array([catalog[u]['geo3_idx'] for u in univ_ids], dtype=np.int64)
    has_g = g3_idx >= 0
    print(f'  Universo ({universe_mode}): {C} especies | anotadas cubiertas={len(covered_ann)}/{len(ann_cids)} '
          f'(fuera de geo={len(missed_by_geo)}, sin mapear={len(unmapped_species)})', flush=True)

    st_l, en_l, sil_l, bx_l = [], [], [], []
    # Equal-compute tracks E00..E08
    pf_e00_bn3_1v, pf_e01_p2_1v = [], []
    pf_e04_bn3_tta, pf_e05_p2_tta = [], []
    pf_e06_v9_1v, pf_e06_v9_tta = [], []
    pf_e08_v11_or, zc_v11_l, packs_l = [], [], []
    geo_cache = {}
    tot_dur = 0.0

    b3_outs = [b3_pred_n, b3_emb_n] if b3_emb_n else [b3_pred_n]

    for wi, aud in enumerate(eval_wavs):
        wav, sr = sf.read(str(aud), dtype='float32', always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != 32000:
            g = gcd(32000, sr)
            wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')
        n = len(wav)
        dur = n / 32000.0
        tot_dur += dur

        starts = np.arange(0.0, max(0.01, dur - 1.5), 1.5, dtype='float32')
        ends = np.minimum(starts + 3.0, dur).astype('float32')
        T = len(starts)
        silent = compute_silent_mask(wav, starts, ends, sr=32000)

        wk = -1
        for tok in aud.stem.split('_'):
            if len(tok) == 8 and tok.isdigit():
                try:
                    dt = datetime.date(int(tok[:4]), int(tok[4:6]), int(tok[6:8]))
                    wk = max(1, min(48, round(dt.timetuple().tm_yday / 365.0 * 48)))
                except ValueError:
                    pass
        if wk not in geo_cache:
            if wk <= 0:
                gp = occ_year
            else:
                gp = sess_geo.run([geo_out], {geo_in: np.array([[lat, lon, float(wk)]], dtype='float32')})[0][0]
            geo_cache[wk] = np.where(has_g, gp[np.maximum(g3_idx, 0)], 0.5).astype('float32')
        occ = geo_cache[wk]

        # 1. BirdNET+ V3.0 dense 0.50s grid (+ center embeddings when exposed by ONNX graph)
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
        b3_ge = None
        for b0 in range(0, K_g, 64):
            ks = k_list[b0:b0 + 64]
            x3 = np.zeros((len(ks), 96000), dtype='float32')
            for j, kv in enumerate(ks):
                a3 = int(round(kv * 0.50 * 32000))
                sa, sb = max(0, a3), min(n, a3 + 96000)
                if sb > sa:
                    x3[j, sa - a3:sa - a3 + (sb - sa)] = wav[sa:sb]
            outs = sess_b3.run(b3_outs, {b3_in: x3})
            p_all = outs[0][:, b3_idx]
            b3_gz[b0:b0 + len(ks)] = logit_np(p_all, eps=1e-6).astype('float32')
            if b3_emb_n:
                if b3_ge is None:
                    b3_ge = np.zeros((K_g, outs[1].shape[-1]), dtype='float32')
                b3_ge[b0:b0 + len(ks)] = outs[1]

        b3_c = np.full((T, C), -10.0, dtype='float32')
        b3_tta = np.full((T, C), -10.0, dtype='float32')
        b3_emb = np.zeros((T, b3_ge.shape[-1]), dtype='float32') if b3_ge is not None else None
        for i in range(T):
            if silent[i]:
                continue
            kc = int(k_center[i]); pc = k_pos[kc]
            pl = k_pos.get(kc - 1, pc); pr = k_pos.get(kc + 1, pc)
            b3_c[i] = b3_gz[pc]
            b3_tta[i] = (b3_gz[pc] + b3_gz[pl] + b3_gz[pr]) / 3.0
            if b3_emb is not None:
                b3_emb[i] = b3_ge[pc]

        # 2. Perch 2.0 dense 0.75s grid (+ center 1536-d embeddings for real sim_comb!)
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
        p_ge = np.zeros((Q_g, 1536), dtype='float32')
        for b0 in range(0, Q_g, 32):
            qs = q_list[b0:b0 + 32]
            x5 = np.zeros((len(qs), 160000), dtype='float32')
            for j, qv in enumerate(qs):
                tc = qv * 0.75; a5 = int(round((tc - 2.5) * 32000))
                sa, sb = max(0, a5), min(n, a5 + 160000)
                if sb > sa:
                    x5[j, sa - a5:sa - a5 + (sb - sa)] = wav[sa:sb]
            ep, lp = sess_p.run(['embedding', 'label'], {'inputs': x5})
            p_ge[b0:b0 + len(qs)] = ep
            p_gz[b0:b0 + len(qs)] = np.where(has_p[None, :], lp[:, np.maximum(p_idx, 0)], -5.0)

        p_c = np.full((T, C), -15.0, dtype='float32')
        p_tta = np.full((T, C), -15.0, dtype='float32')
        p_emb = np.zeros((T, 1536), dtype='float32')
        for i in range(T):
            if silent[i]:
                continue
            qc = int(q_center[i]); pc = q_pos[qc]
            pl = q_pos.get(qc - 1, pc); pr = q_pos.get(qc + 1, pc)
            p_c[i] = p_gz[pc] - 9.6
            p_tta[i] = (p_gz[pc] + p_gz[pl] + p_gz[pr]) / 3.0 - 9.6
            p_emb[i] = p_ge[pc]

        raw_b = ann_raw_low.get(aud.stem.lower(), {})
        loc_b = {uid_to_loc[cid]: bl for cid, bl in raw_b.items() if cid in uid_to_loc}
        loc_b, _ = clean_boxes(loc_b)
        st_l.append(starts); en_l.append(ends); sil_l.append(silent); bx_l.append(loc_b)

        # --- Equal-compute tracks E00..E08 (all use excl_radius=PERCH_TTA_EXCL_RADIUS) ---
        # E00: BN3 1-view native
        zb_g_1v = apply_bayesian_geo_logodds(b3_c, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_e00 = acoustic_gated_temporal_v9(zb_g_1v, silent); p_e00[silent] = 0.0; pf_e00_bn3_1v.append(p_e00)

        # E01: Perch 1-view native
        zp_g_1v = apply_bayesian_geo_logodds(p_c, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_e01 = acoustic_gated_temporal_v9(zp_g_1v, silent); p_e01[silent] = 0.0; pf_e01_p2_1v.append(p_e01)

        # E04: BN3 3-view TTA (fair compute parity with v11!)
        zb_g_tta = apply_bayesian_geo_logodds(b3_tta, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_e04 = acoustic_gated_temporal_v9(zb_g_tta, silent); p_e04[silent] = 0.0; pf_e04_bn3_tta.append(p_e04)

        # E05: Perch 3-view TTA (fair compute parity with v11!)
        zp_g_tta = apply_bayesian_geo_logodds(p_tta, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_e05 = acoustic_gated_temporal_v9(zp_g_tta, silent); p_e05[silent] = 0.0; pf_e05_p2_tta.append(p_e05)

        # E06_native & E06_tta: v9 Dual Linear
        z9_1v = apply_bayesian_geo_logodds(np.where(has_p[None, :], 0.45 * p_c + 0.70 * b3_c, b3_c), occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_v9_1v = acoustic_gated_temporal_v9(z9_1v, silent); p_v9_1v[silent] = 0.0; pf_e06_v9_1v.append(p_v9_1v)

        z9_tta = apply_bayesian_geo_logodds(np.where(has_p[None, :], 0.45 * p_tta + 0.70 * b3_tta, b3_tta), occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
        p_v9_tta = acoustic_gated_temporal_v9(z9_tta, silent); p_v9_tta[silent] = 0.0; pf_e06_v9_tta.append(p_v9_tta)

        # E08: v11 Global Noisy-OR (3-view TTA)
        geo_d = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
        geo_b = np.broadcast_to(geo_d[None, :], (T, C))
        with torch.no_grad():
            z11_dual = m_or(torch.tensor(b3_tta), torch.tensor(p_tta), torch.tensor(geo_b), torch.zeros(1)).numpy()
        wg_val = float(m_or.wg.detach().cpu())
        z11 = np.where(has_p[None, :], z11_dual, b3_tta + wg_val * geo_b)
        pv11 = acoustic_gated_temporal_v9(z11, silent); pv11[silent] = 0.0
        pf_e08_v11_or.append(pv11)

        # Real leave-block-out dual-embedding prototype similarity (fixes dead sim_comb=0 bug!)
        p_tta_m = p_tta.copy(); b3_tta_m = b3_tta.copy(); p_tta_m[silent] = -20.0; b3_tta_m[silent] = -20.0
        cand = np.flatnonzero(np.maximum(p_tta_m.max(0), b3_tta_m.max(0)) >= -4.2)
        if len(cand) > 0:
            p_uni_c = np.maximum(sig_np(b3_tta[:, cand]), sig_np(p_tta[:, cand]))
            sim_comb_c = compute_lbo_prototype_sim(p_emb, b3_emb, p_uni_c, silent, excl_radius=PERCH_TTA_EXCL_RADIUS)
        else:
            sim_comb_c = np.zeros((T, 0), dtype='float32')
        zc_v11_l.append(z11[:, cand])
        packs_l.append({
            'z_b': b3_tta[:, cand],
            'z_p': p_tta[:, cand],
            'geo': geo_b[:, cand],
            'sim_comb': sim_comb_c,
            'silent': silent,
            'starts': starts,
            'ends': ends,
            'cand': cand,
        })

        if (wi + 1) % 25 == 0 or wi + 1 == len(eval_wavs):
            print(f'  [{site}] {wi+1}/{len(eval_wavs)} wavs ({tot_dur/60:.1f} min) en {time.time()-t0:.1f}s', flush=True)

    # Hierarchical 2-stage decoding using exact preset stored in checkpoint (no out-of-grid hardcoding!)
    h_th = float(preset_inv['h'])
    q_th = float(preset_inv['q'])
    l_th = float(preset_inv['l'])
    h_masks, h_masks_strict, rec_q_files = [], [], []
    with torch.no_grad():
        for p_mat, zc, pk in zip(pf_e08_v11_or, zc_v11_l, packs_l):
            sil = pk['silent']; cand = pk['cand']
            base_mask = (p_mat >= h_th)
            base_mask[sil] = False
            mask = base_mask.copy()
            mask_strict = base_mask.copy()
            q_full = np.zeros((C,), dtype='float32')
            if len(cand) > 0:
                pf_rec = presence_features_for_rec(zc, pk['sim_comb'], pk['geo'][0], sil, min_sep=PERCH_TTA_EXCL_RADIUS)
                q_rc = sig_np(pres_head(torch.tensor(pf_rec, dtype=torch.float32)).numpy())
                q_full[cand] = q_rc
                ev_loc = np.maximum(pk['z_b'], pk['z_p'])
                loc_ok = (p_mat[:, cand] >= l_th) & ((ev_loc >= -2.0) | (pk['sim_comb'] >= 0.05))
                admitted = q_rc >= q_th
                if admitted.any():
                    mask[:, cand] = mask[:, cand] | (admitted[None, :] & loc_ok)
                admitted_strict = admitted & base_mask[:, cand].any(axis=0)
                if admitted_strict.any():
                    mask_strict[:, cand] = mask_strict[:, cand] | (admitted_strict[None, :] & loc_ok)
            mask[sil] = False
            mask_strict[sil] = False
            h_masks.append(mask)
            h_masks_strict.append(mask_strict)
            rec_q_files.append(q_full)

    res = {
        'site': site,
        'region': region_label,
        'universe_mode': universe_mode,
        'manifest': manifest_stats,
        'n_wavs': len(eval_wavs),
        'hours': round(tot_dur / 3600.0, 2),
        'n_univ_species': C,
        'n_annotated_species_total': len(ann_cids),
        'n_annotated_species_covered': len(covered_ann),
        'n_annotated_species_missed_by_geo': len(missed_by_geo),
        'n_unmapped_species': len(unmapped_species),
        'preset_used': {'h': h_th, 'q': q_th, 'l': l_th},
        'models': {
            'E00: BirdNET+ V3.0 (1-view native)':    full_field_metrics(pf_e00_bn3_1v, st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E01: Perch 2.0 (1-view native)':        full_field_metrics(pf_e01_p2_1v,  st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E04: BirdNET+ V3.0 (3-view TTA)':       full_field_metrics(pf_e04_bn3_tta, st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E05: Perch 2.0 (3-view TTA)':           full_field_metrics(pf_e05_p2_tta,  st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E06: v9.0 Dual Lineal (1-view native)': full_field_metrics(pf_e06_v9_1v,   st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E06_tta: v9.0 Dual Lineal (3-view TTA)': full_field_metrics(pf_e06_v9_tta, st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E08_or: v11 Noisy-OR (3-view TTA)':     full_field_metrics(pf_e08_v11_or,  st_l, en_l, bx_l, C, th=0.50, adaptive=True),
            'E08_hier: v11 Jerárquico (P0 sim_comb)': full_field_metrics(pf_e08_v11_or, st_l, en_l, bx_l, C, th=h_th, adaptive=True, pred_mask_files=h_masks, rec_probs_files=rec_q_files),
            'E08_strict: v11 Jerárquico Estricto':   full_field_metrics(pf_e08_v11_or,  st_l, en_l, bx_l, C, th=h_th, adaptive=True, pred_mask_files=h_masks_strict, rec_probs_files=rec_q_files),
        },
    }
    print(f'--- RESULTADOS P0 {site} ({region_label}, {res["hours"]:.2f} h) ---', flush=True)
    print(f'{"Modelo":40s} | {"AP>=3":>6s} {"R@75":>5s} {"R@80":>5s} | {"WinP":>5s} {"WinR":>5s} {"WinF1":>5s} | {"EvF1":>5s} {"IoU3":>5s} {"Aus":>6s}', flush=True)
    for k, m in res['models'].items():
        print(f'{k:40s} | {m["macro_ap_ge3"]:6.4f} {m["r_at_p75"]:5.3f} {m["r_at_p80"]:5.3f} | '
              f'{m["win_precision"]:5.3f} {m["win_recall"]:5.3f} {m["win_f1"]:5.3f} | '
              f'{m["event_f1"]:5.3f} {m["event_f1_iou03"]:5.3f} {m["absent_species_false"]:>3d}/{m["absent_species_total"]}', flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description='Mori Global P0 Equal-Compute Benchmark (E00-E08)')
    ap.add_argument('--universe-mode', choices=['geo48_strict', 'global_full', 'legacy_gt_union'], default='geo48_strict')
    ap.add_argument('--include-verified-negatives', action='store_true')
    ap.add_argument('--force', action='store_true', help='Ignora caché previa aunque coincida el hash')
    args = ap.parse_args()

    t0 = time.time()
    catalog = json.loads((V11_DIR / 'avescopio_global_catalog.json').read_text(encoding='utf-8'))
    reconc = json.loads((V11_DIR / 'taxonomic_reconciliation.json').read_text(encoding='utf-8'))
    synonyms = reconc['synonyms_table']

    ck11 = torch.load(V11_DIR / 'avescopio-v11-calibrated-fusion.pt', map_location='cpu', weights_only=False)
    m_or = FusionNoisyOR(); m_or.load_state_dict(ck11['fusion_states']['F3: Noisy-OR Calibrado (8p)']); m_or.eval()
    pres = PresenceHead(); pres.load_state_dict(ck11['pres_state']); pres.eval()
    preset_inv = ck11.get('preset_investigador', {'h': 0.58, 'q': 0.55, 'l': 0.25})

    cfg_hash = experimental_config_hash({
        'protocol': 'p0_equal_compute_e00_e08',
        'universe_mode': args.universe_mode,
        'include_verified_negatives': args.include_verified_negatives,
        'excl_radius': PERCH_TTA_EXCL_RADIUS,
        'preset_inv': {k: preset_inv[k] for k in ('h', 'q', 'l')},
        'catalog_sha256': reconc.get('catalog_sha256', ''),
    })

    ort.preload_dlls(cuda=True, cudnn=True)
    provs = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    sess_p = ort.InferenceSession(str(ROOT / 'models/perch-v2/perch-v2-fp32-no-dft.onnx'), providers=provs)
    sess_b3 = ort.InferenceSession(str(ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'), providers=provs)
    b3_in = sess_b3.get_inputs()[0].name
    b3_pred_n = max(sess_b3.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
    b3_emb_n = next((o.name for o in sess_b3.get_outputs() if o.name != b3_pred_n and isinstance(o.shape[-1], int)), None)

    geo_onnx = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'
    sess_geo = ort.InferenceSession(str(geo_onnx), providers=['CPUExecutionProvider'])
    geo_in, geo_out = sess_geo.get_inputs()[0].name, sess_geo.get_outputs()[0].name

    out_path = V11_DIR / f'report-global-p0-{args.universe_mode}.json'
    if out_path.exists() and not args.force:
        cached = json.loads(out_path.read_text(encoding='utf-8'))
        full_rep = cached if cached.get('config_hash') == cfg_hash else {'config_hash': cfg_hash, 'sites': {}}
    else:
        full_rep = {'config_hash': cfg_hash, 'sites': {}}

    for site, reg, url in GLOBAL_SITES:
        if site in full_rep['sites']:
            print(f'[SKIP] Ya evaluado {site} con hash {cfg_hash}', flush=True)
            continue
        r = eval_one_site(
            site, reg, url, catalog, synonyms,
            sess_p, sess_b3, b3_in, b3_pred_n, b3_emb_n,
            sess_geo, geo_in, geo_out, m_or, pres, preset_inv,
            universe_mode=args.universe_mode,
            include_verified_negatives=args.include_verified_negatives,
        )
        if r:
            full_rep['sites'][site] = r
            out_path.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'\n================ RESUMEN P0 EQUITATIVO ({args.universe_mode}, hash={cfg_hash}) ================', flush=True)
    first_site = next(iter(full_rep['sites'].values()))
    model_names = list(first_site['models'].keys())
    summary = {}
    for mn in model_names:
        ms = [full_rep['sites'][s]['models'][mn] for s in full_rep['sites']]
        summary[mn] = {
            'mean_ap': round(float(np.mean([x['macro_ap_ge3'] for x in ms])), 4),
            'mean_ap_micro': round(float(np.mean([x['ap_micro'] for x in ms])), 4),
            'mean_r75': round(float(np.mean([x['r_at_p75'] for x in ms])), 4),
            'mean_r80': round(float(np.mean([x['r_at_p80'] for x in ms])), 4),
            'mean_winp': round(float(np.mean([x['win_precision'] for x in ms])), 4),
            'mean_winr': round(float(np.mean([x['win_recall'] for x in ms])), 4),
            'mean_winf1': round(float(np.mean([x['win_f1'] for x in ms])), 4),
            'mean_evf1': round(float(np.mean([x['event_f1'] for x in ms])), 4),
            'mean_evf1_iou03': round(float(np.mean([x['event_f1_iou03'] for x in ms])), 4),
            'mean_brier': round(float(np.mean([x['brier'] for x in ms])), 6),
            'mean_ece_gt01': round(float(np.mean([x['ece_gt01'] for x in ms])), 6),
            'mean_recr': round(float(np.mean([x['rec_sp_recall'] for x in ms])), 4),
            'total_exp_hit': int(sum(x['exp_species_hit'] for x in ms)),
            'total_exp_tot': int(sum(x['exp_species_total'] for x in ms)),
            'total_aus': int(sum(x['absent_species_false'] for x in ms)),
        }
        sm = summary[mn]
        print(f'{mn:40s} | AP={sm["mean_ap"]:.4f} uAP={sm["mean_ap_micro"]:.4f} R@75={sm["mean_r75"]:.3f} '
              f'WinF1={sm["mean_winf1"]:.3f} EvIoU3={sm["mean_evf1_iou03"]:.3f} Aus={sm["total_aus"]}', flush=True)
    full_rep['macro_summary_5_sites_p0'] = summary
    out_path.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nGuardado reporte P0 en {out_path} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
