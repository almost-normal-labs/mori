"""End-to-end local GPU runner for Mori v12 full WABAD v4 training & 5-continent evaluation.

Stages (--stage):
  download : Verify/download Perch 2.0, BirdNET+ V3.0, GeoModel V3.0.5, and all 11 WABAD v4 sites.
  extract  : Reconcile v12 catalog and extract FP16 feature caches + labels for all recordings (resumable).
  train    : Run full OOF training (site + continent, 5 folds, 2 inner folds, 3 seeds) on CUDA.
  eval     : Run equal-TTA 5-continent P0 evaluation (AP>=3, uAP, R@P75/80, WinF1, Event-F1, RecAP, Brier, Aus).
  all      : Run all 4 stages sequentially.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from math import gcd
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote
import zipfile

ROOT = Path(__file__).resolve().parents[2]
LOCAL_ROOT = ROOT / ".v12_local"
PYDEPS = LOCAL_ROOT / "pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Register PyTorch bundled CUDA/cuDNN DLLs before importing onnxruntime so CUDAExecutionProvider works on Windows
def _init_gpu_dlls():
    import torch
    _torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if _torch_lib.is_dir():
        os.add_dll_directory(str(_torch_lib))
        os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    return torch

TRAIN_SITES = {
    "ARD":   "SA",  # Argentina
    "DUNAS": "SA",  # Brazil
    "SPMCO": "SA",  # Colombia
    "CRUZ":  "NA",  # Costa Rica
    "CB":    "NA",  # Canada
    "PUUL":  "OC",  # Hawaii
}
TEST_SITES = {
    "DEVA":  "OC",  # New Caledonia
    "BMT":   "SA",  # Pantanal, Brazil
    "DONG":  "AS",  # Vietnam
    "BOLIN": "EU",  # Donana, Spain
    "BUR":   "AF",  # Burkina Faso
}
ALL_SITES = {**TRAIN_SITES, **TEST_SITES}

MODELS_DIR = LOCAL_ROOT / "models"
WABAD_DIR = LOCAL_ROOT / "wabad"
CACHE_DIR = LOCAL_ROOT / "feature_cache"
LABELS_DIR = LOCAL_ROOT / "labels_completo"
TRAIN_OUT = LOCAL_ROOT / "train_v12_completo"
DATASET_JSON = LOCAL_ROOT / "dataset_v12_completo.json"
TEST_RECORDS_JSON = LOCAL_ROOT / "test_records_v12_completo.json"
CATALOG_JSON = LOCAL_ROOT / "v12_canonical_catalog.json"


def verify_hash(path: Path, alg: str, expected: str):
    h = hashlib.new(alg)
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    got = h.hexdigest()
    if got != expected:
        raise AssertionError(f"{alg} mismatch en {path.name}: {got} != {expected}")


def download_verified(url: str, dst: Path, alg: str | None = None, expected: str | None = None, retries: int = 5) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        if alg is None:
            print(f"  OK (cache) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            return dst
        try:
            verify_hash(dst, alg, expected)
            print(f"  OK (verificado) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            return dst
        except AssertionError:
            dst.unlink()
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        print(f"  Descargando {dst.name} (intento {attempt}/{retries})...", flush=True)
        res = subprocess.run(
            ["curl.exe", "-fL", "-sS", "--retry", "3", "--retry-delay", "3", "-o", str(part), url],
            check=False,
        )
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            if alg is not None:
                verify_hash(part, alg, expected)
            part.replace(dst)
            print(f"  OK {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            return dst
        wait = min(30, 3 * attempt)
        print(f"    Error HTTP {res.returncode}, reintentando en {wait}s...", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"No se pudo descargar {url}")


def stage_download():
    print("\n=== [1/4] DESCARGA DE MODELOS Y WABAD v4 ===", flush=True)
    for d in (MODELS_DIR, WABAD_DIR, CACHE_DIR, LABELS_DIR, TRAIN_OUT):
        d.mkdir(parents=True, exist_ok=True)

    perch_dir = MODELS_DIR / "perch-v2"
    download_verified(
        "https://huggingface.co/tphakala/Perch-v2/resolve/main/perch-v2-fp32-no-dft.onnx",
        perch_dir / "perch-v2-fp32-no-dft.onnx",
        "sha256", "4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017",
    )
    download_verified(
        "https://huggingface.co/tphakala/Perch-v2/resolve/main/labels.txt",
        perch_dir / "labels.txt",
        "sha256", "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057",
    )

    bn3_dir = MODELS_DIR / "birdnet-v3"
    download_verified(
        "https://zenodo.org/api/records/24362980/files/BirdNET+_V3.0_Global_12K_Labels.csv/content",
        bn3_dir / "BirdNET+_V3.0_Global_12K_Labels.csv",
        "md5", "bb25847af8a581e1382081382f01e762",
    )
    download_verified(
        "https://zenodo.org/api/records/24362980/files/BirdNET+_V3.0_Global_12K_FP32.onnx/content",
        bn3_dir / "BirdNET+_V3.0_Global_12K_FP32.onnx",
        "md5", "07c6b4948d7b7bd1e963dcbd03aa7afa",
    )
    geo_zip = download_verified(
        "https://zenodo.org/api/records/24362980/files/BirdNET+_Geomodel_V3.0.5_Global_14K.zip/content",
        bn3_dir / "BirdNET+_Geomodel_V3.0.5_Global_14K.zip",
        "md5", "d30b7f51ad301889ab193a384c72f1a1",
    )
    geo_dir = bn3_dir / "geomodel"
    if not list(geo_dir.rglob("*_FP32.onnx")):
        geo_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(geo_zip) as zf:
            zf.extractall(geo_dir)

    zenodo_wabad = "https://zenodo.org/api/records/20513304/files"
    download_verified(f"{zenodo_wabad}/Metadata.csv/content", WABAD_DIR / "Metadata.csv")
    download_verified(f"{zenodo_wabad}/{quote('Pooled annotations.csv')}/content", WABAD_DIR / "Pooled annotations.csv")

    for site in ALL_SITES:
        sdir = WABAD_DIR / site
        wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        if wavs:
            print(f"  OK (extraido) {site:6s}: {len(wavs)} audios", flush=True)
            continue
        zpath = download_verified(f"{zenodo_wabad}/{site}.zip/content", WABAD_DIR / f"{site}.zip")
        sdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(sdir)
        zpath.unlink(missing_ok=True)
        wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        print(f"  Descomprimido {site:6s}: {len(wavs)} audios", flush=True)


def _ort_providers(ort) -> list[str]:
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def stage_extract(batch_extract: int = 16):
    print("\n=== [2/4] EXTRACCION DE FEATURES EN GPU (RESUMIBLE) ===", flush=True)
    _init_gpu_dlls()
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    from scipy.signal import resample_poly
    from avescopio.p0_core import geo_annual_occurrence
    from avescopio.v12_model import taxon_key
    from scripts.v9.eval_utils_v9 import label_windows_from_boxes
    from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
    from scripts.v12.birdcode_adapter import SR
    from scripts.v12.build_v12_catalog import reconcile_v12_catalog
    from scripts.v12.extract_v12_features import extract_recording, file_digest
    perch_onnx = MODELS_DIR / "perch-v2" / "perch-v2-fp32-no-dft.onnx"
    perch_labels_p = MODELS_DIR / "perch-v2" / "labels.txt"
    bn3_onnx = MODELS_DIR / "birdnet-v3" / "BirdNET+_V3.0_Global_12K_FP32.onnx"
    bn3_labels_p = MODELS_DIR / "birdnet-v3" / "BirdNET+_V3.0_Global_12K_Labels.csv"
    geo_dir = MODELS_DIR / "birdnet-v3" / "geomodel"
    geo_onnx = sorted(geo_dir.rglob("*_FP32.onnx"))[0]
    geo_labels_p = sorted(geo_dir.rglob("*Labels*.csv"))[0]

    perch_labels = [l.strip() for l in perch_labels_p.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    with bn3_labels_p.open(encoding="utf-8") as f:
        first = f.readline(); delim = ";" if first.count(";") > first.count(",") else ","
        f.seek(0)
        bn3_rows = list(csv.DictReader(f, delimiter=delim))
    with geo_labels_p.open(encoding="utf-8") as f:
        first = f.readline(); delim = ";" if first.count(";") > first.count(",") else ","
        f.seek(0)
        g_rows = list(csv.DictReader(f, delimiter=delim))
    g_col = "scientific_name" if "scientific_name" in g_rows[0] else list(g_rows[0].keys())[1]
    geo3_map = {r[g_col].strip(): i for i, r in enumerate(g_rows)}
    reconc_v11 = json.loads((ROOT / "models/sota-v11/taxonomic_reconciliation.json").read_text(encoding="utf-8"))
    synonyms = dict(reconc_v11.get("synonyms_table", {}))
    catalog = reconcile_v12_catalog(perch_labels, bn3_rows, [], geo3_map, synonyms)
    CATALOG_JSON.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    print(f"Catálogo canónico v12: {len(catalog):,} taxones", flush=True)

    meta_rows = list(csv.DictReader((WABAD_DIR / "Metadata.csv").read_text(encoding="latin-1").splitlines()))
    site_coords = {r["Site ID"].strip().rstrip("*"): (float(r["Latitude"]), float(r["Longitude"])) for r in meta_rows}
    cat_by_key = {taxon_key(r["scientific"]): r["id"] for r in catalog}
    syn_low = {taxon_key(k): taxon_key(v) for k, v in synonyms.items() if isinstance(v, str)}

    ann_by_site = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    with (WABAD_DIR / "Pooled annotations.csv").open(encoding="latin-1") as f:
        for r in csv.DictReader(f):
            st = r["Site"].strip().rstrip("*")
            if st not in ALL_SITES:
                continue
            stem = Path(r["Recording"].strip()).stem.lower()
            sp = taxon_key(r["Species"])
            cid = cat_by_key.get(sp, cat_by_key.get(syn_low.get(sp, ""), -1))
            if cid >= 0:
                ann_by_site[st][stem][cid].append((float(r["Begin_Time_(s)"]), float(r["End_Time_(s)"])))

    train_ann_ids = set()
    for st in TRAIN_SITES:
        for d in ann_by_site[st].values():
            train_ann_ids.update(d.keys())

    geo_sess = ort.InferenceSession(str(geo_onnx), providers=["CPUExecutionProvider"])
    g_in, g_out = geo_sess.get_inputs()[0].name, geo_sess.get_outputs()[0].name
    g_idx_all = np.array([r["geo3_idx"] for r in catalog], dtype=np.int64)
    has_g_all = g_idx_all >= 0
    geo_union = set()
    for st in ALL_SITES:
        lat, lon = site_coords[st]
        occ_y = geo_annual_occurrence(geo_sess, g_in, g_out, lat, lon, agg="max")
        occ_c = np.where(has_g_all, occ_y[np.maximum(g_idx_all, 0)], 0.0)
        geo_union.update(np.flatnonzero(occ_c >= 0.01).tolist())
    del geo_sess

    frozen_cols = sorted(train_ann_ids | geo_union)
    if len(frozen_cols) > 1500:
        rest = [c for c in frozen_cols if c not in train_ann_ids]
        frozen_cols = sorted(list(train_ann_ids) + rest[:max(0, 1500 - len(train_ann_ids))])
    col_to_loc = {cid: i for i, cid in enumerate(frozen_cols)}
    print(f"Columnas congeladas: {len(frozen_cols)} especies", flush=True)

    providers = _ort_providers(ort)
    print(f"ONNX Runtime providers: {providers}", flush=True)

    # Create each ONNX session ONCE and reuse across all recordings (saves ~2.5h of reload overhead on RTX 5050 8.5GB)
    try:
        perch_sess = ort.InferenceSession(str(perch_onnx), providers=providers)
        bn3_sess = ort.InferenceSession(str(bn3_onnx), providers=providers)
        print(f"  Sesiones CUDA listas -> Perch: {perch_sess.get_providers()} | BN3: {bn3_sess.get_providers()}", flush=True)
    except Exception as exc:
        print(f"  [AVISO] CUDA ORT falló ({exc}), usando CPUExecutionProvider", flush=True)
        providers = ["CPUExecutionProvider"]
        perch_sess = ort.InferenceSession(str(perch_onnx), providers=providers)
        bn3_sess = ort.InferenceSession(str(bn3_onnx), providers=providers)
    geo_sess_live = ort.InferenceSession(str(geo_onnx), providers=["CPUExecutionProvider"])

    model_ids = {"perch": file_digest(perch_onnx), "bn3": file_digest(bn3_onnx), "geo3": file_digest(geo_onnx)}
    factories = {
        "perch": lambda: perch_sess,
        "bn3":   lambda: bn3_sess,
        "geo3":  lambda: geo_sess_live,
    }

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    train_records, test_records = [], []
    t_all = time.perf_counter()

    for site, continent in ALL_SITES.items():
        lat, lon = site_coords[site]
        sdir = WABAD_DIR / site
        wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        wav_by_low = {w.stem.lower(): w for w in wavs}
        stems = [s for s in sorted(ann_by_site[site]) if s in wav_by_low]
        t_site = time.perf_counter()
        print(f"\n[{site} ({continent})] Extrayendo {len(stems)} grabaciones...", flush=True)
        for idx, stem in enumerate(stems, 1):
            wav, sr = sf.read(str(wav_by_low[stem]), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != SR:
                d = gcd(sr, SR)
                wav = resample_poly(wav, SR // d, sr // d).astype("float32")
            cache_path = extract_recording(
                wav, catalog, CACHE_DIR, factories, model_ids, lat, lon,
                hop=1.5, bn3_window_sec=3.0, batch_size=batch_extract, block=128,
            )
            grid = np.load(cache_path / "grid.npz")
            starts_s = grid["starts"].astype("float32") / SR
            ends_s = grid["ends"].astype("float32") / SR
            loc_boxes = {col_to_loc[cid]: bl for cid, bl in ann_by_site[site][stem].items() if cid in col_to_loc}
            loc_boxes, _ = clean_boxes(loc_boxes)
            y_mat = label_windows_from_boxes(starts_s, ends_s, loc_boxes, len(frozen_cols), adaptive=True).astype("float32")
            lbl_path = LABELS_DIR / f"{site}_{stem}.npy"
            np.save(lbl_path, y_mat)
            entry = {
                "site": site, "continent": continent, "stem": stem,
                "cache": str(cache_path), "labels": str(lbl_path),
                "boxes": {str(k): v for k, v in loc_boxes.items()},
            }
            if site in TRAIN_SITES:
                train_records.append(entry)
            else:
                test_records.append(entry)
            if idx % 10 == 0 or idx == len(stems):
                dt = time.perf_counter() - t_site
                print(f"  {site}: {idx}/{len(stems)} ({dt:.1f}s, {dt/idx:.2f}s/wav)", flush=True)

    DATASET_JSON.write_text(json.dumps({
        "columns": frozen_cols,
        "records": [{"site": r["site"], "continent": r["continent"], "cache": r["cache"], "labels": r["labels"]} for r in train_records],
    }, indent=2), encoding="utf-8")
    TEST_RECORDS_JSON.write_text(json.dumps({"columns": frozen_cols, "records": test_records}, indent=2), encoding="utf-8")
    print(f"\nExtracción completa en {(time.perf_counter()-t_all)/60:.1f} min: "
          f"{len(train_records)} entrenamiento | {len(test_records)} prueba reservada.", flush=True)


def stage_train(epochs: int = 8, folds: int = 5, inner_folds: int = 2, batch: int = 512, protocols: list[str] | None = None):
    print("\n=== [3/4] ENTRENAMIENTO COMPLETO MORI v12 EN RTX 5050 ===", flush=True)
    torch = _init_gpu_dlls()
    protos = protocols or ["site", "continent"]
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/v12/train_v12_oof.py"),
        str(DATASET_JSON), str(TRAIN_OUT),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--epochs", str(epochs),
        "--folds", str(folds),
        "--inner-folds", str(inner_folds),
        "--batch", str(batch),
        "--protocols", *protos,
        "--seeds", "7", "19", "42",
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{PYDEPS}{os.pathsep}{ROOT}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"train_v12_oof.py falló con código {ret}")


def stage_eval():
    print("\n=== [4/4] EVALUACION OFICIAL 5 SITIOS RESERVADOS (TTA EQUIPARADA) ===", flush=True)
    torch = _init_gpu_dlls()
    import numpy as np
    from avescopio.p0_core import fuse_noisy_or_np, geo_logodds_delta
    from scripts.v9.eval_utils_v9 import acoustic_gated_temporal_v9, apply_bayesian_geo_logodds
    from scripts.v11.exp1_2_moe_hierarchical_v11 import full_field_metrics
    from scripts.v12.birdcode_adapter import SR
    from scripts.v12.extract_v12_features import load_cache
    from scripts.v12.train_v12_oof import predict_site
    tr = json.loads(TEST_RECORDS_JSON.read_text(encoding="utf-8"))
    frozen_cols = tr["columns"]
    test_records = tr["records"]
    v11_params = json.loads((ROOT / "models/sota-v11/v11_fusion_params.json").read_text(encoding="utf-8"))
    ckpt_v12 = TRAIN_OUT / "mori-v12-p1.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    models_order = [
        "Perch 2.0 (3-view TTA)",
        "BirdNET+ V3.0 (3-view TTA)",
        "v9 Dual Lineal (3-view TTA)",
        "v11 Noisy-OR (3-view TTA)",
        "Mori v12 (inductive)",
        "Mori v12 (adaptive)",
    ]

    site_reports = {}
    for site in TEST_SITES:
        s_recs = [r for r in test_records if r["site"] == site]
        if not s_recs:
            continue
        starts_l, ends_l, boxes_l = [], [], []
        preds_by_model = {m: [] for m in models_order}

        v12_rows = [{"site": site, "cache": r["cache"]} for r in s_recs]
        preds_by_model["Mori v12 (inductive)"] = predict_site(v12_rows, ckpt_v12, device=device, preset="inductive")
        preds_by_model["Mori v12 (adaptive)"] = predict_site(v12_rows, ckpt_v12, device=device, preset="adaptive")

        for r in s_recs:
            d = load_cache(r["cache"], frozen_cols)
            sil = d["silent"].astype(bool)
            occ = np.where(d["has_geo3"], d["occurrence"], 0.5).astype("float32")
            has_p = d["coverage"][:, 0].astype(bool)
            zp = d["logits"][:, :, 0]
            zb = d["logits"][:, :, 1]
            starts_l.append(d["starts"].astype("float32") / SR)
            ends_l.append(d["ends"].astype("float32") / SR)
            boxes_l.append({int(k): v for k, v in r["boxes"].items()})

            p_p2 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zp, occ, lam=0.45, pi_ref=0.50), sil); p_p2[sil] = 0.0
            p_b3 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zb, occ, lam=0.45, pi_ref=0.50), sil); p_b3[sil] = 0.0
            z9 = np.where(has_p[None, :], 0.45 * zp + 0.70 * zb, zb)
            p_v9 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(z9, occ, lam=0.45, pi_ref=0.50), sil); p_v9[sil] = 0.0
            gd = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
            z11 = fuse_noisy_or_np(zb, zp, has_p, gd, v11_params)
            p_v11 = acoustic_gated_temporal_v9(z11, sil); p_v11[sil] = 0.0

            preds_by_model["Perch 2.0 (3-view TTA)"].append(p_p2)
            preds_by_model["BirdNET+ V3.0 (3-view TTA)"].append(p_b3)
            preds_by_model["v9 Dual Lineal (3-view TTA)"].append(p_v9)
            preds_by_model["v11 Noisy-OR (3-view TTA)"].append(p_v11)

        site_reports[site] = {
            m: full_field_metrics(preds_by_model[m], starts_l, ends_l, boxes_l, len(frozen_cols), th=0.50, adaptive=True)
            for m in models_order
        }
        print(f"\n=== {site} ({TEST_SITES[site]}, {len(s_recs)} wavs) ===", flush=True)
        print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'RecAP':>6s} {'Brier':>7s} {'Aus':>4s}")
        for m in models_order:
            v = site_reports[site][m]
            print(f"{m:28s} | {v['macro_ap_ge3']:6.4f} {v['ap_micro']:6.4f} {v['r_at_p75']:6.4f} {v['r_at_p80']:6.4f} | "
                  f"{v['win_f1']:6.4f} {v['event_f1_iou03']:6.4f} {v['rec_sp_ap']:6.4f} {v['brier']:7.5f} {v['absent_species_false']:4d}")

    print("\n================ RESUMEN GLOBAL 5 SITIOS RESERVADOS COMPLETOS (TTA EQUIPARADA) ================", flush=True)
    print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'RecAP':>6s} {'Brier':>7s} {'AusTot':>6s}")
    summary = {}
    for m in models_order:
        ms = [site_reports[s][m] for s in site_reports]
        summary[m] = {
            "mean_ap_ge3": round(float(np.mean([x["macro_ap_ge3"] for x in ms])), 4),
            "mean_ap_micro": round(float(np.mean([x["ap_micro"] for x in ms])), 4),
            "mean_r75": round(float(np.mean([x["r_at_p75"] for x in ms])), 4),
            "mean_r80": round(float(np.mean([x["r_at_p80"] for x in ms])), 4),
            "mean_winf1": round(float(np.mean([x["win_f1"] for x in ms])), 4),
            "mean_ev_iou03": round(float(np.mean([x["event_f1_iou03"] for x in ms])), 4),
            "mean_rec_ap": round(float(np.mean([x["rec_sp_ap"] for x in ms])), 4),
            "mean_brier": round(float(np.mean([x["brier"] for x in ms])), 5),
            "total_aus": int(sum(x["absent_species_false"] for x in ms)),
        }
        sm = summary[m]
        print(f"{m:28s} | {sm['mean_ap_ge3']:6.4f} {sm['mean_ap_micro']:6.4f} {sm['mean_r75']:6.4f} {sm['mean_r80']:6.4f} | "
              f"{sm['mean_winf1']:6.4f} {sm['mean_ev_iou03']:6.4f} {sm['mean_rec_ap']:6.4f} {sm['mean_brier']:7.5f} {sm['total_aus']:6d}")

    rep_path = TRAIN_OUT / "report_v12_vs_baselines_completo.json"
    rep_path.write_text(json.dumps({"modo": "completo", "sites": site_reports, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nReporte oficial guardado en: {rep_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["download", "extract", "train", "eval", "train_eval", "all"], default="all")
    parser.add_argument("--batch-extract", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=2)
    parser.add_argument("--batch-train", type=int, default=512)
    parser.add_argument("--protocols", nargs="+", choices=["site", "continent"], default=["site", "continent"])
    args = parser.parse_args()

    if args.stage in ("download", "all"):
        stage_download()
    if args.stage in ("extract", "all"):
        stage_extract(batch_extract=args.batch_extract)
    if args.stage in ("train", "train_eval", "all"):
        stage_train(epochs=args.epochs, folds=args.folds, inner_folds=args.inner_folds, batch=args.batch_train, protocols=args.protocols)
    if args.stage in ("eval", "train_eval", "all"):
        stage_eval()


if __name__ == "__main__":
    main()
