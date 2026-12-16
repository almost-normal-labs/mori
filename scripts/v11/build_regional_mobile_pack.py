"""Paso 3 Mundial — Generador Automático de Paquetes Móviles Offline (100% Apache 2.0, sin reentrenar):
A partir de los modelos globales Apache 2.0 (BirdNET+ V3.0 Global 12K, Perch 2.0, Geomodel V3.0.5)
y el catálogo global unificado (11,377 taxones), genera en segundos cualquier paquete offline para teléfono:
  - --region mexico        (799 aves de México, ~35 MB ligero / ~71 MB dual INT8)
  - --region north_america (Norteamérica: EE.UU. + Canadá)
  - --region south_america (Sudamérica)
  - --region europe        (Europa)
  - --region africa        (África)
  - --region asia          (Asia)
  - --region oceania       (Oceanía)
  - --region global        (Planeta completo: 11,377 taxones, INT8 compacto!)

Incluye `v11_fusion_params.json` (Noisy-OR Calibrado 8p + Cabeza Jerárquica en JSON puro) y `SHA256SUMS.json`.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, sys, time
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v9.export_v9_mobile_suite import safe_fp16_pack, safe_int8_weight_pack, prune_bn3_to_799, prune_geo3_to_799
from avescopio.p0_core import geo_annual_occurrence_grid

V11_DIR = ROOT / 'models/sota-v11'
V12_DIR = ROOT / 'models/mori-v12'
PACKS_DIR = V11_DIR / 'mobile-packs'
PERCH_SRC = ROOT / 'models/perch-v2/perch-v2-fp32-no-dft.onnx'
GEO3_SRC = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'

# Representative lat/lon bounding boxes for automatic regional species selection via Geomodel V3.0.5
REGION_BOXES = {
    'north_america': (25.0, 65.0, -140.0, -55.0, 0.03),
    'south_america': (-54.0, 12.0, -82.0, -34.0, 0.03),
    'europe':        (35.0, 68.0, -10.0, 42.0,   0.02),
    'africa':        (-35.0, 35.0, -18.0, 51.0,  0.03),
    'asia':          (-8.0, 55.0, 45.0, 148.0,   0.03),
    'oceania':       (-47.0, -5.0, 112.0, 179.0, 0.02),
}


def select_region_species(catalog, region, return_stats=False):
    if region == 'mexico':
        sel = [sp for sp in catalog if sp.get('in_mexico_799')]
        stats = {'catalog_total': len(catalog), 'selected': len(sel), 'dropped_no_geo': 0, 'dropped_below_occ': len(catalog) - len(sel), 'geo_mode': 'mexico_799_curated'}
        return (sel, stats) if return_stats else sel
    if region == 'global':
        sel = list(catalog)
        stats = {'catalog_total': len(catalog), 'selected': len(sel), 'dropped_no_geo': 0, 'dropped_below_occ': 0, 'geo_mode': 'global_all'}
        return (sel, stats) if return_stats else sel
    lat0, lat1, lon0, lon1, occ_min = REGION_BOXES[region]
    lats = np.linspace(lat0, lat1, 8)
    lons = np.linspace(lon0, lon1, 8)
    sess = ort.InferenceSession(str(GEO3_SRC), providers=['CPUExecutionProvider'])
    # P0 fix: aggregate across all 48 weeks (Geomodel V3.0.5 reference annual presence, not week=-1)
    max_occ = geo_annual_occurrence_grid(sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name, lats, lons)
    selected = []
    dropped_no_geo = 0
    dropped_below_occ = 0
    for sp in catalog:
        gi = sp.get('geo3_idx', -1)
        if gi < 0:
            dropped_no_geo += 1
        elif float(max_occ[gi]) >= occ_min:
            selected.append(sp)
        else:
            dropped_below_occ += 1
    stats = {
        'catalog_total': len(catalog),
        'selected': len(selected),
        'dropped_no_geo': dropped_no_geo,
        'dropped_below_occ': dropped_below_occ,
        'occ_min': occ_min,
        'geo_mode': 'geo3_48week_max_8x8',
    }
    return (selected, stats) if return_stats else selected


def prune_perch_to_subset(perch_idx: np.ndarray, dst_fp32: Path):
    """Recorta Perch 2.0 (14,795 -> N) para la región seleccionada."""
    n_sp = len(perch_idx)
    safe_idx = np.maximum(perch_idx, 0)
    valid = perch_idx >= 0
    proto_cols = np.concatenate([np.arange(i * 4, i * 4 + 4) for i in safe_idx])
    m = onnx.load(str(PERCH_SRC))
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.shape == (1536, 59180):
            w = arr[:, proto_cols].copy()
            init.CopyFrom(numpy_helper.from_array(w, name=init.name))
        elif arr.shape == (1, 14795, 4):
            w = arr[:, safe_idx, :].copy()
            w[:, ~valid, :] = 0.0
            init.CopyFrom(numpy_helper.from_array(w, name=init.name))
        elif arr.shape == (1, 14795):
            b = arr[:, safe_idx].copy()
            b[:, ~valid] = -10.0
            init.CopyFrom(numpy_helper.from_array(b, name=init.name))
        elif init.name == 'reshape_shape':
            init.CopyFrom(numpy_helper.from_array(np.array([-1, 16, 4, n_sp, 4], dtype=np.int64), name=init.name))
    del m.graph.value_info[:]
    del m.graph.output[:]
    m.graph.output.extend([
        helper.make_tensor_value_info('label', TensorProto.FLOAT, ['batch', n_sp]),
        helper.make_tensor_value_info('embedding', TensorProto.FLOAT, ['batch', 1536]),
    ])
    onnx.save(m, str(dst_fp32))


def build_pack(region: str, include_perch: bool = True, quant: str = 'int8', head: str = 'v12'):
    t0 = time.time()
    catalog = json.loads((V11_DIR / 'avescopio_global_catalog.json').read_text(encoding='utf-8'))
    sub, coverage_stats = select_region_species(catalog, region, return_stats=True)
    out_dir = PACKS_DIR / region
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT.parent / 'tmp/mobile_pack_build'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f'=== GENERANDO PAQUETE MÓVIL OFFLINE: {region.upper()} ({len(sub):,} especies) ===', flush=True)
    bn3_idx = np.array([x['bn3_idx'] for x in sub], dtype=np.int64)
    geo3_idx = np.array([x['geo3_idx'] for x in sub], dtype=np.int64)
    perch_idx = np.array([x['perch_idx'] for x in sub], dtype=np.int64)

    # 1. BirdNET+ V3.0 pruned -> INT8 (or FP16)
    tmp_bn3 = tmp_dir / f'{region}_bn3_fp32.onnx'
    prune_bn3_to_799(bn3_idx, tmp_bn3)
    bn3_out = out_dir / f'avescopio-v11-bn3-{region}-{quant}.onnx'
    if quant == 'int8':
        safe_int8_weight_pack(tmp_bn3, bn3_out)
    else:
        safe_fp16_pack(tmp_bn3, bn3_out)
    tmp_bn3.unlink(missing_ok=True)

    # 2. Geomodel V3.0.5 pruned -> FP16
    tmp_geo = tmp_dir / f'{region}_geo_fp32.onnx'
    prune_geo3_to_799(geo3_idx, tmp_geo)
    geo_out = out_dir / f'avescopio-v11-geomodel-{region}-fp16.onnx'
    safe_fp16_pack(tmp_geo, geo_out)
    tmp_geo.unlink(missing_ok=True)

    files = [bn3_out, geo_out]

    # 3. Optional Perch 2.0 pruned -> INT8/FP16 (for Dual Mobile SOTA)
    if include_perch:
        tmp_p = tmp_dir / f'{region}_perch_fp32.onnx'
        prune_perch_to_subset(perch_idx, tmp_p)
        p_out = out_dir / f'avescopio-v11-perch-{region}-{quant}.onnx'
        if quant == 'int8':
            safe_int8_weight_pack(tmp_p, p_out)
        else:
            safe_fp16_pack(tmp_p, p_out)
        tmp_p.unlink(missing_ok=True)
        files.append(p_out)

    # 4. Labels + v11 fallback params + Mori v12 standalone ONNX head (~1.08 MB FP16 + 4 KB presence)
    labels_out = out_dir / f'labels_{region}.json'
    labels_out.write_text(json.dumps(sub, ensure_ascii=False), encoding='utf-8')
    params_out = out_dir / 'v11_fusion_params.json'
    shutil.copy2(V11_DIR / 'v11_fusion_params.json', params_out)
    files.extend([labels_out, params_out])

    head_id = 'v11-noisy-or'
    if head == 'v12':
        v12_assets = [
            V12_DIR / 'mori-v12-temporal-fp16.onnx',
            V12_DIR / 'mori-v12-presence.onnx',
            V12_DIR / 'mori-v12-runtime-meta.json',
        ]
        missing = [p.name for p in v12_assets if not p.exists()]
        if missing:
            raise FileNotFoundError(f'Missing Mori v12 ONNX assets ({missing}). Run scripts/v12/export_v12_onnx.py first.')
        for src in v12_assets:
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            files.append(dst)
        head_id = 'mori-v12-p1.1'

    manifest = {
        'region': region,
        'head': head_id,
        'species_count': len(sub),
        'taxonomic_coverage': coverage_stats,
        'license': 'Apache-2.0',
        'files': {},
        'total_mb': 0.0,
    }
    tot_b = 0
    for f in files:
        b = f.stat().st_size
        tot_b += b
        manifest['files'][f.name] = {
            'bytes': b, 'mb': round(b / 1e6, 2),
            'sha256': hashlib.sha256(f.read_bytes()).hexdigest(),
        }
    manifest['total_mb'] = round(tot_b / 1e6, 2)
    (out_dir / 'pack_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'  Paquete {region} listo en {time.time()-t0:.1f}s -> {out_dir} (TOTAL: {manifest["total_mb"]} MB)', flush=True)
    for k, v in manifest['files'].items():
        print(f'    {k:45s} {v["mb"]:6.2f} MB  sha256={v["sha256"][:12]}...', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True, choices=['mexico', 'north_america', 'south_america', 'europe', 'africa', 'asia', 'oceania', 'global'])
    ap.add_argument('--quant', choices=['int8', 'fp16'], default='int8')
    ap.add_argument('--bn3-only', action='store_true', help='Solo BN3 + Geomodel (ultra-ligero)')
    ap.add_argument('--head', choices=['v12', 'v11'], default='v12', help='Cabeza de fusión a incluir (default: v12 ONNX ~1.08 MB)')
    args = ap.parse_args()
    build_pack(args.region, include_perch=not args.bn3_only, quant=args.quant, head=args.head)


if __name__ == '__main__':
    main()
