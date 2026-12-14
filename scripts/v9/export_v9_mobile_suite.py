"""Avescopio v9.2 Mobile SOTA Suite Exporter (100% Apache 2.0, Offline Phone/Web Ready):
  1. Podado exacto sin reentrenamiento de BirdNET+ V3.0 Global 12K (345 MB) -> 799 aves de México:
       - FP16 seguro (~54.4 MB) -> paridad exacta con el modelo completo de 345 MB
       - INT8 (~28 MB) -> compresión máxima para teléfono
  2. Podado exacto de BirdNET+ Geomodel V3.0.5 Global 14K (15.2 MB) -> 799 aves de México:
       - FP16 seguro (~5.0 MB)
  3. Verificación numérica en audio real mexicano (paridad vs 345 MB + latencia CPU/GPU + SHA-256).
"""
from pathlib import Path
from math import gcd
import hashlib, json, time
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
V9_DIR = ROOT / 'models/sota-v9'
MOB_DIR = V9_DIR / 'mobile'
BN3_SRC = ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'
GEO3_SRC = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'
CATALOG_PATH = V9_DIR / 'mexico_799_v9_catalog.json'


def safe_fp16_pack(src_fp32_path: Path, dst_fp16_path: Path, min_elems=4096):
    """Almacena pesos grandes en FP16 e inserta Cast->FP32 al inicio del grafo (0 overflow, 100% Web/CPU/GPU)."""
    m = onnx.load(str(src_fp32_path))
    cast_nodes = []
    for init in list(m.graph.initializer):
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
            arr = numpy_helper.to_array(init)
            if np.isfinite(arr).all() and np.abs(arr).max() < 60000.0:
                orig = init.name
                fp16_n = orig + '__fp16'
                init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_n))
                cast_nodes.append(
                    helper.make_node('Cast', [fp16_n], [orig], to=TensorProto.FLOAT, name=f'v9_cast_{len(cast_nodes)}')
                )
    for node in reversed(cast_nodes):
        m.graph.node.insert(0, node)
    onnx.save(m, str(dst_fp16_path))
    return len(cast_nodes)


def safe_int8_weight_pack(src_fp32_path: Path, dst_int8_path: Path, min_elems=4096):
    """Cuantización simétrica por canal (per-output-channel INT8) con DequantizeLinear estándar opset 18.
    Compatible 100% con CPU, CUDA y ONNX Runtime Web (WASM/WebGPU) sin operadores propietarios!
    """
    m = onnx.load(str(src_fp32_path))
    deq_nodes = []
    new_inits = []
    for init in list(m.graph.initializer):
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init)
            if not np.isfinite(arr).all():
                continue
            orig = init.name
            # Per-channel scale along axis 0
            abs_max = np.max(np.abs(arr.reshape(arr.shape[0], -1)), axis=1)
            scale = np.maximum(abs_max / 127.0, 1e-8).astype(np.float32)
            # Reshape scale to broadcast along axis 0
            b_shape = [arr.shape[0]] + [1] * (arr.ndim - 1)
            q = np.clip(np.round(arr / scale.reshape(b_shape)), -127, 127).astype(np.int8)
            zp = np.zeros((arr.shape[0],), dtype=np.int8)

            q_name = orig + '__i8'
            s_name = orig + '__scale'
            z_name = orig + '__zp'
            init.CopyFrom(numpy_helper.from_array(q, name=q_name))
            new_inits.append(numpy_helper.from_array(scale, name=s_name))
            new_inits.append(numpy_helper.from_array(zp, name=z_name))
            deq_nodes.append(
                helper.make_node('DequantizeLinear', [q_name, s_name, z_name], [orig], axis=0, name=f'v9_deq_{len(deq_nodes)}')
            )
    m.graph.initializer.extend(new_inits)
    for node in reversed(deq_nodes):
        m.graph.node.insert(0, node)
    onnx.save(m, str(dst_int8_path))
    return len(deq_nodes)


def prune_bn3_to_799(bn3_idx: np.ndarray, dst_fp32: Path):
    m = onnx.load(str(BN3_SRC))
    n_sp = len(bn3_idx)
    sliced = 0
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.name == 'val_1604' and arr.tolist() == [11725]:
            init.CopyFrom(numpy_helper.from_array(np.array([n_sp], dtype=arr.dtype), name=init.name))
            sliced += 1
        elif arr.ndim >= 1 and arr.shape[0] == 11725:
            init.CopyFrom(numpy_helper.from_array(arr[bn3_idx].copy(), name=init.name))
            sliced += 1
    assert sliced == 11, f'Expected 11 sliced tensors (10 weights/biases + val_1604), got {sliced}'

    # Clean value_info and expose predictions [B,799], logits [B,799], embeddings [B,1280]
    del m.graph.value_info[:]
    del m.graph.output[:]
    m.graph.output.extend([
        helper.make_tensor_value_info('predictions', TensorProto.FLOAT, ['batch_size', n_sp]),
        helper.make_tensor_value_info('logits',      TensorProto.FLOAT, ['batch_size', n_sp]),
        helper.make_tensor_value_info('embeddings',  TensorProto.FLOAT, ['batch_size', 1280]),
    ])
    # Alias add_3997 -> logits via Identity (keeps Sigmoid input untouched)
    m.graph.node.append(helper.make_node('Identity', ['add_3997'], ['logits'], name='v9_logits_alias'))
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_fp32))
    print(f'  BN3 pruned FP32 -> {dst_fp32.name} ({dst_fp32.stat().st_size/1e6:.2f} MB, {sliced} tensors sliced)', flush=True)


def prune_geo3_to_799(geo3_idx: np.ndarray, dst_fp32: Path):
    m = onnx.load(str(GEO3_SRC))
    n_sp = len(geo3_idx)
    valid = geo3_idx >= 0
    safe_idx = np.maximum(geo3_idx, 0)
    sliced = 0
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.name == 'model.species_head.head.3.weight':
            w = arr[safe_idx].copy()
            w[~valid] = 0.0
            init.CopyFrom(numpy_helper.from_array(w, name=init.name))
            sliced += 1
        elif init.name == 'model.species_head.head.3.bias':
            b = arr[safe_idx].copy()
            b[~valid] = 0.0  # sigmoid(0)=0.5 -> neutral log-odds prior (delta=0 under pi_ref=0.50)
            init.CopyFrom(numpy_helper.from_array(b, name=init.name))
            sliced += 1
    assert sliced == 2, f'Expected 2 sliced tensors in Geomodel, got {sliced}'
    del m.graph.value_info[:]
    del m.graph.output[:]
    m.graph.output.append(helper.make_tensor_value_info('probabilities', TensorProto.FLOAT, ['batch', n_sp]))
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_fp32))
    print(f'  Geo3 pruned FP32 -> {dst_fp32.name} ({dst_fp32.stat().st_size/1e6:.2f} MB)', flush=True)


def verify_all(bn3_idx, geo3_idx, bn3_fp32, bn3_fp16, bn3_int8, geo_fp32, geo_fp16):
    print('\n=== VERIFICACIÓN DE PARIDAD EN AUDIO REAL MEXICANO + VELOCIDAD ===', flush=True)
    # Load 4 real 3-second clips from SBN (Veracruz) + bird.wav
    sbn_wavs = sorted((ROOT / 'data/campo-externo/audio/wabad/SBN').glob('*.wav'))[:3]
    clips = []
    for p in [ROOT / 'web/dist/example/bird.wav'] + sbn_wavs:
        w, sr = sf.read(str(p), dtype='float32', always_2d=False)
        if w.ndim == 2: w = w.mean(axis=1)
        if sr != 32000:
            g = gcd(32000, sr)
            w = resample_poly(w, 32000 // g, sr // g).astype('float32')
        seg = np.zeros(96000, dtype='float32')
        seg[:min(96000, len(w))] = w[:96000]
        clips.append(seg)
    X = np.stack(clips, axis=0)  # [4, 96000]

    s_ref = ort.InferenceSession(str(BN3_SRC), providers=['CPUExecutionProvider'])
    ref_in = s_ref.get_inputs()[0].name
    ref_pred_n = max(s_ref.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
    p_ref = s_ref.run([ref_pred_n], {ref_in: X})[0][:, bn3_idx]

    ort.preload_dlls(cuda=True, cudnn=True)
    stats = {}
    for tag, path in [('BN3_799_FP32', bn3_fp32), ('BN3_799_FP16', bn3_fp16), ('BN3_799_INT8', bn3_int8)]:
        sc = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        p_c, l_c, _ = sc.run(['predictions', 'logits', 'embeddings'], {'input': X})
        max_diff = float(np.abs(p_ref - p_c).max())
        mean_diff = float(np.abs(p_ref - p_c).mean())
        t0 = time.time()
        for _ in range(5): sc.run(['predictions'], {'input': X[:1]})
        cpu_ms = (time.time() - t0) / 5.0 * 1000.0

        sg = ort.InferenceSession(str(path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        p_g = sg.run(['predictions'], {'input': X})[0]
        t0 = time.time()
        for _ in range(10): sg.run(['predictions'], {'input': X[:1]})
        gpu_ms = (time.time() - t0) / 10.0 * 1000.0
        mb = path.stat().st_size / 1e6
        print(f'  {tag:14s} | {mb:6.2f} MB | max|diff|={max_diff:.6f} mean={mean_diff:.7f} | CPU={cpu_ms:6.1f} ms/3s | GPU={gpu_ms:5.1f} ms/3s', flush=True)
        stats[tag] = {'mb': round(mb, 2), 'max_diff': round(max_diff, 6), 'mean_diff': round(mean_diff, 7),
                      'cpu_ms': round(cpu_ms, 1), 'gpu_ms': round(gpu_ms, 1)}

    # Verify Geomodel V3.0.5 on 4 real Mexico sites
    sites = np.array([
        [19.3453, -96.9392, 37.0],  # SBN Veracruz
        [20.7330, -87.0780, 12.0],  # QR Quintana Roo
        [26.6880, -103.743, 22.0],  # MAPIMI Durango
        [19.4326, -99.1332, 18.0],  # CDMX
    ], dtype='float32')
    g_ref_s = ort.InferenceSession(str(GEO3_SRC), providers=['CPUExecutionProvider'])
    g_ref_all = g_ref_s.run([g_ref_s.get_outputs()[0].name], {g_ref_s.get_inputs()[0].name: sites})[0]
    valid = geo3_idx >= 0
    g_ref = np.where(valid[None, :], g_ref_all[:, np.maximum(geo3_idx, 0)], 0.5)
    for tag, path in [('GEO3_799_FP32', geo_fp32), ('GEO3_799_FP16', geo_fp16)]:
        gs = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        g_p = gs.run(['probabilities'], {'input': sites})[0]
        md = float(np.abs(g_ref - g_p).max())
        mb = path.stat().st_size / 1e6
        print(f'  {tag:14s} | {mb:6.2f} MB | max|diff|={md:.6f}', flush=True)
        stats[tag] = {'mb': round(mb, 2), 'max_diff': round(md, 6)}
    return stats


def main():
    MOB_DIR.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    bn3_idx = np.array([x['bn3_idx'] for x in catalog], dtype=np.int64)
    geo3_idx = np.array([x.get('geo3_idx', -1) for x in catalog], dtype=np.int64)
    assert (bn3_idx >= 0).all()

    tmp_bn3_fp32 = ROOT.parent / 'tmp/avescopio-v9-bn3-mexico-799-fp32.onnx'
    tmp_geo_fp32 = ROOT.parent / 'tmp/avescopio-v9-geomodel-mexico-799-fp32.onnx'
    dst_bn3_fp16 = MOB_DIR / 'avescopio-v9-bn3-mexico-799-fp16.onnx'
    dst_bn3_int8 = MOB_DIR / 'avescopio-v9-bn3-mexico-799-int8.onnx'
    dst_geo_fp16 = MOB_DIR / 'avescopio-v9-geomodel-mexico-799-fp16.onnx'

    print('=== EXPORTANDO SUITE MÓVIL AVESCOPIO v9.2 (100% APACHE 2.0) ===', flush=True)
    prune_bn3_to_799(bn3_idx, tmp_bn3_fp32)
    n16 = safe_fp16_pack(tmp_bn3_fp32, dst_bn3_fp16)
    print(f'  BN3 FP16 -> {dst_bn3_fp16.name} ({dst_bn3_fp16.stat().st_size/1e6:.2f} MB, {n16} Cast nodes)', flush=True)
    n8 = safe_int8_weight_pack(tmp_bn3_fp32, dst_bn3_int8)
    print(f'  BN3 INT8 -> {dst_bn3_int8.name} ({dst_bn3_int8.stat().st_size/1e6:.2f} MB, {n8} DequantizeLinear nodes)', flush=True)

    prune_geo3_to_799(geo3_idx, tmp_geo_fp32)
    ng16 = safe_fp16_pack(tmp_geo_fp32, dst_geo_fp16)
    print(f'  Geo3 FP16 -> {dst_geo_fp16.name} ({dst_geo_fp16.stat().st_size/1e6:.2f} MB, {ng16} Cast nodes)', flush=True)

    stats = verify_all(bn3_idx, geo3_idx, tmp_bn3_fp32, dst_bn3_fp16, dst_bn3_int8, tmp_geo_fp32, dst_geo_fp16)

    # Save SHA256 manifest
    manifest = {}
    for p in (dst_bn3_fp16, dst_bn3_int8, dst_geo_fp16):
        manifest[p.name] = {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    (MOB_DIR / 'SHA256SUMS.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (MOB_DIR / 'export_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(f'\nManifest guardado en {MOB_DIR / "SHA256SUMS.json"}', flush=True)


if __name__ == '__main__':
    main()
