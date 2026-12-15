"""Avescopio SOTA v9 Engine — Fusión Bioacústica de Nueva Generación (Google Perch 2.0 + Cornell BirdNET+ V3.0 Global 12K + Geomodel V3.0.5, 100% Apache 2.0 a 32 kHz).

Modos disponibles (GPU RTX CUDA con respaldo automático en CPU + prior geográfico bayesiano opcional):
  - 'mexico_799_v9'  : Flagship México 799 especies 100% Apache 2.0 (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes + TempV9 sin auto-inclusión)
  - 'sota_v9_super'  : Máximo mAP absoluto en las 16 especies del álbum (v7 Super + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes + TempV9)
  - 'sota_v9_apache' : Flagship 16 especies 100% Apache 2.0 a 32 kHz (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes + TempV9)
  - 'perch2_global'  : Google DeepMind Perch 2.0 global completo (14,795 especies: aves, anfibios, mamíferos e insectos)
  - 'sota_v7_super'  : Super-Ensamble Triple-Foundation v7 (compatibilidad)
  - 'mexico_799_v7'  : Triple-Foundation v7 para 799 aves de México (compatibilidad)
  - 'sota_fusion_v6' : Fusión Dual-Foundation v6 (compatibilidad)
  - 'perch2_sota_v6' : Perch 2.0 + cabeza SOTA v6 (compatibilidad)
"""
from pathlib import Path
from math import gcd
import hashlib, json, shutil, subprocess, sys, time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from avescopio.p0_core import (
    PERCH_TTA_EXCL_RADIUS,
    compute_silent_mask,
    geo_annual_occurrence,
    geo_logodds_delta,
    compute_lbo_prototype_sim,
    fuse_noisy_or_np,
    presence_features_masked,
    eval_presence_head_np,
)

ROOT = Path(__file__).resolve().parents[1]
PERCH_MODEL = ROOT / 'models/perch-v2/perch-v2-fp32-no-dft.onnx'
PERCH_LABELS = ROOT / 'models/perch-v2/labels.txt'
CNX_MODEL = ROOT / 'models/birdset-convnext/convnext-base-xcl.onnx'
CNX_LABELS = ROOT / 'models/birdset-convnext/labels_ebird.json'
BIRDNET_MODEL = ROOT / 'models/birdnet/audio-model.tflite'
BIRDNET_META = ROOT / 'models/birdnet/meta-model.tflite'
BIRDNET_LABELS_ES = ROOT / 'web/dist/models/birdnet/labels/es.txt'
BIRDNET_LABELS_EN = ROOT / 'models/birdnet/en_us.txt'
SOTA_V6_DIR = ROOT / 'models/sota-v6'
SOTA_V7_DIR = ROOT / 'models/sota-v7'
SOTA_V9_DIR = ROOT / 'models/sota-v9'
SOTA_V11_DIR = ROOT / 'models/sota-v11'
BN3_MODEL = ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'
BN3_LABELS = ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_Labels.csv'
GEO3_MODEL = ROOT / 'models/birdnet-v3/geomodel/BirdNET+_Geomodel_V3.0.5_Global_14K/BirdNET+_Geomodel_V3.0.5_Global_14K_FP32.onnx'

PERCH_SR = 32000
PERCH_WIN = 160000  # 5.0 s
BN3_WIN = 96000     # 3.0 s @ 32 kHz
BN_SR = 48000
BN_WIN = 144000     # 3.0 s @ 48 kHz
HOP_SEC = 1.5


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def decode_mono(path, target_sr):
    path = Path(path)
    try:
        wav, sr = sf.read(str(path), dtype='float32', always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            g = gcd(target_sr, sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype('float32')
        return wav
    except Exception:
        ff = shutil.which('ffmpeg') or 'ffmpeg'
        proc = subprocess.run(
            [ff, '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(target_sr), '-f', 'f32le', 'pipe:1'],
            capture_output=True, check=False,
        )
        if not proc.stdout:
            raise RuntimeError(f'No se pudo decodificar {path}: {proc.stderr.decode(errors="ignore")}')
        return np.frombuffer(proc.stdout, dtype='<f4').copy()


def merge_windows(starts, ends, scores, mask):
    dets = []
    cur = None
    for s, e, sc, on in zip(starts, ends, scores, mask):
        if not on:
            continue
        s, e, sc = float(s), float(e), float(sc)
        if cur is not None and s <= cur['end'] + 1e-3:
            cur['end'] = max(cur['end'], e)
            cur['score'] = max(cur['score'], sc)
            cur['window_count'] += 1
        else:
            cur = {'start': s, 'end': e, 'score': sc, 'window_count': 1}
            dets.append(cur)
    return dets


class AvescopioSOTAEngine:
    """Motor SOTA v7 para Avescopio: Perch 2.0 + BirdNET 2.4 + BirdSet ConvNeXT-Base-XCL."""

    def __init__(self, use_gpu=True):
        import onnxruntime as ort
        self.use_gpu = use_gpu
        if use_gpu:
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        self._provs = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.perch_sess = ort.InferenceSession(str(PERCH_MODEL), sess_options=opts, providers=self._provs)
        self.provider = self.perch_sess.get_providers()[0]

        self.perch_labels = PERCH_LABELS.read_text(encoding='utf-8').splitlines()[1:]
        self.perch_low = {l.strip().lower(): i for i, l in enumerate(self.perch_labels)}

        head_meta = json.loads((ROOT / 'web/dist/models/custom/head.json').read_text(encoding='utf-8'))
        self.album_labels = head_meta['labels'][:16]
        self.labels17 = head_meta['labels']
        self.perch_idx16 = np.array([self.perch_low[sp['scientific'].lower()] for sp in self.album_labels], dtype=np.int64)
        self.perch_other_mask = np.ones(len(self.perch_labels), dtype=bool)
        self.perch_other_mask[self.perch_idx16] = False

        es_lines = BIRDNET_LABELS_ES.read_text(encoding='utf-8').splitlines()
        self.bn_sci_to_es = {}
        self.bn_sci_to_idx = {}
        for i, line in enumerate(es_lines):
            if '_' in line:
                sci, com = line.split('_', 1)
                self.bn_sci_to_es[sci.strip().lower()] = (sci.strip(), com.strip())
                self.bn_sci_to_idx[sci.strip().lower()] = i

        self._cnx_sess = None
        self._cnx_labels = None
        self._cnx_idx16 = None
        self._cnx_other_mask = None
        self._bn3_sess = None
        self._bn3_in = None
        self._bn3_pred_out = None
        self._bn3_idx16 = None
        self._geo3_sess = None
        self._geo3_in = None
        self._geo3_out = None
        self._geo3_idx16 = None
        self._mx799_catalog = None
        self._mx799_v9_catalog = None
        self._global_v11_catalog = None
        self._v11_params = None
        self._bn_interp = None
        self._geo_interp = None
        self._sota_cfg = None
        self._v7_super_ths = None
        self._perch_heads = None
        self._fusion_heads = None
        self._triple_heads = None
        self._bn_W_all = None
        self._bn_b_all = None
        self._bn_idx16 = None
        self._bn_non_bird_idx = None
        self._bn_other_bird_mask = None

    def _ensure_geo(self):
        if self._geo_interp is None:
            from ai_edge_litert.interpreter import Interpreter
            self._geo_interp = Interpreter(model_path=str(BIRDNET_META))
            self._geo_interp.allocate_tensors()
        return self._geo_interp

    def geo_occurrence_all_bn(self, lat, lon, week):
        interp = self._ensure_geo()
        x = np.array([[float(lat), float(lon), float(week)]], dtype='float32')
        interp.set_tensor(interp.get_input_details()[0]['index'], x)
        interp.invoke()
        return interp.get_tensor(interp.get_output_details()[0]['index'])[0].copy()

    def _ensure_convnext(self):
        if self._cnx_sess is not None:
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._cnx_sess = ort.InferenceSession(str(CNX_MODEL), sess_options=opts, providers=self._provs)
        self._cnx_labels = json.loads(CNX_LABELS.read_text(encoding='utf-8'))
        code_to_idx = {c: i for i, c in enumerate(self._cnx_labels)}
        self._cnx_idx16 = np.array([code_to_idx[sp['code']] for sp in self.album_labels], dtype=np.int64)
        mask = np.ones(len(self._cnx_labels), dtype=bool)
        mask[self._cnx_idx16] = False
        self._cnx_other_mask = mask

    def _ensure_mx799_catalog(self):
        if self._mx799_catalog is None:
            self._mx799_catalog = json.loads((SOTA_V7_DIR / 'mexico_799_triple_catalog.json').read_text(encoding='utf-8'))
        return self._mx799_catalog

    def _ensure_mx799_v9_catalog(self):
        if self._mx799_v9_catalog is None:
            self._mx799_v9_catalog = json.loads((SOTA_V9_DIR / 'mexico_799_v9_catalog.json').read_text(encoding='utf-8'))
        return self._mx799_v9_catalog

    def _ensure_global_v11(self):
        if self._global_v11_catalog is None:
            self._global_v11_catalog = json.loads((SOTA_V11_DIR / 'avescopio_global_catalog.json').read_text(encoding='utf-8'))
        if self._v11_params is None:
            self._v11_params = json.loads((SOTA_V11_DIR / 'v11_fusion_params.json').read_text(encoding='utf-8'))
        return self._global_v11_catalog, self._v11_params

    def _run_perch_dense_tta(self, wav32, starts, ends, silent, batch_size=32, return_center_emb=False):
        """Perch 2.0 en rejilla densa de 0.75 s (center, -0.75 s, +0.75 s) -> devuelve logits TTA [T, 14795] (y emb opcional)."""
        T, n = len(starts), len(wav32)
        dur = n / float(PERCH_SR)
        q_center = np.round(0.5 * (starts + ends) / 0.75).astype(np.int64)
        q_set = set()
        for i in range(T):
            if not silent[i]:
                qc = int(q_center[i]); q_set.add(qc)
                if qc - 1 >= 0: q_set.add(qc - 1)
                if (qc + 1) * 0.75 < dur: q_set.add(qc + 1)
        q_list = sorted(q_set); q_pos = {q: j for j, q in enumerate(q_list)}
        Q = len(q_list)
        n_cls = len(self.perch_labels)
        gz = np.full((Q, n_cls), -5.0, dtype='float32')
        ge = np.zeros((Q, 1536), dtype='float32') if return_center_emb else None
        out_names = ['embedding', 'label'] if return_center_emb else ['label']
        for b0 in range(0, Q, batch_size):
            qs = q_list[b0:b0 + batch_size]
            batch = np.zeros((len(qs), PERCH_WIN), dtype='float32')
            for j, qv in enumerate(qs):
                tc = qv * 0.75
                a5 = int(round((tc - 2.5) * PERCH_SR))
                sa, sb = max(0, a5), min(n, a5 + PERCH_WIN)
                if sb > sa:
                    batch[j, sa - a5:sa - a5 + (sb - sa)] = wav32[sa:sb]
            outs = self.perch_sess.run(out_names, {'inputs': batch})
            if return_center_emb:
                ge[b0:b0 + len(qs)] = outs[0]
                gz[b0:b0 + len(qs)] = outs[1]
            else:
                gz[b0:b0 + len(qs)] = outs[0]
        out = np.full((T, n_cls), -5.0, dtype='float32')
        embs = np.zeros((T, 1536), dtype='float32') if return_center_emb else None
        for i in range(T):
            if silent[i]: continue
            qc = int(q_center[i]); pc = q_pos[qc]
            pl = q_pos.get(qc - 1, pc); pr = q_pos.get(qc + 1, pc)
            out[i] = (gz[pc] + gz[pl] + gz[pr]) / 3.0
            if return_center_emb:
                embs[i] = ge[pc]
        return (out, embs) if return_center_emb else out

    def _run_bn3_dense_tta(self, wav32, starts, silent, cols_idx, batch_size=64, return_center_emb=False):
        """BirdNET+ V3.0 en rejilla densa de 0.50 s (center, -0.50 s, +0.50 s) -> devuelve logits TTA [T, C] (y emb opcional)."""
        self._ensure_bn3()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.v9.eval_utils_v9 import logit_np
        T, n = len(starts), len(wav32)
        dur = n / float(PERCH_SR)
        k_center = np.round(starts * 2.0).astype(np.int64)
        k_set = set()
        for i in range(T):
            if not silent[i]:
                kc = int(k_center[i]); k_set.add(kc)
                if kc - 1 >= 0: k_set.add(kc - 1)
                if (kc + 1) * 0.50 < dur - 0.50: k_set.add(kc + 1)
        k_list = sorted(k_set); k_pos = {k: j for j, k in enumerate(k_list)}
        K = len(k_list)
        gz = np.full((K, len(cols_idx)), -10.0, dtype='float32')
        emb_out_name = None
        emb_dim = 1280
        if return_center_emb:
            for o in self._bn3_sess.get_outputs():
                if o.name != self._bn3_pred_out and isinstance(o.shape[-1], int):
                    emb_out_name = o.name
                    emb_dim = int(o.shape[-1])
                    break
        ge = np.zeros((K, emb_dim), dtype='float32') if (return_center_emb and emb_out_name) else None
        out_names = [self._bn3_pred_out, emb_out_name] if (return_center_emb and emb_out_name) else [self._bn3_pred_out]
        for b0 in range(0, K, batch_size):
            ks = k_list[b0:b0 + batch_size]
            batch = np.zeros((len(ks), BN3_WIN), dtype='float32')
            for j, kv in enumerate(ks):
                a3 = int(round(kv * 0.50 * PERCH_SR))
                sa, sb = max(0, a3), min(n, a3 + BN3_WIN)
                if sb > sa:
                    batch[j, sa - a3:sa - a3 + (sb - sa)] = wav32[sa:sb]
            outs = self._bn3_sess.run(out_names, {self._bn3_in: batch})
            preds = outs[0][:, cols_idx]
            gz[b0:b0 + len(ks)] = logit_np(preds, eps=1e-6).astype('float32')
            if ge is not None:
                ge[b0:b0 + len(ks)] = outs[1]
        out = np.full((T, len(cols_idx)), -10.0, dtype='float32')
        embs = np.zeros((T, emb_dim), dtype='float32') if ge is not None else None
        for i in range(T):
            if silent[i]: continue
            kc = int(k_center[i]); pc = k_pos[kc]
            pl = k_pos.get(kc - 1, pc); pr = k_pos.get(kc + 1, pc)
            out[i] = (gz[pc] + gz[pl] + gz[pr]) / 3.0
            if embs is not None:
                embs[i] = ge[pc]
        return (out, embs) if return_center_emb else out

    def _ensure_bn3(self):
        if self._bn3_sess is not None:
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._bn3_sess = ort.InferenceSession(str(BN3_MODEL), sess_options=opts, providers=self._provs)
        self._bn3_in = self._bn3_sess.get_inputs()[0].name
        self._bn3_pred_out = max(
            self._bn3_sess.get_outputs(),
            key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0,
        ).name
        cat = self._ensure_mx799_v9_catalog()
        code_to_b3 = {x['album_code']: x['bn3_idx'] for x in cat if x.get('album_code')}
        self._bn3_idx16 = np.array([code_to_b3[sp['code']] for sp in self.album_labels], dtype=np.int64)

    def _ensure_geo3(self):
        if self._geo3_sess is None:
            import onnxruntime as ort
            self._geo3_sess = ort.InferenceSession(str(GEO3_MODEL), providers=['CPUExecutionProvider'])
            self._geo3_in = self._geo3_sess.get_inputs()[0].name
            self._geo3_out = self._geo3_sess.get_outputs()[0].name
            cat = self._ensure_mx799_v9_catalog()
            code_to_g3 = {x['album_code']: x['geo3_idx'] for x in cat if x.get('album_code')}
            self._geo3_idx16 = np.array([code_to_g3[sp['code']] for sp in self.album_labels], dtype=np.int64)
        return self._geo3_sess

    def geo_occurrence_all_v3(self, lat, lon, week):
        sess = self._ensure_geo3()
        wk = float(week)
        # P0 fix: aggregate across all 48 weeks when annual occurrence (week <= 0) is requested
        if wk <= 0.0:
            return geo_annual_occurrence(sess, self._geo3_in, self._geo3_out, lat, lon, agg='max')
        x = np.array([[float(lat), float(lon), wk]], dtype='float32')
        return sess.run([self._geo3_out], {self._geo3_in: x})[0][0].copy()

    def _run_bn3_windows(self, wav32, starts, ends, silent, cols_idx, batch_size=64):
        self._ensure_bn3()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.v9.eval_utils_v9 import logit_np
        T, n = len(starts), len(wav32)
        logits = np.full((T, len(cols_idx)), -10.0, dtype='float32')
        active = np.flatnonzero(~silent)
        for b0 in range(0, len(active), batch_size):
            sel = active[b0:b0 + batch_size]
            batch = np.zeros((len(sel), BN3_WIN), dtype='float32')
            for k, i in enumerate(sel):
                a = int(round(float(starts[i]) * PERCH_SR))
                b = a + BN3_WIN
                sa, sb = max(0, a), min(n, b)
                if sb > sa:
                    batch[k, sa - a:sa - a + (sb - sa)] = wav32[sa:sb]
            preds = self._bn3_sess.run([self._bn3_pred_out], {self._bn3_in: batch})[0][:, cols_idx]
            logits[sel] = logit_np(preds, eps=1e-6).astype('float32')
        return logits

    def _ensure_birdnet(self):
        if self._bn_interp is not None:
            return
        from ai_edge_litert.interpreter import Interpreter
        interp = Interpreter(model_path=str(BIRDNET_MODEL), experimental_preserve_all_tensors=True)
        interp.allocate_tensors()
        self._bn_interp = interp
        self._bn_W_all = interp.get_tensor(164).astype('float32')
        self._bn_b_all = interp.get_tensor(142).astype('float32')
        en_labels = BIRDNET_LABELS_EN.read_text(encoding='utf-8').splitlines()
        sci = [l.split('_', 1)[0] for l in en_labels]
        self._bn_idx16 = [sci.index(l['scientific']) for l in self.album_labels]
        self._bn_non_bird_idx = [
            i for i, l in enumerate(en_labels)
            if any(k in l for k in ['Noise', 'Human', 'Engine', 'Dog', 'Siren', 'Environmental', 'Power tools', 'Fireworks', 'Gun'])
        ]
        mask = np.ones(len(en_labels), dtype=bool)
        mask[self._bn_idx16] = False
        mask[self._bn_non_bird_idx] = False
        self._bn_other_bird_mask = mask

    def _ensure_sota_heads(self, need_v7=False):
        import torch
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if self._sota_cfg is None:
            from scripts.sota.train_and_eval_sota import PerchAnchoredHead, DualFoundationFusionHead
            self._sota_cfg = json.loads((SOTA_V6_DIR / 'sota_config.json').read_text(encoding='utf-8'))
            self._perch_heads = []
            for st in torch.load(SOTA_V6_DIR / 'perch_v6_ensemble.pt', map_location='cpu', weights_only=True):
                m = PerchAnchoredHead(hidden=256, dropout=0.25); m.load_state_dict(st); m.eval()
                self._perch_heads.append(m)
            self._fusion_heads = []
            for st in torch.load(SOTA_V6_DIR / 'fusion_v6_ensemble.pt', map_location='cpu', weights_only=True):
                m = DualFoundationFusionHead(hidden=256, dropout=0.30); m.load_state_dict(st); m.eval()
                self._fusion_heads.append(m)
        if need_v7 and self._triple_heads is None:
            from scripts.v7.train_and_eval_v7 import TripleFoundationHead
            self._triple_heads = []
            for st in torch.load(SOTA_V7_DIR / 'triple_s1_ensemble.pt', map_location='cpu', weights_only=True):
                m = TripleFoundationHead(hidden=256, dropout=0.30); m.load_state_dict(st); m.eval()
                self._triple_heads.append(m)
            rep_super = json.loads((SOTA_V7_DIR / 'report-v7-super.json').read_text(encoding='utf-8'))
            self._v7_super_ths = rep_super['super_thresholds']

    def _run_perch_windows(self, wav32, starts, ends, silent, batch_size=32):
        T = len(starts)
        embs = np.zeros((T, 1536), dtype='float32')
        all_logits = np.full((T, len(self.perch_labels)), -12.0, dtype='float32')
        n = len(wav32)
        active = np.flatnonzero(~silent)
        for b0 in range(0, len(active), batch_size):
            sel = active[b0:b0 + batch_size]
            batch = np.zeros((len(sel), PERCH_WIN), dtype='float32')
            for k, i in enumerate(sel):
                tc = 0.5 * (float(starts[i]) + float(ends[i]))
                a = int(round((tc - 2.5) * PERCH_SR)); b = a + PERCH_WIN
                sa, sb = max(0, a), min(n, b)
                if sb > sa:
                    batch[k, sa - a:sa - a + (sb - sa)] = wav32[sa:sb]
            e_out, l_out = self.perch_sess.run(['embedding', 'label'], {'inputs': batch})
            embs[sel] = e_out
            all_logits[sel] = l_out
        return embs, all_logits

    def _run_convnext_windows(self, wav32, starts, ends, silent, batch_size=32):
        self._ensure_convnext()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.v7.extract_convnext import compute_file_melspec, slice_melspec_batch
        T = len(starts)
        embs = np.zeros((T, 1024), dtype='float32')
        all_logits = np.full((T, len(self._cnx_labels)), -12.0, dtype='float32')
        log_spec = compute_file_melspec(wav32)
        active = np.flatnonzero(~silent)
        for b0 in range(0, len(active), batch_size):
            sel = active[b0:b0 + batch_size]
            ms = slice_melspec_batch(log_spec, starts, ends, sel)
            e_out, l_out = self._cnx_sess.run(['embedding', 'logits'], {'melspec': ms})
            embs[sel] = e_out
            all_logits[sel] = l_out
        return embs, all_logits

    def _run_birdnet_windows(self, wav48, starts, ends, silent):
        self._ensure_birdnet()
        T = len(starts)
        embs = np.zeros((T, 1024), dtype='float32')
        probs16 = np.zeros((T, 16), dtype='float32')
        mob = np.zeros((T,), dtype='float32')
        mnb = np.zeros((T,), dtype='float32')
        inp_idx = self._bn_interp.get_input_details()[0]['index']
        emb_idx = 545
        n = len(wav48)
        for i in range(T):
            if silent[i]:
                continue
            a = int(round(float(starts[i]) * BN_SR))
            chunk = np.zeros((1, BN_WIN), dtype='float32')
            seg = wav48[a:min(n, a + BN_WIN)]
            chunk[0, :len(seg)] = seg
            self._bn_interp.set_tensor(inp_idx, chunk)
            self._bn_interp.invoke()
            emb = self._bn_interp.get_tensor(emb_idx)[0].astype('float32')
            embs[i] = emb
            z_all = emb @ self._bn_W_all.T + self._bn_b_all
            probs16[i] = sigmoid_np(z_all[self._bn_idx16])
            mob[i] = float(sigmoid_np(z_all[self._bn_other_bird_mask].max()))
            mnb[i] = float(sigmoid_np(z_all[self._bn_non_bird_idx].max()))
        return embs, probs16, mob, mnb

    def analyze(self, audio_path, mode='global_v11', threshold=0.5, geo=None, sensitivity='investigador'):
        t0 = time.time()
        audio_path = Path(audio_path)
        sha256 = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        wav32 = decode_mono(audio_path, PERCH_SR)
        duration = len(wav32) / float(PERCH_SR)
        count = max(1, int(np.ceil(max(0.0, duration - 3.0) / HOP_SEC)) + 1)
        starts = np.array([i * HOP_SEC for i in range(count)], dtype='float32')
        ends = np.array([min(duration, i * HOP_SEC + 3.0) for i in range(count)], dtype='float32')
        silent = compute_silent_mask(wav32, starts, ends, sr=PERCH_SR)

        p_embs, p_all_logits = (None, None) if mode == 'global_v11' else self._run_perch_windows(wav32, starts, ends, silent)
        has_geo = bool(geo and geo.get('lat') is not None and geo.get('lon') is not None)
        geo_bn = None
        geo_v3 = None
        if has_geo:
            if mode in ('global_v11', 'mexico_799_v9', 'sota_v9_apache', 'sota_v9_super') and GEO3_MODEL.exists():
                geo_v3 = self.geo_occurrence_all_v3(geo['lat'], geo['lon'], geo.get('week', -1))
            else:
                geo_bn = self.geo_occurrence_all_bn(geo['lat'], geo['lon'], geo.get('week', -1))

        detections = []
        if mode == 'global_v11':
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.v9.eval_utils_v9 import logit_np, acoustic_gated_temporal_v9

            catalog, params = self._ensure_global_v11()
            sens_key = sensitivity if sensitivity in params['sensitivities'] else 'investigador'
            scfg = params['sensitivities'][sens_key]
            orp = params['noisy_or']

            # Regional fast-path if GPS provided: evaluate all species with geo >= 0.002 + top acoustic hits
            n_all = len(catalog)
            p_idx_all = np.array([x['perch_idx'] for x in catalog], dtype=np.int64)
            has_p_all = p_idx_all >= 0
            b3_idx_all = np.array([x['bn3_idx'] for x in catalog], dtype=np.int64)
            g3_idx_all = np.array([x['geo3_idx'] for x in catalog], dtype=np.int64)

            p_tta_full, p_emb = self._run_perch_dense_tta(wav32, starts, ends, silent, return_center_emb=True)
            z_p = np.where(has_p_all[None, :], p_tta_full[:, np.maximum(p_idx_all, 0)] - 9.6, -15.0).astype('float32')
            z_b3, b3_emb = self._run_bn3_dense_tta(wav32, starts, silent, b3_idx_all, return_center_emb=True)

            if geo_v3 is not None:
                occ = np.where(g3_idx_all >= 0, geo_v3[np.maximum(g3_idx_all, 0)], 0.5).astype('float32')
                geo_d = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
            else:
                geo_d = np.zeros((n_all,), dtype='float32')

            # Pure-NumPy Calibrated Noisy-OR (8 params, exact parity with PyTorch & JS!)
            z_or = fuse_noisy_or_np(z_b3, z_p, has_p_all, geo_d, params)

            # Optional ultra-clean linear blend for 'cientifico' mode
            if scfg.get('blend_linear', 0.0) > 0:
                z_lin = np.where(has_p_all[None, :], 0.45 * z_p + 0.70 * z_b3, z_b3) + 0.45 * geo_d[None, :]
                probs_or = acoustic_gated_temporal_v9(z_or, silent)
                probs_lin = acoustic_gated_temporal_v9(z_lin, silent)
                w_lin = float(scfg['blend_linear'])
                probs = (1.0 - w_lin) * probs_or + w_lin * probs_lin
                z_for_pres = (1.0 - w_lin) * z_or + w_lin * z_lin
            else:
                probs = acoustic_gated_temporal_v9(z_or, silent)
                z_for_pres = z_or
            probs[silent] = 0.0

            # Candidate union filter (>=99.5% coverage!)
            zp_m = z_p.copy(); zb_m = z_b3.copy(); zp_m[silent] = -20.0; zb_m[silent] = -20.0
            h_th = float(scfg['h'])
            q_th = float(scfg['q'])
            l_th = float(scfg['l'])
            # Respect explicit user threshold when tightened above preset h_th
            eff_h_th = max(h_th, float(threshold)) if threshold is not None else h_th
            cand = np.flatnonzero((np.maximum(zp_m.max(0), zb_m.max(0)) >= -4.2) | (probs.max(0) >= min(eff_h_th, float(threshold))))
            use_hier = scfg['mode'] == 'hierarchical'

            # Real leave-block-out dual-embedding prototype similarity (fixes dead sim_comb=0 feature!)
            if len(cand) > 0:
                p_uni_c = np.maximum(sigmoid_np(z_b3[:, cand]), sigmoid_np(z_p[:, cand]))
                sim_comb_c = compute_lbo_prototype_sim(p_emb, b3_emb, p_uni_c, silent, excl_radius=PERCH_TTA_EXCL_RADIUS)
                x_pr_all = presence_features_masked(z_for_pres[:, cand], sim_comb_c, geo_d[cand], silent, min_sep=PERCH_TTA_EXCL_RADIUS)
                q_rc_all = eval_presence_head_np(x_pr_all, params)
            else:
                sim_comb_c = np.zeros((count, 0), dtype='float32')
                q_rc_all = np.zeros((0,), dtype='float32')

            for ci, j in enumerate(cand):
                col_p = probs[:, j]
                q_rc = float(q_rc_all[ci])
                mask_col = (col_p >= eff_h_th)
                if use_hier and q_rc >= q_th:
                    ev_loc = np.maximum(z_b3[:, j], z_p[:, j])
                    mask_col = mask_col | ((col_p >= l_th) & ((ev_loc >= -2.0) | (sim_comb_c[:, ci] >= 0.05)))
                mask_col[silent] = False
                if not mask_col.any():
                    continue
                sp = catalog[int(j)]
                segs = merge_windows(starts, ends, col_p, mask_col)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'],
                        'common': sp['common_es'],
                        'common_en': sp['common_en'],
                        'code': sp.get('ebird_code', ''),
                        'taxon_group': sp.get('taxon_group', 'Aves'),
                        'score': round(seg['score'], 4),
                        'recording_presence': round(q_rc, 4),
                        'sensitivity': sens_key,
                        'effective_threshold': round(l_th if (use_hier and q_rc >= q_th) else eff_h_th, 3),
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = f'avescopio-global-v11-apache ({sens_key})'

        elif mode == 'mexico_799_v9':
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9

            catalog = self._ensure_mx799_v9_catalog()
            p_idx = np.array([x['perch_idx'] for x in catalog], dtype=np.int64)
            b3_idx = np.array([x['bn3_idx'] for x in catalog], dtype=np.int64)
            z_p = p_all_logits[:, p_idx]
            z_b3 = self._run_bn3_windows(wav32, starts, ends, silent, b3_idx)
            z_fus = 0.45 * (z_p - 9.6) + 0.70 * z_b3
            if geo_v3 is not None:
                g3_idx = np.array([x.get('geo3_idx', -1) for x in catalog], dtype=np.int64)
                occ = np.where(g3_idx >= 0, geo_v3[np.maximum(g3_idx, 0)], 1.0).astype('float32')
                z_fus = apply_bayesian_geo_logodds(z_fus, occ, lam=0.45, pi_ref=0.50, clip_val=3.0)
            probs = acoustic_gated_temporal_v9(z_fus, silent)
            probs[silent] = 0.0

            cand_cols = np.flatnonzero(probs.max(axis=0) >= threshold)
            for j in cand_cols:
                sp = catalog[j]
                segs = merge_windows(starts, ends, probs[:, j], probs[:, j] >= threshold)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'],
                        'common': sp.get('common_es_mx') or sp['common_es'],
                        'code': sp.get('album_code', '') or sp.get('ebird_code', ''),
                        'score': round(seg['score'], 4), 'effective_threshold': float(threshold),
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'avescopio-mexico-799-v9-apache'

        elif mode == 'sota_v9_apache':
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9

            self._ensure_bn3()
            z_p16 = p_all_logits[:, self.perch_idx16]
            z_b3_16 = self._run_bn3_windows(wav32, starts, ends, silent, self._bn3_idx16)
            z_fus = 0.45 * (z_p16 - 9.6) + 0.70 * z_b3_16
            if geo_v3 is not None:
                occ16 = geo_v3[self._geo3_idx16].astype('float32')
                z_fus = apply_bayesian_geo_logodds(z_fus, occ16, lam=0.45, pi_ref=0.50, clip_val=3.0)
            scores16 = acoustic_gated_temporal_v9(z_fus, silent)
            scores16[silent] = 0.0

            cut = float(threshold)
            for k, sp in enumerate(self.album_labels):
                segs = merge_windows(starts, ends, scores16[:, k], scores16[:, k] >= cut)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'], 'common': sp['common'], 'code': sp['code'],
                        'score': round(seg['score'], 4), 'effective_threshold': cut,
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'avescopio-sota-v9-apache'

        elif mode == 'sota_v9_super':
            import torch
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.sota.train_and_eval_sota import bn_probs_to_logits
            from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9

            self._ensure_sota_heads(need_v7=True)
            self._ensure_bn3()
            wav48 = decode_mono(audio_path, BN_SR)
            b_embs, b_probs16, mob, mnb = self._run_birdnet_windows(wav48, starts, ends, silent)
            c_embs, c_all_logits = self._run_convnext_windows(wav32, starts, ends, silent)
            z_b3_16 = self._run_bn3_windows(wav32, starts, ends, silent, self._bn3_idx16)

            p_logits16 = p_all_logits[:, self.perch_idx16]
            p_max_other = p_all_logits[:, self.perch_other_mask].max(axis=1)
            c_logits16 = c_all_logits[:, self._cnx_idx16]
            c_max_other = c_all_logits[:, self._cnx_other_mask].max(axis=1)

            with torch.no_grad():
                pe, pl, po = torch.tensor(p_embs), torch.tensor(p_logits16), torch.tensor(p_max_other)
                be, bl, bm, bn = torch.tensor(b_embs / 2.0), torch.tensor(bn_probs_to_logits(b_probs16)), torch.tensor(mob), torch.tensor(mnb)
                ce, cl, co = torch.tensor(c_embs), torch.tensor(c_logits16), torch.tensor(c_max_other)
                z6 = sum(m(pe, pl, po, be, bl, bm, bn) for m in self._fusion_heads) / len(self._fusion_heads)
                z7 = sum(m(pe, pl, po, be, bl, bm, bn, ce, cl, co) for m in self._triple_heads) / len(self._triple_heads)
                z_v7 = (0.5 * z6 + 0.5 * z7).numpy().astype('float32')

            z_fus = 0.55 * z_v7 + 0.55 * z_b3_16
            if geo_v3 is not None:
                occ16 = geo_v3[self._geo3_idx16].astype('float32')
                z_fus = apply_bayesian_geo_logodds(z_fus, occ16, lam=0.45, pi_ref=0.50, clip_val=3.0)
            scores16 = acoustic_gated_temporal_v9(z_fus, silent)
            scores16[silent] = 0.0

            cut = float(threshold)
            for k, sp in enumerate(self.album_labels):
                segs = merge_windows(starts, ends, scores16[:, k], scores16[:, k] >= cut)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'], 'common': sp['common'], 'code': sp['code'],
                        'score': round(seg['score'], 4), 'effective_threshold': cut,
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'avescopio-sota-v9-super'

        elif mode == 'mexico_799_v7':
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from scripts.v7.benchmark_mexico_799_triple import acoustic_gated_temporal_799

            catalog = self._ensure_mx799_catalog()
            self._ensure_birdnet()
            wav48 = decode_mono(audio_path, BN_SR)
            b_embs, _, _, _ = self._run_birdnet_windows(wav48, starts, ends, silent)
            _, c_all_logits = self._run_convnext_windows(wav32, starts, ends, silent)

            p_idx = np.array([x['perch_idx'] for x in catalog], dtype=np.int64)
            bn_idx = np.array([x['birdnet_idx'] for x in catalog], dtype=np.int64)
            has_bn = bn_idx >= 0
            cnx_idx = np.array([x['convnext_idx'] for x in catalog], dtype=np.int64)
            has_cnx = cnx_idx >= 0

            z_p = p_all_logits[:, p_idx]
            z_bn = b_embs @ self._bn_W_all[np.maximum(bn_idx, 0)].T + self._bn_b_all[np.maximum(bn_idx, 0)]
            z_bn[:, ~has_bn] = -10.0
            z_c = np.where(has_cnx[None, :], c_all_logits[:, np.maximum(cnx_idx, 0)], -8.0)

            z_fus = 0.55 * (z_p - 9.6) + 0.45 * z_bn + 0.45 * (z_c + 1.5)
            probs = acoustic_gated_temporal_799(z_fus, silent)
            probs[silent] = 0.0
            if geo_bn is not None:
                occ = np.where(has_bn, geo_bn[np.maximum(bn_idx, 0)], 1.0)
                probs = probs * np.where(occ >= 0.03, 1.0, 0.25)[None, :]

            cand_cols = np.flatnonzero(probs.max(axis=0) >= threshold)
            for j in cand_cols:
                sp = catalog[j]
                segs = merge_windows(starts, ends, probs[:, j], probs[:, j] >= threshold)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'], 'common': sp['common_es'], 'code': sp.get('album_code', '') or sp.get('ebird_code', ''),
                        'score': round(seg['score'], 4), 'effective_threshold': float(threshold),
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'avescopio-mexico-799-v7'

        elif mode == 'perch2_global':
            self._ensure_sota_heads(need_v7=False)
            th_logit = float(self._sota_cfg.get('perch_raw_logit_threshold', 10.75))
            probs = sigmoid_np(p_all_logits - th_logit)
            probs[silent] = 0.0
            cand_cols = np.flatnonzero(probs.max(axis=0) >= threshold)
            for j in cand_cols:
                sci = self.perch_labels[j].strip()
                sc_col = probs[:, j].copy()
                if geo_bn is not None:
                    bn_i = self.bn_sci_to_idx.get(sci.lower())
                    if bn_i is not None and geo_bn[bn_i] < 0.03:
                        sc_col *= 0.25
                segs = merge_windows(starts, ends, sc_col, sc_col >= threshold)
                _, common = self.bn_sci_to_es.get(sci.lower(), (sci, sci))
                for seg in segs:
                    detections.append({
                        'scientific': sci, 'common': common, 'code': '',
                        'score': round(seg['score'], 4), 'effective_threshold': float(threshold),
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'perch-2.0-global'

        elif mode == 'sota_v7_super':
            import torch
            from scripts.sota.train_and_eval_sota import bn_probs_to_logits

            self._ensure_sota_heads(need_v7=True)
            wav48 = decode_mono(audio_path, BN_SR)
            b_embs, b_probs16, mob, mnb = self._run_birdnet_windows(wav48, starts, ends, silent)
            c_embs, c_all_logits = self._run_convnext_windows(wav32, starts, ends, silent)

            p_logits16 = p_all_logits[:, self.perch_idx16]
            p_max_other = p_all_logits[:, self.perch_other_mask].max(axis=1)
            c_logits16 = c_all_logits[:, self._cnx_idx16]
            c_max_other = c_all_logits[:, self._cnx_other_mask].max(axis=1)

            with torch.no_grad():
                pe, pl, po = torch.tensor(p_embs), torch.tensor(p_logits16), torch.tensor(p_max_other)
                be, bl, bm, bn = torch.tensor(b_embs / 2.0), torch.tensor(bn_probs_to_logits(b_probs16)), torch.tensor(mob), torch.tensor(mnb)
                ce, cl, co = torch.tensor(c_embs), torch.tensor(c_logits16), torch.tensor(c_max_other)
                z6 = sum(m(pe, pl, po, be, bl, bm, bn) for m in self._fusion_heads) / len(self._fusion_heads)
                z7 = sum(m(pe, pl, po, be, bl, bm, bn, ce, cl, co) for m in self._triple_heads) / len(self._triple_heads)
                scores16 = torch.sigmoid(0.5 * z6 + 0.5 * z7).numpy().astype('float32')
            scores16[silent] = 0.0
            if geo_bn is not None:
                occ16 = geo_bn[self._bn_idx16]
                scores16 = scores16 * np.where(occ16 >= 0.03, 1.0, 0.25)[None, :]

            ths = self._v7_super_ths
            for k, sp in enumerate(self.album_labels):
                cut = max(float(threshold), float(ths[k]))
                segs = merge_windows(starts, ends, scores16[:, k], scores16[:, k] >= cut)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'], 'common': sp['common'], 'code': sp['code'],
                        'score': round(seg['score'], 4), 'effective_threshold': cut,
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })
            model_version = 'avescopio-sota-v7-super'

        else:
            import torch
            from avescopio.custom_head import refine_sequence
            from scripts.sota.train_and_eval_sota import bn_probs_to_logits, norm_perch_other

            self._ensure_sota_heads(need_v7=False)
            p_logits16 = p_all_logits[:, self.perch_idx16]
            p_max_other = p_all_logits[:, self.perch_other_mask].max(axis=1)
            po_norm = norm_perch_other(p_max_other)

            if mode == 'sota_fusion_v6':
                wav48 = decode_mono(audio_path, BN_SR)
                b_embs, b_probs16, mob, mnb = self._run_birdnet_windows(wav48, starts, ends, silent)
                with torch.no_grad():
                    pe_t, pl_t, po_t = torch.tensor(p_embs), torch.tensor(p_logits16), torch.tensor(p_max_other)
                    be_t = torch.tensor(b_embs / 2.0)
                    bl_t = torch.tensor(bn_probs_to_logits(b_probs16))
                    bmob_t, bmnb_t = torch.tensor(mob), torch.tensor(mnb)
                    z = sum(m(pe_t, pl_t, po_t, be_t, bl_t, bmob_t, bmnb_t) for m in self._fusion_heads) / len(self._fusion_heads)
                    raw16 = torch.sigmoid(z).numpy()
                cfg = self._sota_cfg['fusion_v6']
                comb_mob = np.maximum(mob, po_norm).astype('float32')
                comb_mnb = mnb
                model_version = 'avescopio-sota-fusion-v6'
            else:
                with torch.no_grad():
                    pe_t, pl_t, po_t = torch.tensor(p_embs), torch.tensor(p_logits16), torch.tensor(p_max_other)
                    z = sum(m(pe_t, pl_t, po_t) for m in self._perch_heads) / len(self._perch_heads)
                    raw16 = torch.sigmoid(z).numpy()
                cfg = self._sota_cfg['perch_v6']
                comb_mob = po_norm
                comb_mnb = np.zeros((count,), dtype='float32')
                model_version = 'avescopio-sota-perch-v6'

            pp = cfg.get('postprocess')
            if pp:
                dummy = {'labels': self.labels17, 'postprocess': pp}
                p17 = np.concatenate([raw16, np.zeros((count, 1), dtype='float32')], axis=1)
                scores16 = refine_sequence(dummy, p17, max_other_bird=comb_mob, max_non_bird=comb_mnb, silent=silent)[:, :16]
            else:
                scores16 = raw16
            scores16[silent] = 0.0
            if geo_bn is not None:
                self._ensure_birdnet()
                occ16 = geo_bn[self._bn_idx16]
                scores16 = scores16 * np.where(occ16 >= 0.03, 1.0, 0.25)[None, :]

            ths = cfg['thresholds']
            for k, sp in enumerate(self.album_labels):
                cut = max(float(threshold), float(ths[k]))
                segs = merge_windows(starts, ends, scores16[:, k], scores16[:, k] >= cut)
                for seg in segs:
                    detections.append({
                        'scientific': sp['scientific'], 'common': sp['common'], 'code': sp['code'],
                        'score': round(seg['score'], 4), 'effective_threshold': cut,
                        'start': round(seg['start'], 2), 'end': round(seg['end'], 2),
                        'window_count': seg['window_count'], 'status': 'pending',
                    })

        detections.sort(key=lambda d: d['score'], reverse=True)
        return {
            'file': audio_path.name,
            'audio_sha256': sha256,
            'duration': round(duration, 2),
            'windows': count,
            'mode': mode,
            'model_version': model_version,
            'runtime_backend': self.provider,
            'elapsed_seconds': round(time.time() - t0, 3),
            'geo_filter': geo if (geo_bn is not None or geo_v3 is not None) else None,
            'detections': detections,
        }
