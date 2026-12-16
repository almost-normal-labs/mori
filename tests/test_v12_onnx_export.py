"""Verify Mori v12 standalone ONNX exports (checksums, dynamic shapes, Dual & BN3-only parity)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V12_DIR = ROOT / "models/mori-v12"
sys.path.insert(0, str(ROOT))


@unittest.skipUnless(
    importlib.util.find_spec("onnxruntime") and (V12_DIR / "mori-v12-temporal-fp16.onnx").exists(),
    "Requires onnxruntime and exported Mori v12 ONNX files",
)
class TestV12OnnxExport(unittest.TestCase):
    def test_checksums_and_dynamic_inference(self):
        import onnxruntime as ort

        meta = json.loads((V12_DIR / "mori-v12-runtime-meta.json").read_text(encoding="utf-8"))
        for fname in ("mori-v12-temporal-fp16.onnx", "mori-v12-presence.onnx"):
            path = V12_DIR / fname
            self.assertTrue(path.exists())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["files"][fname]["sha256"])

        sess_t = ort.InferenceSession(str(V12_DIR / "mori-v12-temporal-fp16.onnx"), providers=["CPUExecutionProvider"])
        sess_p = ort.InferenceSession(str(V12_DIR / "mori-v12-presence.onnx"), providers=["CPUExecutionProvider"])

        rng = np.random.default_rng(7)
        for B, T in ((1, 10), (5, 64)):
            x = rng.normal(0.0, 1.0, size=(B, T, 32)).astype(np.float32)
            x[:, :, 12:15] = [0.0, 1.0, 0.0]  # BN3-only mobile mode
            m = x[..., 12:15] > 0.5
            pair = np.stack([m[..., 0] & m[..., 1], m[..., 0] & m[..., 2], m[..., 1] & m[..., 2]], -1)
            x[..., :9] *= np.concatenate([m, m, m], -1)
            x[..., 9:12] *= pair
            x[..., 27:30] *= m[..., 2:3]
            out = sess_t.run(["logits"], {"features": x})[0]
            self.assertEqual(out.shape, (B, T))
            self.assertTrue(np.isfinite(out).all())

        p = rng.normal(0.0, 1.0, size=(12, 11)).astype(np.float32)
        q = sess_p.run(["presence_logits"], {"presence_features": p})[0]
        self.assertEqual(q.shape, (12,))
        self.assertTrue(np.isfinite(q).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
    def test_pytorch_vs_onnx_parity(self):
        import onnxruntime as ort
        import torch
        from torch import nn
        from avescopio.v12_model import build_torch_v12_modules

        ckpt = torch.load(V12_DIR / "mori-v12-p1.pt", map_location="cpu", weights_only=True)
        m_ref = build_torch_v12_modules()
        ref_net = nn.ModuleDict({"gate": m_ref.ContextualGateFusion(0.0), "temporal": m_ref.MoriV12TemporalNet()}).eval()
        ref_head = m_ref.MoriV12PresenceHead().eval()
        ref_head.load_state_dict(ckpt["presence"])

        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1.2, size=(4, 32, 32)).astype(np.float32)
        x[0:2, :, 12:15] = [1.0, 1.0, 0.0]  # Dual
        x[2:4, :, 12:15] = [0.0, 1.0, 0.0]  # BN3-only
        m = x[..., 12:15] > 0.5
        pair = np.stack([m[..., 0] & m[..., 1], m[..., 0] & m[..., 2], m[..., 1] & m[..., 2]], -1)
        x[..., :9] *= np.concatenate([m, m, m], -1)
        x[..., 9:12] *= pair
        x[..., 27:30] *= m[..., 2:3]

        with torch.no_grad():
            xt = torch.from_numpy(x)
            ref_z = np.zeros((4, 32), dtype=np.float32)
            for sd in ckpt["temporal"]:
                ref_net.load_state_dict(sd)
                ref_z += ref_net["temporal"](xt, ref_net["gate"](xt)).numpy() / len(ckpt["temporal"])

        sess_t = ort.InferenceSession(str(V12_DIR / "mori-v12-temporal-fp16.onnx"), providers=["CPUExecutionProvider"])
        got_z = sess_t.run(["logits"], {"features": x})[0]
        self.assertLess(float(np.max(np.abs(ref_z - got_z))), 2e-3)

        p = rng.normal(0.0, 1.0, size=(8, 11)).astype(np.float32)
        with torch.no_grad():
            pt = torch.from_numpy(p)
            ref_q = ref_head(pt[:, :6], *pt[:, 6:].unbind(1)).numpy()
        sess_p = ort.InferenceSession(str(V12_DIR / "mori-v12-presence.onnx"), providers=["CPUExecutionProvider"])
        got_q = sess_p.run(["presence_logits"], {"presence_features": p})[0]
        self.assertLess(float(np.max(np.abs(ref_q - got_q))), 1e-5)


if __name__ == "__main__":
    unittest.main()
