"""Export Mori v12 PyTorch checkpoint (mori-v12-p1.pt) to standalone ONNX (opset 18, zero custom ops).

Produces:
  - mori-v12-temporal.onnx       (FP32, 3-seed ContextualGateFusion + MoriV12TemporalNet ensemble, ~2.0 MB)
  - mori-v12-temporal-fp16.onnx  (FP16 weights with FP32 I/O, ~1.0 MB, ideal for ~72 MB offline mobile packs)
  - mori-v12-presence.onnx       (FP32, MoriV12PresenceHead, ~4 KB)
  - mori-v12-runtime-meta.json   (JSON calibration, adapter reference, presets, SHA-256 hashes — zero PyTorch needed)

Verifies exact numerical parity against PyTorch across multi-expert (Perch+BN3) and single-expert (BN3-only)
inputs with dynamic [B, T] shapes via ONNX Runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avescopio.v12_model import FEATURES, build_torch_v12_modules  # noqa: E402


class MoriV12TemporalEnsembleExport(nn.Module):
    """Exportable eval-only 3-seed ensemble: [B, T, 32] -> [B, T] fused temporal logits."""

    def __init__(self, state_dicts: list[dict]):
        super().__init__()
        m = build_torch_v12_modules()
        members = []
        for sd in state_dicts:
            member = nn.ModuleDict({
                "gate": m.ContextualGateFusion(expert_dropout=0.0),
                "temporal": m.MoriV12TemporalNet(),
            })
            member.load_state_dict(sd)
            member.eval()
            members.append(member)
        self.members = nn.ModuleList(members)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [B, T, 32] float32
        mask = features[..., 12:15] > 0.5
        any_mask = mask.any(dim=-1)
        pair = torch.stack([
            mask[..., 0] & mask[..., 1],
            mask[..., 0] & mask[..., 2],
            mask[..., 1] & mask[..., 2],
        ], dim=-1)
        mask_f = mask.to(features.dtype)
        clean_x = torch.cat([
            features[..., :9] * torch.cat([mask_f, mask_f, mask_f], dim=-1),
            features[..., 9:12] * pair.to(features.dtype),
            mask_f,
            features[..., 15:27],
            features[..., 27:30] * mask_f[..., 2:3],
            features[..., 30:],
        ], dim=-1)
        neg_inf = torch.tensor(-1e4, dtype=features.dtype, device=features.device)
        total = None
        for member in self.members:
            raw = member["gate"].gate(clean_x)
            score = torch.where(mask, raw, neg_inf)
            w = torch.softmax(score, dim=-1) * mask_f
            base = torch.where(any_mask, (w * clean_x[..., :3]).sum(dim=-1),
                               torch.tensor(-80.0, dtype=features.dtype, device=features.device))
            out = member["temporal"](clean_x, base)
            total = out if total is None else (total + out)
        return total / float(len(self.members))


class MoriV12PresenceExport(nn.Module):
    """Exportable eval-only presence head: [B, 11] -> [B] logits."""

    def __init__(self, state_dict: dict):
        super().__init__()
        self.head = build_torch_v12_modules().MoriV12PresenceHead()
        self.head.load_state_dict(state_dict)
        self.head.eval()

    def forward(self, presence_features: torch.Tensor) -> torch.Tensor:
        return self.head.net(presence_features).squeeze(-1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pack_fp16_weights(src_onnx: Path, dst_onnx: Path):
    """Store large FP32 initializers (>=256 elems) as FP16 with inline Cast back to FP32 for universal mobile ORT."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_onnx))
    graph = model.graph
    new_inits = []
    cast_nodes = []
    converted = 0
    for init in list(graph.initializer):
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                fp16_name = init.name + "__fp16"
                arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(helper.make_node(
                    "Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT,
                    name=f"Cast_{converted}",
                ))
                converted += 1
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))


def export_v12(ckpt_path: Path, out_dir: Path, opset: int = 18) -> dict:
    import onnx
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = ckpt["manifest"]
    if meta["version"] != "mori-v12-p1.1" or meta["features"] != list(FEATURES):
        raise ValueError("Incompatible Mori v12 checkpoint schema")

    temporal = MoriV12TemporalEnsembleExport(ckpt["temporal"]).eval()
    presence = MoriV12PresenceExport(ckpt["presence"]).eval()

    temp_fp32 = out_dir / "mori-v12-temporal.onnx"
    temp_fp16 = out_dir / "mori-v12-temporal-fp16.onnx"
    pres_fp32 = out_dir / "mori-v12-presence.onnx"

    dummy_x = torch.randn(4, 32, 32, dtype=torch.float32)
    dummy_x[:, :, 12:15] = torch.tensor([1.0, 1.0, 0.0])
    dummy_p = torch.randn(4, 11, dtype=torch.float32)

    # Export with legacy TorchScript ONNX exporter (single inline file, clean GRU/Conv1d ops, zero external .data)
    with torch.no_grad():
        torch.onnx.export(
            temporal,
            (dummy_x,),
            str(temp_fp32),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "species", 1: "frames"}, "logits": {0: "species", 1: "frames"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        torch.onnx.export(
            presence,
            (dummy_p,),
            str(pres_fp32),
            input_names=["presence_features"],
            output_names=["presence_logits"],
            dynamic_axes={"presence_features": {0: "species"}, "presence_logits": {0: "species"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx.checker.check_model(onnx.load(str(temp_fp32)))
    onnx.checker.check_model(onnx.load(str(pres_fp32)))
    _pack_fp16_weights(temp_fp32, temp_fp16)

    # Exact parity verification across Dual (Perch+BN3), BN3-only, and masked species at multiple lengths
    rng = np.random.default_rng(123)
    sess_t32 = ort.InferenceSession(str(temp_fp32), providers=["CPUExecutionProvider"])
    sess_t16 = ort.InferenceSession(str(temp_fp16), providers=["CPUExecutionProvider"])
    sess_p32 = ort.InferenceSession(str(pres_fp32), providers=["CPUExecutionProvider"])

    # Reference original PyTorch modules directly from avescopio.v12_model
    m_ref = build_torch_v12_modules()
    ref_net = nn.ModuleDict({"gate": m_ref.ContextualGateFusion(0.0), "temporal": m_ref.MoriV12TemporalNet()}).eval()
    ref_head = m_ref.MoriV12PresenceHead().eval()
    ref_head.load_state_dict(ckpt["presence"])

    max_diff_fp32, max_diff_fp16 = 0.0, 0.0
    for T in (12, 40, 128):
        x_np = rng.normal(0.0, 1.5, size=(6, T, 32)).astype(np.float32)
        x_np[0:2, :, 12:15] = [1.0, 1.0, 0.0]  # Perch + BN3 (Dual)
        x_np[2:4, :, 12:15] = [0.0, 1.0, 0.0]  # BN3-only (ultra-light mobile)
        x_np[4:5, :, 12:15] = [1.0, 0.0, 0.0]  # Perch-only
        x_np[5:6, :, 12:15] = [0.0, 0.0, 0.0]  # Uncovered species
        # Zero unavailable expert slots (matches build_v12_features_np contract)
        m_np = x_np[..., 12:15] > 0.5
        pair_np = np.stack([m_np[..., 0] & m_np[..., 1], m_np[..., 0] & m_np[..., 2], m_np[..., 1] & m_np[..., 2]], -1)
        x_np[..., :9] *= np.concatenate([m_np, m_np, m_np], -1)
        x_np[..., 9:12] *= pair_np
        x_np[..., 27:30] *= m_np[..., 2:3]
        x_t = torch.from_numpy(x_np)
        with torch.no_grad():
            ref_out = np.zeros((6, T), dtype=np.float32)
            for sd in ckpt["temporal"]:
                ref_net.load_state_dict(sd)
                base = ref_net["gate"](x_t)
                ref_out += ref_net["temporal"](x_t, base).numpy() / len(ckpt["temporal"])
        got32 = sess_t32.run(["logits"], {"features": x_np})[0]
        got16 = sess_t16.run(["logits"], {"features": x_np})[0]
        max_diff_fp32 = max(max_diff_fp32, float(np.max(np.abs(ref_out - got32))))
        max_diff_fp16 = max(max_diff_fp16, float(np.max(np.abs(ref_out - got16))))

    p_np = rng.normal(0.0, 1.0, size=(32, 11)).astype(np.float32)
    with torch.no_grad():
        p_t = torch.from_numpy(p_np)
        ref_p = ref_head(p_t[:, :6], *p_t[:, 6:].unbind(1)).numpy()
    got_p = sess_p32.run(["presence_logits"], {"presence_features": p_np})[0]
    max_diff_pres = float(np.max(np.abs(ref_p - got_p)))

    if max_diff_fp32 > 1e-4 or max_diff_pres > 1e-5 or max_diff_fp16 > 5e-3:
        raise AssertionError(
            f"ONNX parity check failed: temporal_fp32={max_diff_fp32:.2e}, "
            f"temporal_fp16={max_diff_fp16:.2e}, presence={max_diff_pres:.2e}"
        )

    # Compact species-agnostic calibration metadata (no 1500-element zero array needed)
    cal_raw = meta["calibration"]
    cal_compact = {
        "species_agnostic": len(set(cal_raw.get("groups", [0]))) == 1,
        "raw_temperature": cal_raw["raw_temperature"],
        "temperature": cal_raw["temperature"],
        "bias": cal_raw["bias"],
        "group_bias": cal_raw["group_bias"][:1] if len(set(cal_raw.get("groups", [0]))) == 1 else cal_raw["group_bias"],
    }

    runtime_meta = {
        "version": meta["version"],
        "opset": opset,
        "license": "Apache-2.0",
        "features": meta["features"],
        "block": meta["block"],
        "halo": meta["halo"],
        "ensemble_seeds": meta["config"]["seeds"],
        "calibration": cal_compact,
        "adapter_reference": meta["adapter_reference"],
        "presets": meta["presets"],
        "selected_preset": meta["selected_preset"],
        "config_hash": meta["config_hash"],
        "parity_max_abs_diff": {
            "temporal_fp32": round(max_diff_fp32, 8),
            "temporal_fp16": round(max_diff_fp16, 6),
            "presence_fp32": round(max_diff_pres, 8),
        },
        "files": {
            p.name: {"bytes": p.stat().st_size, "mb": round(p.stat().st_size / 1e6, 3), "sha256": _sha256(p)}
            for p in (temp_fp32, temp_fp16, pres_fp32)
        },
    }
    meta_path = out_dir / "mori-v12-runtime-meta.json"
    meta_path.write_text(json.dumps(runtime_meta, indent=2), encoding="utf-8")

    print("=== Exportación ONNX Mori v12 completada y verificada ===")
    for name, info in runtime_meta["files"].items():
        print(f"  {name:30s} {info['mb']:6.3f} MB  sha256={info['sha256'][:12]}...")
    print(f"  mori-v12-runtime-meta.json     {meta_path.stat().st_size/1e6:6.3f} MB")
    print(f"  Paridad máx PyTorch↔ONNX -> temporal FP32: {max_diff_fp32:.2e} | FP16: {max_diff_fp16:.2e} | presence: {max_diff_pres:.2e}")
    return runtime_meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "models/mori-v12/mori-v12-p1.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models/mori-v12")
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()
    export_v12(args.ckpt, args.out_dir, opset=args.opset)


if __name__ == "__main__":
    main()
