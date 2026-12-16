# mori. v1 · model files (internal release `mori-v12-p1.1`)

`mori. v1` is the public name; files and scripts keep the `v12` technical ID for backward compatibility.

| File | Size | What it is |
|---|---:|---|
| `mori-v12-p1.pt` | 2.02 MB | Final 3-seed expert-gated head (PyTorch state dicts + embedded manifest). Load with `torch.load(path, map_location="cpu", weights_only=True)`. |
| `mori-v12-temporal-fp16.onnx` | 1.08 MB | Standalone ONNX (opset 18, FP16 weights / FP32 I/O) used by `mori. v1 Pocket` and CPU/GPU runtimes without PyTorch (`max diff 7.29e-4` vs PyTorch). |
| `mori-v12-presence.onnx` | 4 KB | Standalone ONNX (opset 18, FP32) recording-level presence head (`max diff 9.54e-7` vs PyTorch). |
| `mori-v12-runtime-meta.json` | 2 KB | Calibration scalars, adapter reference, presets, and SHA-256 checksums for zero-PyTorch runtimes. |
| `manifest.json` | 38 KB | Features, candidate columns, training config, per-fold OOF metrics, calibration and presets. |
| `report_v12_vs_baselines_completo.json` | 45 KB | Official 5-site, 5-continent held-out evaluation vs Perch 2.0, BirdNET+ V3.0, v9 and v11 (equal 3-view TTA). |

SHA-256 of `mori-v12-p1.pt`: `4b014a38993440763087221761feeabe2d8acf8a7afde082090d36c40a6bfd89`

Re-export or verify ONNX parity locally with `python scripts/v12/export_v12_onnx.py`. The `mori. v1 Pocket` builder (`scripts/v11/build_regional_mobile_pack.py --head v12`) bundles `mori-v12-temporal-fp16.onnx` + `mori-v12-presence.onnx` + `mori-v12-runtime-meta.json` (~1.09 MB) into INT8/FP16 ONNX packs: Global Dual `182.43 MB` (`11,377` taxa), Mexico Dual `~72.2 MB`, Europe BN3-only `~35.1 MB`. Targets ONNX Runtime Mobile and Python (not the legacy `web/dist/` UI). Summary and caveats: [`docs/REPORT_MORI_V12.md`](../../docs/REPORT_MORI_V12.md).
