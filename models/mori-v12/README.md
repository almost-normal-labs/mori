# Mori v12 · `mori-v12-p1.1`

| File | Size | What it is |
|---|---:|---|
| `mori-v12-p1.pt` | 2.0 MB | Final expert-gated head (PyTorch state dicts + embedded manifest). Load with `torch.load(path, map_location="cpu", weights_only=True)`. |
| `manifest.json` | 38 KB | Features, candidate columns, training config, per-fold OOF metrics, calibration and presets. |
| `report_v12_vs_baselines_completo.json` | 45 KB | Official 5-site, 5-continent held-out evaluation vs Perch 2.0, BirdNET+ V3.0, v9 and v11 (equal 3-view TTA). |

SHA-256 of `mori-v12-p1.pt`: `4b014a38993440763087221761feeabe2d8acf8a7afde082090d36c40a6bfd89`

The head needs the foundation models (Perch 2.0, BirdNET+ V3.0, Geomodel V3.0.5), distributed separately. Summary and caveats: [`docs/REPORT_MORI_V12.md`](../../docs/REPORT_MORI_V12.md).
