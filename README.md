# mori. — Almost Normal Labs

**Global, 100% Apache-2.0 bioacoustic species detector (`11,377` taxa / `9,788` birds) for PC & Offline Mobile.**  
*Listen. Identify. Document.*

Mori Global v11 combines two complementary `32 kHz` Apache-2.0 foundation models (**Google Perch 2.0** + **Cornell BirdNET+ V3.0 Global 12K**), **Geomodel V3.0.5** Bayesian log-odds priors, an **8-parameter Calibrated Noisy-OR fusion** (`<1 KB`), and a **two-stage hierarchical presence & activity decoder** (`<6 KB`, pure NumPy & pure JavaScript).

Evaluated strictly zero-shot with **zero leakage across all 6 inhabited continents** (`561` real recordings, `10.90 h`, `334` wild species), Mori Global v11 outperforms Google Perch 2.0 and Cornell BirdNET+ V3.0 on **6/6 continents** in both Macro AP and Window F1 while producing fewer absent ghost species than either standalone model.

---

## Key Results (5 Completely Unseen Continents · 250 Wild Species · 0% Leakage)

| Model (`100% Apache-2.0`) | Macro AP | WinP | WinR | WinF1 | RecSpR | Ghost Spp. |
|---|---:|---:|---:|---:|---:|---:|
| Google Perch 2.0 + GeoV3 (`413 MB`) | 0.4257 | 69.4% | 18.5% | 0.226 | 26.3% | 71 |
| Cornell BirdNET+ V3.0 + GeoV3 (`345 MB`) | 0.4677 | 66.2% | 28.2% | 0.336 | 41.0% | 66 |
| **Mori · Científico (`v9 Dual`)** | **0.5046** | **74.6%** | 21.0% | 0.273 | 29.7% | **39** |
| **Mori Global v11 · Noisy-OR (`@0.50`)** | 0.5024 | 66.8% | 28.7% | 0.346 | 39.9% | 61 |
| **Mori Global v11 · Jerárquico (`Investigador`)** | 0.5024 | 62.7% | **32.5%** | **0.370** | 37.6% | **55** |

On the sealed 6th continent (**Mexico 799**, `202` recordings, `5.42 h`, `84` wild species), **Mori Dual Mobile INT8 (`71.1 MB`)** retains **`99.93%`** of desktop v9 AP (`0.7090` vs `0.7095`), reaching `63.9%` WinR / `0.670` WinF1 and **`90.5%` expedition species recovery (`76/84`)** offline on a phone.

---

## Quickstart

### 1. PC Global Server (`11,377` taxa, 3 sensitivities: `cientifico`, `investigador`, `excursionista`)
```bash
pip install -r requirements.txt
python -m avescopio.sota_server --preload
```

### 2. Compile Offline Mobile Packs (`<3 s`, INT8, opset 18, zero custom ops)
```bash
# Full Planet (11,377 taxa -> 97.92 MB)
python scripts/v11/build_regional_mobile_pack.py --region global --bn3-only --quant int8

# Regional Ultra-Light (e.g., Europe 633 spp. -> 34.04 MB)
python scripts/v11/build_regional_mobile_pack.py --region europe --bn3-only --quant int8
```

---

## Documentation & Open Science
- [Full Technical Paper](docs/PAPER_MORI_GLOBAL.md)
- [Model Card](docs/MODEL_CARD.md)
- [Licenses, Attribution & Dataset Provenance](docs/LICENSE_AND_PROVENANCE.md)

*Note: Foundation weights (`Perch 2.0`, `BirdNET+ V3.0`, `Geomodel V3.0.5`) and compiled offline mobile `.onnx` packs are distributed separately (Hugging Face / Zenodo) to keep this Git repository lightweight; internal Python package paths retain codename `avescopio` for backward compatibility.*

---

**License:** Apache-2.0 · **Organization:** [Almost Normal Labs](https://github.com/almost-normal-labs)
