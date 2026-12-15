"""Mori P1 sequential extractor (Apache-2.0). Local model files only.

Example: python scripts/v12/extract_v12_features.py clip.wav catalog.json cache
    --perch p.onnx --bn3 b.onnx --geo3 g.onnx --lat 19 --lon -99
    [--with-birdcode --birdcode bc.onnx --frame-rate 7.6]
Use the export's exact native frame rate. Output directory printed on success
can be passed as 'cache' to train_v12_oof. Cached features are pre-calibration.
"""
import argparse
import gc
import hashlib
import json
from math import gcd
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avescopio.p0_core import compute_silent_mask, geo_annual_occurrence, logit_np
from avescopio.v12_model import EXPERTS, catalog_indices
from scripts.v12.birdcode_adapter import BirdCodeAdapter, SR, align_frames_np


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _gather(x, indices):
    """Project final axis. A lump is the maximum of its native scores."""
    main = np.array([idx[0] if idx else -1 for idx in indices])
    y = x[..., np.maximum(main, 0)]
    y[..., main < 0] = 0
    for j, idx in enumerate(indices):
        if len(idx) > 1:
            y[..., j] = x[..., idx].max(-1)
    return y


def _crop(wav, offsets, width):
    batch = np.zeros((len(offsets), width), np.float32)
    for j, start in enumerate(offsets):
        a, b = max(0, start), min(len(wav), start+width)
        if a < b:
            batch[j, a-start:b-start] = wav[a:b]
    return batch


def _classifier(session, source, wav, centers, width, indices, batch_size):
    perch = source == "perch"
    step = int((.75 if perch else .5)*SR)
    offsets = (centers[:, None] + np.array([0, -step, step])-width//2).ravel()
    inp = session.get_inputs()[0]
    if isinstance(inp.shape[-1], int) and inp.shape[-1] != width:
        raise ValueError(f"{source} export does not support {width/SR:g}s audio")
    outputs = session.get_outputs()
    pred = "label" if perch else max(outputs, key=lambda o: o.shape[-1]
                                       if isinstance(o.shape[-1], int) else 0).name
    emb = next((o.name for o in outputs if o.name != pred and
                (o.name == "embedding" or (not perch and len(o.shape) == 2))), None)
    views, vectors = [], []
    for i in range(0, len(offsets), batch_size):
        batch = _crop(wav, offsets[i:i+batch_size], width)
        result = session.run([pred, emb] if emb else [pred], {inp.name: batch})
        views.append(result[0]-9.6 if perch else logit_np(result[0]))
        if emb:
            vectors.append(result[1])
    native = np.vstack(views).reshape(len(centers), 3, -1)
    data = {"views": _gather(native, indices).transpose(0, 2, 1)}
    # Rank against the entire backbone vocabulary before any regional filtering.
    mean = native.mean(1)
    if mean.shape[1] > 1:
        top2, top1 = np.partition(mean, -2, axis=1)[:, -2:].T
        rival = np.where(mean == top1[:, None], top2[:, None], top1[:, None])
        data["margin"] = _gather(mean-rival, indices)
    if emb:
        data["embedding"] = np.vstack(vectors)[::3]
    return data


def _sed_block(adapter, wav, starts, ends, indices, chunk):
    # Use a fixed recording-wide native chunk grid. Window boundaries may
    # cross chunks. Track each contributing detector input's full support.
    parts = []
    for i in range(starts[0]//chunk, (ends[-1]-1)//chunk+1):
        offset = i*chunk
        p, a, b = adapter.frames(wav[offset:offset+chunk], SR)
        parts.append((_gather(p, indices), a*SR+offset, b*SR+offset))
    frames = [np.concatenate(v) for v in zip(*parts)]
    sed = align_frames_np(*frames, starts, ends)
    return {"sed": sed, "views": logit_np(sed[..., :1])}


def _save(path, **fields):
    arrays = {key: x.astype(np.float16) if x.dtype.kind == "f" else x for key, x in fields.items()}
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError(f"Nonfinite data in {path}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract_recording(wav, catalog, cache, factories, model_ids, lat, lon, *,
                      hop=1.5, bn3_window_sec=3., block=128, batch_size=8, sed_seconds=10):
    """Factories create fresh sessions, one live at a time. model_ids must
    identify model content and backend options, including native SED rate.
    """
    wav = np.asarray(wav, np.float32)
    if (wav.ndim != 1 or not len(wav) or hop not in (.5, 1.5) or bn3_window_sec not in (3., 5.)
            or min(block, batch_size, sed_seconds) < 1 or not np.isfinite(wav).all()):
        raise ValueError("Invalid audio or extraction parameters")
    sources = ["perch", "bn3"] + (["birdcode"] if "birdcode" in factories else []) + ["geo3"]
    cfg = dict(version="mori-v12-p1.1", audio=hashlib.sha256(wav.tobytes()).hexdigest(),
               catalog=hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest(),
               models={s: model_ids[s] for s in sources}, lat=lat, lon=lon, hop=hop,
               bn3_window_sec=bn3_window_sec, block=block, sed_seconds=sed_seconds)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    root = Path(cache)/key
    root.mkdir(parents=True, exist_ok=True)
    starts = np.arange(0, max(1, len(wav)-int(1.5*SR)), int(hop*SR))
    ends = np.minimum(starts+3*SR, len(wav))
    centers = (starts+ends)//2
    silent = compute_silent_mask(wav, starts/SR, ends/SR)
    a = np.maximum(centers-int(3.25*SR), 0)
    b = np.minimum(centers+int(3.25*SR), len(wav))
    chunk = int(sed_seconds*SR)
    if "birdcode" in sources:
        a = np.minimum(a, starts//chunk*chunk)
        b = np.maximum(b, np.minimum(len(wav), ((ends-1)//chunk+1)*chunk))
    rms = np.array([np.sqrt(np.mean(wav[i:j]**2)) for i, j in zip(starts, ends)])
    db = 20*np.log10(np.maximum(rms, 1e-7))
    floor = np.percentile(db, 15)
    masks = np.array([[m in sources and row["has_"+m] for m in EXPERTS] for row in catalog])
    _save(root/"grid.npz", starts=starts, ends=ends, a=a, b=b, silent=silent, coverage=masks,
          has_geo3=np.array([row["has_geo3"] for row in catalog]), db=db, snr=db-floor)
    for source in sources:
        indices = catalog_indices(catalog, source)
        session = None
        try:
            for i in range(0, 1 if source == "geo3" else len(starts), block):
                path = root/f"{source}-{i:08d}.npz"
                if path.exists():
                    continue
                if session is None:
                    session = factories[source]()
                sl = slice(i, i+block)
                if source == "geo3":
                    annual = geo_annual_occurrence(session, session.get_inputs()[0].name,
                                                   session.get_outputs()[0].name, lat, lon)
                    fields = {"occurrence": _gather(annual, indices)}
                elif source == "birdcode":
                    fields = _sed_block(session, wav, starts[sl], ends[sl], indices, chunk)
                else:
                    width = int((5. if source == "perch" else bn3_window_sec)*SR)
                    fields = _classifier(session, source, wav, centers[sl], width, indices, batch_size)
                _save(path, **fields)
        finally:
            del session
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
                sys.modules["torch"].cuda.empty_cache()
    (root/"manifest.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return root


def load_cache(root, columns=None):
    """Load one recording. A frozen regional subset may be passed for training."""
    root = Path(root)
    cfg = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    cols = slice(None) if columns is None else np.asarray(columns, int)
    with np.load(root/"grid.npz") as grid:
        data = {k: grid[k] for k in grid.files}
    if columns is not None and (cols.ndim != 1 or not len(cols) or len(np.unique(cols)) != len(cols)
                                or cols.min() < 0 or cols.max() >= len(data["coverage"])):
        raise ValueError("Expected distinct in-range catalog columns")
    for k in ("coverage", "has_geo3"):
        data[k] = data[k][cols]
    with np.load(root/"geo3-00000000.npz") as geo:
        data["occurrence"] = geo["occurrence"][cols].astype(np.float32)
    n, c = len(data["a"]), len(data["coverage"])
    z = np.zeros((n, c, 3), np.float32)
    std, margins = np.zeros_like(z), np.zeros_like(z)
    for m, source in enumerate(EXPERTS):
        if source not in cfg["models"]:
            continue
        for i in range(0, n, cfg["block"]):
            sl = slice(i, i+cfg["block"])
            with np.load(root/f"{source}-{i:08d}.npz") as pack:
                views = pack["views"][:, cols].astype(np.float32)
                z[sl, :, m], std[sl, :, m] = views.mean(-1), views.std(-1)
                if "margin" in pack:
                    margins[sl, :, m] = pack["margin"][:, cols]
                if "embedding" in pack:
                    key = ("p_emb", "b_emb")[m]
                    if key not in data:
                        data[key] = np.empty((n, pack["embedding"].shape[-1]), np.float16)
                    data[key][sl] = pack["embedding"]
                if "sed" in pack:
                    if "sed" not in data:
                        data["sed"] = np.zeros_like(z)
                    data["sed"][sl] = pack["sed"][:, cols]
    from avescopio.v12_model import competitive_margins
    margins[..., 2] = competitive_margins(z, data["coverage"])[..., 2]
    z = np.where(data["coverage"], z, 0.)
    acoustic = np.stack([data["snr"], data["db"]/100, ~data["silent"],
                         (z > 0).any(-1).sum(-1)], -1).astype(np.float32)
    data.update(logits=z, view_std=std, margins=margins, acoustics=acoustic)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "catalog", "cache"):
        parser.add_argument(name, type=Path)
    for name in ("perch", "bn3", "geo3", "birdcode"):
        parser.add_argument("--"+name, type=Path, required=name != "birdcode")
    for name in ("lat", "lon"):
        parser.add_argument("--"+name, type=float, required=True)
    parser.add_argument("--with-birdcode", action="store_true")
    parser.add_argument("--frame-rate", type=float)
    parser.add_argument("--sed-seconds", type=float, default=10.)
    parser.add_argument("--birdcode-logits", action="store_true")
    parser.add_argument("--bn3-window-sec", choices=(3., 5.), type=float, default=3.)
    parser.add_argument("--hop", choices=(.5, 1.5), type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block", type=int, default=128)
    args = parser.parse_args()
    import onnxruntime as ort
    import soundfile as sf

    wav, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        d = gcd(sr, SR)
        wav = resample_poly(wav, SR//d, sr//d)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    factories, ids = {}, {}
    for m in ("perch", "bn3", "geo3"):
        path = getattr(args, m)
        ids[m] = file_digest(path)
        factories[m] = lambda path=path: ort.InferenceSession(str(path), providers=providers)
    if args.with_birdcode:
        path = args.birdcode
        if not path:
            parser.error("--with-birdcode requires a local --birdcode export or checkpoint directory")
        backend = "onnx" if path.suffix == ".onnx" else "avex"
        if backend == "onnx" and not args.frame_rate:
            parser.error("Provide --frame-rate from the BirdCODE export")
        files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        ids["birdcode"] = [backend, args.frame_rate, args.birdcode_logits, *map(file_digest, files)]
        factories["birdcode"] = lambda: BirdCodeAdapter(
            backend, path, frame_rate=args.frame_rate, logits=args.birdcode_logits,
            providers=providers, device="cuda" if "CUDAExecutionProvider" in providers else "cpu")
    print(extract_recording(wav, catalog, args.cache, factories, ids, args.lat, args.lon,
                            hop=args.hop, bn3_window_sec=args.bn3_window_sec,
                            batch_size=args.batch_size, block=args.block, sed_seconds=args.sed_seconds))


if __name__ == "__main__":
    main()

