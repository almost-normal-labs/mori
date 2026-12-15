"""Apache-2.0 adapter for https://huggingface.co/EarthSpeciesProject/sed-birdcode (MIT).

Input is RAW mono float PCM at 32000 Hz. Never pre-resample to 16 kHz.
For ONNX exports supply the exact frame_rate and whether the output is logits.
The official PyTorch FrameDetector reports its own rate. No downloads at import.
"""
from pathlib import Path

import numpy as np
from scipy.special import expit

SR = 32000
REPO_ID = "EarthSpeciesProject/sed-birdcode"


def align_frames_np(scores, frame_starts, frame_ends, starts, ends):
    """[windows, species, 3] = peak, overlap-weighted mean, peak minus mean.
    Intervals are half open. Times may be fractional seconds or sample offsets.
    """
    p = np.asarray(scores, np.float32)
    a, b, s, e = map(lambda x: np.asarray(x, float), (frame_starts, frame_ends, starts, ends))
    if (p.ndim != 2 or a.shape != (len(p),) or a.shape != b.shape or s.shape != e.shape
            or np.any(a >= b) or np.any(s >= e) or not np.isfinite(p).all()
            or not np.isfinite([s, e]).all() or not np.isfinite([a, b]).all()):
        raise ValueError("Invalid frame/window supports or predictions")
    out = np.zeros((len(s), p.shape[1], 3), np.float32)
    for t, (lo, hi) in enumerate(zip(s, e)):
        overlap = np.minimum(hi, b)-np.maximum(lo, a)
        hit = overlap > 0
        if hit.any():
            peak = p[hit].max(axis=0)
            mean = np.average(p[hit], axis=0, weights=overlap[hit]).astype(np.float32)
            out[t] = np.stack([peak, mean, peak-mean], axis=-1)
    return out


class BirdCodeAdapter:
    def __init__(self, backend, model=None, *, frame_rate=None, logits=False, device="cpu",
                 providers=None):
        self.backend, self.frame_rate, self.logits = backend, frame_rate, logits
        self.device = device
        if backend == "onnx":
            if not hasattr(model, "run"):
                import onnxruntime as ort
                model = ort.InferenceSession(str(model), providers=providers)
            audio = model.get_inputs()[0]
            self.input_name = audio.name
            self.input_samples = getattr(audio, "shape", [None])[-1]
        elif backend == "avex":
            # Official ESP PyTorch checkpoint, or a local AVEX model config
            # exporting dense [batch,time,taxa] predictions.
            if model is None or isinstance(model, (str, Path)):
                if model and Path(model).suffix in (".yaml", ".yml"):
                    from avex import load_model
                    model = load_model(str(model))
                else:
                    from sound_event_detection.models import FrameDetector
                    if model and Path(model).is_dir():
                        model = FrameDetector.from_checkpoint_dir(str(model), str(Path(model)/"config.yaml"))
                    else:
                        model = FrameDetector.from_hf_hub(model or REPO_ID)
            model = model.eval().to(device)
            self.frame_rate = getattr(model, "frame_rate", frame_rate)
            if getattr(model, "sample_rate", SR) != SR:
                raise ValueError("Expected 32 kHz detector")
        elif backend != "mock" or not callable(model):
            raise ValueError("Expected onnx, avex or a callable mock")
        self.model = model

    def frames(self, wav, sr):
        x = np.asarray(wav)
        if (sr != SR or x.ndim != 1 or not x.size or x.dtype.kind != "f"
                or not np.isfinite(x).all()):
            raise ValueError("BirdCODE requires raw 32000 Hz mono float PCM")
        x = np.ascontiguousarray(x, dtype=np.float32)
        rate = self.frame_rate
        if self.backend == "mock":
            out = self.model(x)
        elif self.backend == "onnx":
            batch = x
            if isinstance(self.input_samples, int):
                if len(x) > self.input_samples:
                    raise ValueError("Input exceeds ONNX window. Reduce --sed-seconds.")
                # Static exports need a full final chunk. Crop its frame
                # supports to the real recording below, excluding all padding.
                batch = np.pad(x, (0, self.input_samples-len(x)))
            out = self.model.run(None, {self.input_name: batch[None]})[0]
        else:
            import torch
            with torch.inference_mode():
                if hasattr(self.model, "run"):
                    result = self.model.run(x[None], overlap=.5)
                    out = result.predictions
                    rate = getattr(result, "frame_rate", rate)
                else:
                    out = self.model(torch.from_numpy(x[None]).to(self.device))
                if torch.is_tensor(out):
                    out = out.detach().float().cpu().numpy()
        if isinstance(out, tuple):
            out, a, b = out  # native timestamps in seconds supplied by backend
            a, b = np.asarray(a), np.asarray(b)
        else:
            a = b = None
        p = np.asarray(out, np.float32)
        if p.ndim == 3 and len(p) == 1:
            p = p[0]
        if self.logits:
            p = expit(p)
        if p.ndim != 2 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Expected [frames, classes] probabilities")
        if a is None:
            if rate is None or not np.isfinite(rate) or rate <= 0:
                raise ValueError("Provide the exact native frame rate")
            edges = np.arange(len(p)+1)/rate
            a, b = edges[:-1], edges[1:]
        if (a.shape != (len(p),) or b.shape != a.shape or not np.isfinite([a, b]).all()
                or (b <= a).any()):
            raise ValueError("Malformed native frame timestamps")
        a, b = np.maximum(a, 0.), np.minimum(b, len(x)/SR)
        valid = b > a
        return p[valid], a[valid], b[valid]

    def predict(self, wav, sr, starts, ends):
        return align_frames_np(*self.frames(wav, sr), starts, ends)

