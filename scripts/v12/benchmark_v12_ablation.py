"""Mori v12 paired ablations on frozen out-of-sample predictions (Apache-2.0).

python scripts/v12/benchmark_v12_ablation.py runs.json output_dir --bootstrap 2000
runs.json: {"config": {...model/config hashes...}, "records": [{"site":"A",
"file":"rec.npz"}, ...]}. NPZ keys: y, starts, ends (seconds), E00 through E13
(probabilities [T,C] in identical taxon order). Optionally silent [T] and
boxes [event,3] = species column, start, end. Use zero for uncovered predictions.
No threshold tuning, simulated baselines or missing-row substitution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avescopio.p0_core import (
    calibration_metrics, experimental_config_hash, match_events_bipartite,
    operational_metrics_at_threshold, recall_at_precision_tiesafe,
)

MATRIX = {
    "E00": "BirdNET+ V3.0.1 native",
    "E01": "Perch 2.0 native",
    "E02": "BirdCODE native",
    "E03": "AudioProtoPNet native",
    "E04": "BirdNET+ matched 3-view TTA",
    "E05": "Perch matched 3-view TTA",
    "E06": "v9 dual matched TTA",
    "E07": "v10-SUPER corrected",
    "E08": "v11 corrected",
    "E09": "E08 + OOF calibration",
    "E10": "E09 + OOF presence",
    "E11": "E10 + contextual gate and temporal BiGRU",
    "E12": "E11 + BirdCODE",
    "E13": "E12 + unsupervised site adaptation",
}


def holm_correction(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-values")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return adjusted


def _ap_draws(y, scores, rec_ids, weights):
    """Exact macro AP with multiplicity weights, recomputed for every draw.
    Sort once per species. All scores tied at a threshold enter as one group.
    Omit taxa with zero sampled positives, including in the point estimate.
    """
    acc = np.zeros(len(weights))
    count = np.zeros(len(weights), int)
    for c in np.flatnonzero(y.any(0)):
        order = np.argsort(-scores[:, c], kind="stable")
        rec, truth = rec_ids[order], y[order, c]
        ends = np.r_[np.flatnonzero(np.diff(scores[order, c])), len(order)-1]
        step = max(1, 500_000//len(order))
        for start in range(0, len(weights), step):
            sl = slice(start, start+step)
            w = weights[sl][:, rec]
            n = np.cumsum(w, axis=1)[:, ends]
            tp = np.cumsum(w*truth, axis=1)[:, ends]
            positive = tp[:, -1]
            precision = tp/np.maximum(n, 1)
            acc[sl] += (precision*np.diff(tp, axis=1, prepend=0)).sum(1)/np.maximum(positive, 1)
            count[sl] += positive > 0
    return np.divide(acc, count, out=np.full_like(acc, np.nan), where=count > 0)


def _weights(groups, n_boot, seed):
    keys, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=n_boot)
    return np.vstack([np.ones(len(groups), int), draws[:, idx]])


def _paired_delta(a, b):
    delta = a-b
    samples = delta[1:][np.isfinite(delta[1:])]
    if not len(samples):
        raise ValueError("No bootstrap draws with positive labels")
    tail = min(np.sum(samples <= 0), np.sum(samples >= 0))
    return dict(delta=float(delta[0]), ci95=np.quantile(samples, [.025, .975]).tolist(),
                p=min(1., float(2*(tail+1)/(len(samples)+1))), draws=len(samples))


def paired_bootstrap(y_files, a_files, b_files, groups, n_boot=1000, seed=2026):
    if not len(y_files) == len(a_files) == len(b_files) == len(groups):
        raise ValueError("Unpaired inputs")
    ids = np.repeat(np.arange(len(groups)), list(map(len, y_files)))
    weights = _weights(groups, n_boot, seed)
    y = np.concatenate(y_files)
    return _paired_delta(*[_ap_draws(y, np.concatenate(files), ids, weights)
                           for files in (a_files, b_files)])


def _event_f1(records, key, threshold):
    if not all("boxes" in r for r in records):
        return None
    totals = np.zeros(3, int)
    for r in records:
        boxes = np.asarray(r["boxes"]).reshape(-1, 3)
        hit = np.asarray(r[key]) >= threshold
        hit[r["silent"]] = False
        for c in range(hit.shape[1]):
            pred = []
            for i in np.flatnonzero(hit[:, c]):
                a, b = r["starts"][i], r["ends"][i]
                if pred and a <= pred[-1][1]:
                    pred[-1] = (pred[-1][0], max(pred[-1][1], b), 1.)
                else:
                    pred.append((a, b, 1.))
            totals += match_events_bipartite(pred, boxes[boxes[:, 0] == c, 1:])
    tp, fp, fn = totals
    return float(2*tp/max(1, 2*tp+fp+fn))


def benchmark(records, *, n_boot=1000, seed=2026, reference="E08", threshold=.5, config=None):
    if not records or reference not in MATRIX or n_boot < 1 or not 0 < threshold < 1:
        raise ValueError("Invalid evaluation settings")
    records = [dict(r) for r in records]
    digest = hashlib.sha256()
    for r in records:
        y = np.asarray(r["y"])
        r["silent"] = np.asarray(r.get("silent", np.zeros(len(y))), bool)
        if (y.ndim != 2 or not np.isin(y, [0, 1]).all() or r["silent"].shape != (len(y),)
                or np.shape(r["starts"]) != (len(y),) or np.shape(r["ends"]) != (len(y),)):
            raise ValueError("Expected aligned binary labels and timestamps")
        for key in MATRIX:
            p = np.asarray(r[key])
            if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError(f"Invalid aligned probabilities for {key}")
        for key in ("site", "y", "silent", "starts", "ends", "boxes", *MATRIX):
            if key in r:
                x = np.asarray(r[key])
                digest.update(str((key, x.shape, x.dtype)).encode())
                digest.update(x.tobytes())
    cfg = dict(experiments=MATRIX, seed=seed, n_boot=n_boot, threshold=threshold, reference=reference,
               inputs=digest.hexdigest(), config=config or {})
    y = np.concatenate([np.asarray(r["y"])[~r["silent"]] for r in records])
    if not y.any():
        raise ValueError("Expected at least one non-silent positive")
    ids = np.repeat(np.arange(len(records)), [(~r["silent"]).sum() for r in records])
    weights = {"recording": _weights(np.arange(len(records)), n_boot, seed),
               "site": _weights([r["site"] for r in records], n_boot, seed)}
    draws = {}
    rows = {}
    for key, label in MATRIX.items():
        p = np.concatenate([np.asarray(r[key])[~r["silent"]] for r in records])
        draws[key] = {unit: _ap_draws(y, p, ids, w) for unit, w in weights.items()}
        rows[key] = dict(name=label, macro_ap=float(draws[key]["site"][0]),
                         recall75=recall_at_precision_tiesafe(y, p, .75)[0],
                         recall80=recall_at_precision_tiesafe(y, p, .80)[0],
                         event_f1=_event_f1(records, key, threshold),
                         **operational_metrics_at_threshold(y, p, threshold), **calibration_metrics(y, p))
    comparisons = []
    for key in MATRIX:
        if key == reference:
            continue
        for unit in weights:
            detail = _paired_delta(draws[key][unit], draws[reference][unit])
            rows[key][unit] = detail
            comparisons.append(detail)
    # One family for all 13 comparisons at both clustering levels.
    for item, adj in zip(comparisons, holm_correction([v["p"] for v in comparisons])):
        item["p_holm"] = float(adj)
    return dict(config_hash=experimental_config_hash(cfg), config=cfg, rows=rows)


def write_summary(result, output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    (path/"ablation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Mori v12 P1", "", f"Config `{result['config_hash']}` · Δ macro AP vs {result['config']['reference']}",
             "", "| ID | System | AP | R@P75 | R@P80 | F1 | Event F1 | Brier | Recording Δ [95% CI], Holm p | Site Δ [95% CI], Holm p |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in result["rows"].items():
        cells = [key, row["name"]]
        for name in ("macro_ap", "recall75", "recall80", "f1", "event_f1", "brier"):
            cells.append("—" if row[name] is None else f"{row[name]:.4f}")
        for unit in ("recording", "site"):
            if unit in row:
                d = row[unit]
                lo, hi = d["ci95"]
                cells.append(f"{d['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], {d['p_holm']:.4f}")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    (path/"ablation.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reference", choices=list(MATRIX), default="E08")
    args = parser.parse_args()
    run = json.loads(args.runs.read_text(encoding="utf-8"))
    records = []
    for entry in run["records"]:
        with np.load(args.runs.parent/entry["file"], allow_pickle=False) as data:
            records.append(dict(site=entry["site"], **data))
    write_summary(benchmark(records, n_boot=args.bootstrap, seed=args.seed,
                            reference=args.reference, config=run.get("config")), args.output)

