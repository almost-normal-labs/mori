"""Mori P1 nested cross-fitting and deployment refit (Apache-2.0).

python scripts/v12/train_v12_oof.py dataset.json out_dir --device cuda
Dataset JSON: {"columns":[0,1,...], "records":[{"site":"A","continent":"SA",
"cache":"path/to/sha256", "labels":"labels.npy"}, ...]}. Paths relative to JSON.
Labels are binary [T,C] in frozen column order, NaN for unknown. Omit columns
to use the entire catalog. Select regional columns independently of test labels.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avescopio.p0_core import (
    calibration_metrics, experimental_config_hash, recall_at_precision_tiesafe,
    sigmoid_np, top_k_independent_peaks_masked, top_k_mean_masked,
)
from avescopio.v12_model import (
    FEATURES, UnsupervisedSiteAdapter, apply_expert_calibration_np, apply_hierarchical_v12_np,
    build_torch_v12_modules, build_v12_features_np, fit_expert_calibration_oof,
    independent_indices, temporal_blocks,
)
from scripts.v12.extract_v12_features import file_digest, load_cache


def grouped_folds(records, k=5, protocol="site", seed=7):
    """Yield integer recording indices. A site may belong to one continent only."""
    sites = {}
    for r in records:
        if sites.setdefault(r["site"], r["continent"]) != r["continent"]:
            raise ValueError("Site assigned to multiple continents")
    if protocol not in ("site", "continent"):
        raise ValueError("Unknown split protocol")
    keys = np.asarray([r[protocol] for r in records])
    unique = np.unique(keys)
    if len(unique) < 2 or k < 2:
        raise ValueError("At least two groups required")
    if protocol == "site":
        unique = np.random.default_rng(seed).permutation(unique)
    for held in np.array_split(unique, len(unique) if protocol == "continent" else min(k, len(unique))):
        val = np.isin(keys, held)
        yield np.flatnonzero(~val), np.flatnonzero(val)


def _take(rows, idx):
    return [rows[i] for i in idx]


def _read(r, labeled=True):
    if "_data" in r:
        data = r["_data"]
    elif "cache" in r:
        data = load_cache(r["cache"], r.get("columns"))
        if labeled:
            data["y"] = np.load(r["labels"], allow_pickle=False)
    else:
        data = r
    if labeled:
        if data["y"].shape != data["logits"].shape[:2]:
            raise ValueError("Labels must be aligned to the recording grid and catalog")
        if not np.isin(data["y"][~np.isnan(data["y"])], [0, 1]).all():
            raise ValueError("Expected binary labels or NaN")
    return data


def _preload_rows(rows, max_ram_mb=3072, verbose=False):
    """Load file-backed caches once into RAM to avoid repeated Drive/disk I/O."""
    if not rows or "cache" not in rows[0] or "_data" in rows[0]:
        return rows
    t0 = time.perf_counter()
    loaded, total_bytes = [], 0
    for idx, row in enumerate(rows):
        data = _read(row, labeled=True)
        total_bytes += sum(v.nbytes for v in data.values() if isinstance(v, np.ndarray))
        if total_bytes > max_ram_mb * 1024 * 1024:
            if verbose:
                print(f"[Mori v12] Dataset > {max_ram_mb} MB en RAM; usando lectura bajo demanda.", flush=True)
            return rows
        loaded.append(dict(row, _data=data, _row_id=idx))
    if verbose:
        print(f"[Mori v12] {len(loaded)} grabaciones precargadas en RAM ({total_bytes/1e6:.1f} MB en {time.perf_counter()-t0:.1f}s).", flush=True)
    return loaded


def _calibrate(rows, max_cells=500_000, cal_cache=None):
    # Bound CPU work per fit. Sample uniformly in time, independently of labels.
    key = None
    if cal_cache is not None and all("_row_id" in r for r in rows):
        key = tuple(sorted(r["_row_id"] for r in rows))
        if key in cal_cache:
            return cal_cache[key]
    xx, yy, mm = [], [], []
    for row in rows:
        r = _read(row)
        ids = np.flatnonzero(~r["silent"])
        size = max(1, max_cells//(len(rows)*r["y"].shape[1]))
        if len(ids) > size:
            ids = ids[np.linspace(0, len(ids)-1, size, dtype=int)]
        xx.append(r["logits"][ids])
        yy.append(r["y"][ids])
        mm.append(np.broadcast_to(r["coverage"], xx[-1].shape))
    y = np.concatenate(yy)
    # Species-agnostic calibration: one shared (temperature, bias) per expert.
    # Avoids boosting training-site species or penalizing unseen-continent endemics.
    groups = np.zeros(y.shape[1], dtype=int)
    fit = fit_expert_calibration_oof(np.concatenate(xx), y, groups, np.concatenate(mm))
    if key is not None:
        cal_cache[key] = fit
    return fit


def oof_calibrators(rows, k, cal_cache=None):
    params = [None]*len(rows)
    if len({r["site"] for r in rows}) == 1:
        # Deepest inner fold may contain one site. Use fixed identity calibration.
        c = _read(rows[0])["y"].shape[1]
        identity = fit_expert_calibration_oof(np.empty((0, c, 3)), np.empty((0, c)), np.zeros(c, int))
        return [identity]*len(rows)
    for train, val in grouped_folds(rows, k):
        fit = _calibrate(_take(rows, train), cal_cache=cal_cache)
        for i in val:
            params[i] = fit
    return params


def _features(r, params):
    u = apply_expert_calibration_np(r["logits"], params, r["coverage"])
    kwargs = {key: r[key] for key in ("sed", "p_emb", "b_emb", "occurrence", "has_geo3",
                                       "acoustics") if key in r}
    for key in ("view_std", "margins"):
        if key in r:
            kwargs[key] = r[key]/np.asarray(params["temperature"])
    return build_v12_features_np(u, r["coverage"], r["a"], r["b"], r["silent"], **kwargs)


def masked_loss(z, y, valid, kind="bce"):
    import torch
    from torch.nn import functional as F
    z, y = z[valid], y[valid]
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(z, y, reduction="sum")/max(1, len(z))
    if kind != "asl":
        raise ValueError("Expected bce or asl")
    neg = (z.sigmoid()-.02).clamp(0, 1-1e-6)
    loss = y*F.softplus(-z) - (1-y)*neg.square()*torch.log1p(-neg)
    return loss.sum()/max(1, len(z))


def _tensor(x, device):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)


def _new_network(device):
    import torch
    m = build_torch_v12_modules()
    return torch.nn.ModuleDict({"gate": m.ContextualGateFusion(.15),
                                "temporal": m.MoriV12TemporalNet()}).to(device)


def _train_temporal(rows, cfg, cal_cache=None, label=None):
    """Keep feature tensors in RAM when <2 GB (else disk mmap) and batch efficiently on GPU."""
    import torch
    t0 = time.perf_counter()
    device = cfg["device"]
    cal_folds = cfg.get("inner_folds", cfg["folds"])
    params = oof_calibrators(rows, cal_folds, cal_cache=cal_cache)
    states = []
    max_feat_bytes = 2 * 1024 * 1024 * 1024
    with TemporaryDirectory(prefix="mori-p1-") as temp:
        items, feat_bytes = [], 0
        for i, (row, cal) in enumerate(zip(rows, params)):
            r = _read(row)
            feat = np.ascontiguousarray(_features(r, cal).transpose(1, 0, 2), dtype=np.float32)
            y_mat = np.ascontiguousarray(r["y"].T, dtype=np.float32)
            if feat_bytes + feat.nbytes <= max_feat_bytes:
                items.append((feat, y_mat, False))
                feat_bytes += feat.nbytes
            else:
                path = Path(temp)/f"{i}.npy"
                np.save(path, feat)
                items.append((path, y_mat, True))
                del feat
            if "_data" not in row:
                del r
        t_feat = time.perf_counter() - t0
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = _new_network(device)
            lr = .002 if cfg["batch"] >= 256 else .001
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["epochs"]), eta_min=1e-4)
            steps = 0
            for _ in range(cfg["epochs"]):
                for i in rng.permutation(len(items)):
                    src_x, y, on_disk = items[i]
                    x = np.load(src_x, mmap_mode="r") if on_disk else src_x
                    for src, core, dst in temporal_blocks(x.shape[1]):
                        x_blk = _tensor(x[:, src], device)
                        y_blk = _tensor(y[:, dst], device)
                        order = torch.randperm(x_blk.shape[0], device=device)
                        for j in range(0, x_blk.shape[0], cfg["batch"]):
                            ids = order[j:j+cfg["batch"]]
                            features = x_blk[ids]
                            target = y_blk[ids]
                            valid = features[:, core, 12:15].bool().any(-1) & target.isfinite()
                            if not valid.any():
                                continue
                            base, masked = net["gate"](features, return_features=True)
                            pred = net["temporal"](masked, base)[:, core]
                            loss = masked_loss(pred, target, valid, cfg["loss"])
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                            opt.step()
                            steps += 1
                        del x_blk, y_blk
                    if on_disk:
                        del x
                sched.step()
            if not steps:
                raise ValueError("No labeled non-silent training examples")
            states.append(net.cpu().state_dict())
            del opt, net
        del items
    cal = _calibrate(rows, cal_cache=cal_cache)
    if label and cfg.get("verbose", False):
        print(f"    {label}: {len(rows)} recs, feat={t_feat:.1f}s, total={time.perf_counter()-t0:.1f}s", flush=True)
    return cal, states


def presence_inputs(z, f, r):
    """Aggregate only non-silent evidence. No labels enter these descriptors."""
    sil = np.asarray(r["silent"], bool)
    emb = np.array([r.get(key) is not None for key in ("p_emb", "b_emb")])
    weights = emb*np.array([.45, .55])
    sim = f[..., 19:21] @ (weights/max(1e-8, weights.sum()))
    diff = f[..., 9:12].max(-1)
    features = np.zeros((z.shape[1], 11), np.float32)
    a, b = np.asarray(r["a"]), np.asarray(r["b"])
    # P0 index suppression is exact only on a uniform grid of equal supports.
    uniform = (len(a) > 1 and a[1] > a[0] and np.all(np.diff(a) == a[1]-a[0])
               and np.all(b-a == b[0]-a[0]))
    for c, col in enumerate(z.T):
        if uniform:
            radius = int(np.ceil((b[0]-a[0])/(a[1]-a[0])))-1
            peaks = np.array(top_k_independent_peaks_masked(col, sil, min_sep=radius))
        else:
            peaks = col[independent_indices(col, a, b, ~sil)]
        mean, ids = top_k_mean_masked(col, sil)
        if not len(ids):
            continue
        features[c, :3] = -2.5
        features[c, :len(peaks)] = peaks/4
        features[c, 3:] = [mean/4, np.log1p((~sil).sum())/6, f[ids[0], c, 30]/3,
                           sim[ids, c].mean(), diff[ids, c].mean(), f[ids, c, 27].max(),
                           f[ids, c, 24].mean(), emb.any()]
    return features


def _predict(rows, cal, states, cfg, labeled=True):
    import torch
    net = _new_network(cfg["device"]).eval()
    outputs = []
    with torch.inference_mode():
        for row in rows:
            r = _read(row, labeled)
            f = _features(r, cal)
            z = np.zeros(f.shape[:2], np.float32)
            for state in states:
                net.load_state_dict(state)
                for src, core, dst in temporal_blocks(len(f)):
                    for j in range(0, f.shape[1], cfg["batch"]):
                        cols = slice(j, j+cfg["batch"])
                        x = _tensor(f[src, cols].transpose(1, 0, 2), cfg["device"])
                        logits = net["temporal"](x, net["gate"](x))
                        z[dst, cols] += logits[:, core].cpu().numpy().T/len(states)
            mask = f[..., 12:15].any(-1)
            local = sigmoid_np(np.where(f[..., 12:15], f[..., :3], -80).max(-1))
            outputs.append(dict(site=row["site"], z=z, mask=mask, y=r["y"] if labeled else None,
                                presence=presence_inputs(z, f, r), local=local,
                                diff=f[..., 9:12].max(-1), snr=f[:, 0, 23].copy()))
    return outputs


def _head_forward(head, x):
    return head(x[:, :6], *x[:, 6:].unbind(1))


def _fit_head(oof, cfg):
    import torch
    torch.manual_seed(cfg["seeds"][0])
    head = build_torch_v12_modules().MoriV12PresenceHead().to(cfg["device"])
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["epochs"]), eta_min=3e-4)
    x, y = [], []
    for rec in oof:
        known = rec["mask"] & np.isfinite(rec["y"])
        valid = known.any(0)
        x.append(rec["presence"][valid])
        y.append(((rec["y"] == 1) & known).any(0)[valid])
    x, y = (_tensor(np.concatenate(arr), cfg["device"]) for arr in (x, y))
    if not len(y):
        raise ValueError("Empty OOF presence training set")
    for _ in range(cfg["epochs"]):
        for ids in torch.randperm(len(y), device=y.device).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(_head_forward(head, x[ids]), y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return head.eval()


def _reference(records):
    bg = [np.percentile(r["z"][r["mask"]], [10, 25]).mean()
          for r in records if r["mask"].any()]
    return float(np.median(bg))


def decode_site(records, head, reference, track, device, strength=1.):
    """Offline, unlabeled adaptation over exactly one complete held-out site."""
    import torch
    if len({r["site"] for r in records}) != 1:
        raise ValueError("Expected a single site")
    adapter = UnsupervisedSiteAdapter(track, reference, strength)
    for r in records:
        active = r["mask"].any(0)
        valid = r["mask"].any(1)
        if active.any():
            z = r["z"][valid][:, active]
            adapter.update(r["site"], z, r["diff"][r["mask"]], r["snr"][valid], (z > 0).mean(1))
    scores = []
    with torch.inference_mode():
        for r in records:
            q = _head_forward(head, _tensor(r["presence"], device)).sigmoid().cpu().numpy()
            base = r["z"] + adapter.delta
            gate = r["local"]*np.where(q > .5, adapter.rescue_scale, 1.)
            z = apply_hierarchical_v12_np(base, q, gate, strict_no_new_species=True,
                                          silent=~r["mask"].any(1))
            scores.append(np.where(r["mask"], sigmoid_np(z), 0))
    return scores


def predict_site(rows, checkpoint, device="cpu", preset=None):
    """Reload one validated ensemble and predict a single unlabeled site.
    Rows can be {site, cache} or in-memory recordings in training column order.
    """
    import torch
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = ckpt["manifest"]
    if meta["version"] != "mori-v12-p1.1" or meta["features"] != list(FEATURES):
        raise ValueError("Incompatible feature schema")
    if not rows or len({r["site"] for r in rows}) != 1:
        raise ValueError("Expected recordings from one site")
    if meta.get("catalog"):
        for row in rows:
            if "cache" in row:
                cache = json.loads((Path(row["cache"])/"manifest.json").read_text(encoding="utf-8"))
                if cache["catalog"] != meta["catalog"]:
                    raise ValueError("Checkpoint and cache taxonomies differ")
    cfg = dict(meta["config"], device=device)
    rows = [dict(r, columns=meta["columns"]) for r in rows]
    predictions = _predict(rows, meta["calibration"], ckpt["temporal"], cfg, labeled=False)
    head = build_torch_v12_modules().MoriV12PresenceHead()
    head.load_state_dict(ckpt["presence"])
    track, strength = meta["presets"][preset or meta["selected_preset"]]
    return decode_site(predictions, head.to(device).eval(), meta["adapter_reference"], track, device, strength)


def _metrics(records, scores):
    masks = [r["mask"] & np.isfinite(r["y"]) for r in records]
    y = np.concatenate([r["y"][m] for r, m in zip(records, masks)])
    p = np.concatenate([s[m] for s, m in zip(scores, masks)])
    if not len(y):
        raise ValueError("Empty validation site")
    return dict(n=len(y), **calibration_metrics(y, p), recall75=recall_at_precision_tiesafe(y, p)[0])


PRESETS = {"inductive": ("inductive", 0.), "adaptive_half": ("adaptive", .5),
           "adaptive": ("adaptive", 1.)}


def _cross_fit(rows, cfg, cal_cache=None, prefix="inner"):
    """All head training examples are temporal predictions on excluded sites."""
    outputs = [None]*len(rows)
    k = cfg.get("inner_folds", cfg["folds"])
    splits = list(grouped_folds(rows, k))
    for idx, (fit, held) in enumerate(splits, 1):
        cal, states = _train_temporal(_take(rows, fit), cfg, cal_cache=cal_cache,
                                      label=f"{prefix} {idx}/{len(splits)}")
        for i, out in zip(held, _predict(_take(rows, held), cal, states, cfg)):
            outputs[i] = out
    return outputs


def train_v12(rows, output, *, device="cpu", seeds=(7, 19, 42), folds=5, inner_folds=None, epochs=10,
              batch=16, loss="bce", protocols=("site", "continent"), dataset_id=None, catalog=None,
              verbose=True):
    """Outer folds score the entire stack. Refit on all development sites last.
    Preset selection is development-only. Do not include a sealed test site.
    """
    import torch
    if not seeds or min(batch, epochs) < 1 or not protocols:
        raise ValueError("Missing seeds, protocol, batch or epochs")
    t_start = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    eff_inner = folds if inner_folds is None else inner_folds
    cfg = dict(device=device, seeds=list(seeds), folds=folds, inner_folds=eff_inner,
               epochs=epochs, batch=batch, loss=loss, verbose=verbose)
    manifest_cfg = dict(device=device, seeds=list(seeds), folds=folds, inner_folds=eff_inner,
                        epochs=epochs, batch=batch, loss=loss)
    manifest = dict(version="mori-v12-p1.1", features=list(FEATURES), config=manifest_cfg, protocols=list(protocols),
                    dataset_id=dataset_id, catalog=catalog, columns=rows[0].get("columns"), metrics=[], block=128, halo=32,
                    sites=sorted({r["site"] for r in rows}), expert_dropout=.15)
    work_rows = _preload_rows(rows, verbose=verbose)
    cal_cache = {}
    if verbose:
        print(f"[Mori v12] Iniciando entrenamiento: {len(work_rows)} recs | sitios={len(manifest['sites'])} | "
              f"protocols={list(protocols)} | folds={folds} (inner={eff_inner}) | epochs={epochs} | "
              f"batch={batch} | seeds={list(seeds)} | device={device}", flush=True)
    site_oof = None
    for protocol in protocols:
        all_oof = [None]*len(work_rows)
        outer_splits = list(grouped_folds(work_rows, folds, protocol))
        for fold, (fit, held) in enumerate(outer_splits):
            t_fold = time.perf_counter()
            train, test = _take(work_rows, fit), _take(work_rows, held)
            if len({r["site"] for r in train}) < 2:
                raise ValueError("Nested presence OOF requires >=2 training sites per outer fold")
            if verbose:
                held_sites = sorted({r["site"] for r in test})
                print(f"[Mori v12] Protocolo={protocol} | Fold {fold+1}/{len(outer_splits)} | held={held_sites}", flush=True)
            inner = _cross_fit(train, cfg, cal_cache=cal_cache, prefix=f"{protocol}-f{fold+1} inner")
            head = _fit_head(inner, cfg)
            ref = _reference(inner)
            del inner
            cal, states = _train_temporal(train, cfg, cal_cache=cal_cache, label=f"{protocol}-f{fold+1} outer")
            predictions = _predict(test, cal, states, cfg)
            for i, pred in zip(held, predictions):
                all_oof[i] = pred
            for site in sorted({r["site"] for r in test}):
                site_rows = [r for r in predictions if r["site"] == site]
                metrics = {}
                for preset, (track, strength) in PRESETS.items():
                    scores = decode_site(site_rows, head, ref, track, device, strength)
                    metrics[preset] = _metrics(site_rows, scores)
                    for i, p in zip([i for i in held if work_rows[i]["site"] == site], scores):
                        np.save(output/f"{protocol}-{i}-{preset}.npy", p)
                manifest["metrics"].append(dict(protocol=protocol, fold=fold, site=site,
                                                training_sites=sorted({r["site"] for r in train}),
                                                scores=metrics))
                if verbose:
                    nll_i = metrics["inductive"]["nll"]
                    nll_a = metrics["adaptive"]["nll"]
                    r75_i = metrics["inductive"]["recall75"]
                    print(f"    -> {site}: NLL ind={nll_i:.4f} adap={nll_a:.4f} | R@P75 ind={r75_i:.4f} "
                          f"({time.perf_counter()-t_fold:.1f}s)", flush=True)
        if protocol == "site":
            site_oof = all_oof
    if site_oof is None:
        site_oof = _cross_fit(work_rows, cfg, cal_cache=cal_cache, prefix="site-oof")
    if verbose:
        print(f"[Mori v12] Refit final sobre {len(work_rows)} grabaciones...", flush=True)
    head = _fit_head(site_oof, cfg)
    ref = _reference(site_oof)
    cal, states = _train_temporal(work_rows, cfg, cal_cache=cal_cache, label="final-refit")
    nll = {k: float(np.mean([m["scores"][k]["nll"] for m in manifest["metrics"]])) for k in PRESETS}
    manifest.update(calibration=cal, adapter_reference=ref, presets=PRESETS, validation_nll=nll,
                    selected_preset=min(nll, key=nll.get))
    manifest["config_hash"] = experimental_config_hash({k: v for k, v in manifest.items()
                                                        if k not in ("metrics", "calibration", "adapter_reference", "validation_nll", "selected_preset")})
    torch.save(dict(manifest=manifest, temporal=states, presence=head.cpu().state_dict()),
               output/"mori-v12-p1.pt")
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    if verbose:
        elapsed = time.perf_counter() - t_start
        print(f"[Mori v12] LISTO en {elapsed/60:.1f} min ({elapsed:.1f}s) | preset={manifest['selected_preset']} | NLL={nll}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--loss", choices=["bce", "asl"], default="bce")
    parser.add_argument("--protocols", nargs="+", choices=["site", "continent"], default=["site", "continent"])
    parser.add_argument("--quiet", action="store_true")
    args = vars(parser.parse_args())
    args["verbose"] = not args.pop("quiet")
    path = args.pop("dataset")
    dataset = json.loads(path.read_text(encoding="utf-8"))
    rows = dataset["records"]
    catalogs, audio_ids, ids = set(), set(), []
    for r in rows:
        r.update(columns=dataset.get("columns"), cache=path.parent/r["cache"], labels=path.parent/r["labels"])
        meta = json.loads((r["cache"]/"manifest.json").read_text(encoding="utf-8"))
        catalogs.add(meta["catalog"])
        if meta["audio"] in audio_ids:
            raise ValueError("Duplicate audio in development set")
        audio_ids.add(meta["audio"])
        ids.append([r["cache"].name, file_digest(r["labels"]), r["site"], r["continent"]])
    if len(catalogs) != 1:
        raise ValueError("Expected one frozen catalog")
    train_v12(rows, dataset_id=experimental_config_hash({"records": ids}), catalog=catalogs.pop(), **args)


if __name__ == "__main__":
    main()

