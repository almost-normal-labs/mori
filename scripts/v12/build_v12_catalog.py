"""Apache-2.0. Build a deterministic union from local labels and curated mappings.

Supply a JSON object with perch_labels, bn3_rows, birdcode_labels, geo3_map
and synonyms. A synonym value is a canonical name, a list of split targets,
or {relation, targets, mapping_confidence}. Prefix a key with 'geo3:' etc.
to scope it to one source. Native indices are zero based.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avescopio.v12_model import EXPERTS, RELATIONS, TAXONOMY, taxon_key


def _resolve(name, source, rules):
    key = taxon_key(name)
    rule = rules.get(f"{source}:{key}", rules.get(key, name))
    if isinstance(rule, str):
        rule = {"relation": "exact" if taxon_key(rule) == key else "synonym", "targets": [rule]}
    elif isinstance(rule, list):
        rule = {"relation": "split", "targets": rule}
    rel = rule["relation"]
    targets = rule.get("targets", rule.get("target", name))
    if isinstance(targets, str):
        targets = [targets]
    if rel not in RELATIONS or not targets or (len(targets) > 1 and rel not in ("split", "ambiguous")):
        raise ValueError(f"Invalid mapping for {name}")
    default = dict(exact=1., synonym=.95, split=1/len(targets), lump=.8, ambiguous=0., missing=0.)
    confidence = float(rule.get("mapping_confidence", default[rel]))
    if not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    # Preserve unresolved source concepts without assigning their score to any
    # of the competing species. An explicit missing mapping has no usable score.
    if rel in ("ambiguous", "missing"):
        targets = [name]
    return targets, rel, confidence


def reconcile_v12_catalog(perch_labels, bn3_rows, birdcode_labels, geo3_map, synonyms):
    rules = {taxon_key(k): v for k, v in synonyms.items()}
    sources = (*EXPERTS, "geo3")
    rows = {}
    for source, labels in zip(sources, (perch_labels, bn3_rows, birdcode_labels, geo3_map)):
        for i, label in enumerate(labels):
            name = label["scientific_name"] if isinstance(label, dict) else label
            idx = int(geo3_map[name]) if source == "geo3" else i
            if idx < 0:
                continue
            targets, rel, conf = _resolve(name, source, rules)
            for target in targets:
                key = taxon_key(target)
                if source == "geo3" and key not in rows:
                    continue
                if key not in rows:
                    rows[key] = dict(scientific=target.strip(), canonical_taxon_id="mori:"+key,
                                     taxonomic_version=TAXONOMY, mappings={m: [] for m in sources})
                rows[key]["mappings"][source].append(
                    dict(label=name, index=idx, relation=rel, mapping_confidence=conf))
    catalog = []
    for key in sorted(rows):
        row = rows[key]
        row.update(id=len(catalog), indices={}, relation={}, mapping_confidence={})
        for m, links in row["mappings"].items():
            links.sort(key=lambda v: -v["mapping_confidence"])
            best = links[0] if links else {"relation": "missing", "mapping_confidence": 0.}
            usable = [v for v in links if v["relation"] not in ("ambiguous", "missing")]
            # Prefer precise labels over a broader split when both exist.
            precise = [v for v in usable if v["relation"] != "split"]
            ids = [v["index"] for v in precise or usable]
            row["indices"][m] = ids
            row[m+"_idx"] = ids[0] if ids else -1
            row["has_"+m] = bool(ids)
            row["relation"][m] = best["relation"]
            row["mapping_confidence"][m] = best["mapping_confidence"]
        catalog.append(row)
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.inputs.read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(reconcile_v12_catalog(**data), ensure_ascii=False, indent=2),
                           encoding="utf-8")

