"""Paso 1 Mundial — Constructor del Catálogo Global Unificado de Avescopio (100% Apache 2.0):
  - Combina TODAS las especies en Perch 2.0 (14,795) ∩ BirdNET+ V3.0 (11,725) -> 11,063 taxones duales,
    MÁS las 314 aves exclusivas de BirdNET+ V3.0 (con máscara explícita `has_perch=False` para que el
    motor Noisy-OR/MoE nunca penalice especies no cubiertas por Perch!).
  - Aplica reconciliación taxonómica versionada (sinónimos WABAD/eBird/Clements, p. ej.
    Psilorhinus morio -> Cyanocorax morio, Habia fuscicauda -> Driophlox fuscicauda,
    corrección Tyto furcata vs Tyto alba en Geomodel V3.0.5).
  - Guarda:
      * avescopio/models/sota-v11/avescopio_global_catalog.json
      * avescopio/models/sota-v11/taxonomic_reconciliation.json
"""
from pathlib import Path
import csv, json, hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'models/sota-v11'

# Versioned taxonomic synonym table (WABAD / Clements / IOC -> BirdNET+ V3.0 / Perch 2.0 canonical names)
TAXON_SYNONYMS = {
    'psilorhinus morio': 'cyanocorax morio',
    'habia fuscicauda': 'driophlox fuscicauda',
    'habia rubica': 'driophlox rubica',
    'empidonax occidentalis': 'empidonax difficilis',  # lumped into Western Flycatcher (Clements 2023+)
    'tyto furcata': 'tyto alba',  # GeoV3 fallback only when exact species missing in GeoV3
    'troglodytes hiemalis': 'troglodytes hiemalis',
    'atlapetes blancae': 'atlapetes blancae',
    'setophaga coronata auduboni': 'setophaga coronata',
    'cardellina pusilla': 'cardellina pusilla',
}

# Explicit Geo-only fallback for recent splits missing in Geomodel V3.0.5
GEO_FALLBACKS = {
    'tyto furcata': 'tyto alba',
    'empidonax occidentalis': 'empidonax difficilis',
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Perch 2.0 labels (14,795)
    p_lines = (ROOT / 'models/perch-v2/labels.txt').read_text(encoding='utf-8').splitlines()[1:]
    p_map = {l.strip().lower(): i for i, l in enumerate(p_lines)}

    # 2. Load BirdNET+ V3.0 Global 12K labels (11,725)
    bn3_rows = list(csv.DictReader((ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_Labels.csv').open(encoding='utf-8')))
    bn3_map = {r['scientific_name'].strip().lower(): (i, r) for i, r in enumerate(bn3_rows)}

    # 3. Load Geomodel V3.0.5 Global 14K labels (14,057)
    geo3_csv = list((ROOT / 'models/birdnet-v3/geomodel').rglob('*Labels*.csv'))[0]
    geo3_rows = list(csv.DictReader(geo3_csv.open(encoding='utf-8')))
    geo3_col = 'scientific_name' if 'scientific_name' in geo3_rows[0] else list(geo3_rows[0].keys())[1]
    geo3_map = {r[geo3_col].strip().lower(): i for i, r in enumerate(geo3_rows)}

    # 4. Load Mexico 799 flag for regional tagging
    mx799 = json.loads((ROOT / 'models/sota-v9/mexico_799_v9_catalog.json').read_text(encoding='utf-8'))
    mx_set = {x['scientific'].strip().lower() for x in mx799}

    # Build unified global catalog:
    #   - Priority 1: All dual-covered taxa (Perch 2.0 ∩ BirdNET+ V3.0) = 11,063 taxa
    #   - Priority 2: All BirdNET+ V3.0 Aves not in Perch 2.0 = 314 birds (explicit has_perch=False!)
    catalog = []
    seen = set()
    n_dual = n_bn3_only = n_geo_exact = n_geo_fallback = n_birds = 0

    for i, r in enumerate(bn3_rows):
        sci_orig = r['scientific_name'].strip()
        sci_low = sci_orig.lower()
        tgroup = (r.get('taxon_group') or '').strip()
        p_idx = p_map.get(sci_low, -1)
        if p_idx < 0 and sci_low in TAXON_SYNONYMS:
            p_idx = p_map.get(TAXON_SYNONYMS[sci_low], -1)

        # Keep ALL dual taxa (birds + non-birds) AND ALL BirdNET+ V3.0 Aves
        if p_idx < 0 and tgroup != 'Aves':
            continue
        if sci_low in seen:
            continue
        seen.add(sci_low)

        g_idx = geo3_map.get(sci_low, -1)
        g_fb = False
        if g_idx < 0 and sci_low in GEO_FALLBACKS:
            g_idx = geo3_map.get(GEO_FALLBACKS[sci_low], -1)
            g_fb = g_idx >= 0

        has_p = p_idx >= 0
        if has_p:
            n_dual += 1
        else:
            n_bn3_only += 1
        if g_idx >= 0:
            if g_fb: n_geo_fallback += 1
            else: n_geo_exact += 1
        if tgroup == 'Aves':
            n_birds += 1

        com_en = (r.get('common_name_en') or r.get('common_name') or sci_orig).strip()
        com_es = (r.get('common_name_es_MX') or r.get('common_name_es') or com_en).strip()

        catalog.append({
            'id': len(catalog),
            'scientific': sci_orig,
            'common_en': com_en,
            'common_es': com_es,
            'taxon_group': tgroup,
            'ebird_code': (r.get('ebird_code') or r.get('species_code') or '').strip(),
            'bn3_idx': int(i),
            'perch_idx': int(p_idx),
            'geo3_idx': int(g_idx),
            'has_bn3': True,
            'has_perch': has_p,
            'has_geo3': g_idx >= 0,
            'geo3_is_fallback': g_fb,
            'in_mexico_799': sci_low in mx_set,
        })

    # Audit reconciliation on WABAD Pooled annotations.csv
    wabad_csv = ROOT / 'data/campo-externo/wabad/Pooled annotations.csv'
    wabad_spp = set()
    if wabad_csv.exists():
        with open(wabad_csv, encoding='latin-1') as f:
            for r in csv.DictReader(f):
                wabad_spp.add(r['Species'].strip().lower())

    cat_map = {x['scientific'].lower(): x['id'] for x in catalog}
    reconciled = {}
    unmapped = []
    for sp in sorted(wabad_spp):
        if sp in cat_map:
            continue
        syn = TAXON_SYNONYMS.get(sp)
        if syn and syn in cat_map:
            reconciled[sp] = {'mapped_to': syn, 'catalog_id': cat_map[syn]}
        else:
            unmapped.append(sp)

    out_cat = OUT_DIR / 'avescopio_global_catalog.json'
    out_cat.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf-8')
    cat_sha = hashlib.sha256(out_cat.read_bytes()).hexdigest()

    reconc_doc = {
        'version': 'avescopio-global-v11-taxon-reconc-1.0',
        'catalog_sha256': cat_sha,
        'total_taxa': len(catalog),
        'total_birds': n_birds,
        'dual_perch_and_bn3': n_dual,
        'bn3_only_birds': n_bn3_only,
        'geo3_exact': n_geo_exact,
        'geo3_fallback': n_geo_fallback,
        'geo3_missing': len(catalog) - n_geo_exact - n_geo_fallback,
        'synonyms_table': TAXON_SYNONYMS,
        'geo_fallbacks': GEO_FALLBACKS,
        'wabad_unique_species': len(wabad_spp),
        'wabad_direct_mapped': len(wabad_spp) - len(reconciled) - len(unmapped),
        'wabad_reconciled_via_synonyms': reconciled,
        'wabad_unmapped_count': len(unmapped),
        'wabad_unmapped_sample': unmapped[:25],
    }
    out_rec = OUT_DIR / 'taxonomic_reconciliation.json'
    out_rec.write_text(json.dumps(reconc_doc, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'=== CATÁLOGO GLOBAL AVESCOPIO LISTO ===')
    print(f'  Total taxones globales : {len(catalog):,} (Aves: {n_birds:,})')
    print(f'  Cobertura Dual (P+BN3) : {n_dual:,}')
    print(f'  Solo BN3 (máscara P=0) : {n_bn3_only:,}')
    print(f'  Geomodel V3.0.5 exacto : {n_geo_exact:,} (+{n_geo_fallback} fallback)')
    print(f'  WABAD 1,192 spp. map.  : {reconc_doc["wabad_direct_mapped"]} directas + {len(reconciled)} reconciliadas ({len(unmapped)} sin cubrir)')
    print(f'  Guardado: {out_cat} ({out_cat.stat().st_size/1e6:.2f} MB, sha256={cat_sha[:12]}...)')


if __name__ == '__main__':
    main()
