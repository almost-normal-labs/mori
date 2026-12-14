from pathlib import Path
import pytest
from avescopio.sota_engine import (
    AvescopioSOTAEngine, PERCH_MODEL, CNX_MODEL, BN3_MODEL, GEO3_MODEL,
    SOTA_V6_DIR, SOTA_V7_DIR, SOTA_V9_DIR, SOTA_V11_DIR,
)

ROOT = Path(__file__).resolve().parents[1]
BIRD_WAV = ROOT / 'web/dist/example/bird.wav'


@pytest.mark.skipif(not PERCH_MODEL.exists() or not (SOTA_V6_DIR / 'sota_config.json').exists(), reason='Perch 2.0 SOTA artifacts not installed')
def test_sota_engine_fusion_and_global_and_geo():
    eng = AvescopioSOTAEngine(use_gpu=True)
    assert len(eng.perch_labels) == 14795

    # 1. Dual-Foundation Fusion v6 on real House Finch reference audio
    res_f = eng.analyze(BIRD_WAV, mode='sota_fusion_v6', threshold=0.5)
    assert res_f['model_version'] == 'avescopio-sota-fusion-v6'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_f['detections'])

    # 2. Full Perch 2.0 Global (14,795 species) on same audio
    res_g = eng.analyze(BIRD_WAV, mode='perch2_global', threshold=0.5)
    assert res_g['model_version'] == 'perch-2.0-global'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_g['detections'])

    # 3. Geo filter: in-range Mexico keeps House Finch; Antarctica suppresses it
    res_mx = eng.analyze(BIRD_WAV, mode='sota_fusion_v6', threshold=0.5, geo={'lat': 19.51, 'lon': -96.94, 'week': 18})
    assert any(d['scientific'] == 'Haemorhous mexicanus' for d in res_mx['detections'])
    res_ant = eng.analyze(BIRD_WAV, mode='sota_fusion_v6', threshold=0.5, geo={'lat': -75.0, 'lon': 0.0, 'week': 18})
    assert not any(d['scientific'] == 'Haemorhous mexicanus' for d in res_ant['detections'])


@pytest.mark.skipif(
    not PERCH_MODEL.exists() or not CNX_MODEL.exists() or not (SOTA_V7_DIR / 'triple_s1_ensemble.pt').exists(),
    reason='Avescopio v7 Triple-Foundation artifacts not installed',
)
def test_sota_v7_super_and_mexico_799():
    eng = AvescopioSOTAEngine(use_gpu=True)

    res_v7 = eng.analyze(BIRD_WAV, mode='sota_v7_super', threshold=0.5)
    assert res_v7['model_version'] == 'avescopio-sota-v7-super'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_v7['detections'])

    res_799 = eng.analyze(BIRD_WAV, mode='mexico_799_v7', threshold=0.5, geo={'lat': 19.51, 'lon': -96.94, 'week': 18})
    assert res_799['model_version'] == 'avescopio-mexico-799-v7'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_799['detections'])

    res_799_ant = eng.analyze(BIRD_WAV, mode='mexico_799_v7', threshold=0.5, geo={'lat': -75.0, 'lon': 0.0, 'week': 18})
    assert not any(d['scientific'] == 'Haemorhous mexicanus' for d in res_799_ant['detections'])


@pytest.mark.skipif(
    not PERCH_MODEL.exists() or not BN3_MODEL.exists() or not GEO3_MODEL.exists() or not (SOTA_V9_DIR / 'mexico_799_v9_catalog.json').exists(),
    reason='Avescopio v9.0 BirdNET+ V3.0 artifacts not installed',
)
def test_sota_v9_mexico_799_and_apache_and_super_and_geo3():
    eng = AvescopioSOTAEngine(use_gpu=True)

    # 1. Mexico 799 v9 (100% Apache 2.0: Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 Bayes)
    res_mx = eng.analyze(BIRD_WAV, mode='mexico_799_v9', threshold=0.5, geo={'lat': 19.51, 'lon': -96.94, 'week': 18})
    assert res_mx['model_version'] == 'avescopio-mexico-799-v9-apache'
    det_mx = [d for d in res_mx['detections'] if d['scientific'] == 'Haemorhous mexicanus']
    assert det_mx and det_mx[0]['score'] >= 0.85

    # 2. Bayesian Geomodel V3.0.5 reduces score significantly out of range (Antarctica vs Mexico)
    res_ant = eng.analyze(BIRD_WAV, mode='mexico_799_v9', threshold=0.5, geo={'lat': -75.0, 'lon': 0.0, 'week': 18})
    det_ant = [d for d in res_ant['detections'] if d['scientific'] == 'Haemorhous mexicanus']
    assert (not det_ant) or (det_ant[0]['score'] < det_mx[0]['score'] - 0.10)

    # 3. sota_v9_apache (16 spp. 100% Apache 2.0) & sota_v9_super (max mAP)
    res_ap = eng.analyze(BIRD_WAV, mode='sota_v9_apache', threshold=0.5)
    assert res_ap['model_version'] == 'avescopio-sota-v9-apache'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_ap['detections'])

    res_sup = eng.analyze(BIRD_WAV, mode='sota_v9_super', threshold=0.5)
    assert res_sup['model_version'] == 'avescopio-sota-v9-super'
    assert any(d['scientific'] == 'Haemorhous mexicanus' and d['score'] >= 0.85 for d in res_sup['detections'])


@pytest.mark.skipif(
    not PERCH_MODEL.exists() or not BN3_MODEL.exists() or not GEO3_MODEL.exists()
    or not (SOTA_V11_DIR / 'avescopio_global_catalog.json').exists()
    or not (SOTA_V11_DIR / 'v11_fusion_params.json').exists(),
    reason='Avescopio v11 Global artifacts not installed',
)
def test_sota_v11_global_all_sensitivities_and_geo():
    eng = AvescopioSOTAEngine(use_gpu=True)
    cat, params = eng._ensure_global_v11()
    assert len(cat) == 11377
    assert 'noisy_or' in params and 'presence_head' in params

    for sens in ('cientifico', 'investigador', 'excursionista'):
        res = eng.analyze(BIRD_WAV, mode='global_v11', sensitivity=sens, geo={'lat': 19.51, 'lon': -96.94, 'week': 18})
        assert res['model_version'] == f'avescopio-global-v11-apache ({sens})'
        assert res['geo_filter'] is not None
        det = [d for d in res['detections'] if d['scientific'] == 'Haemorhous mexicanus']
        assert det and det[0]['score'] >= 0.70 and det[0]['sensitivity'] == sens

    # Out-of-range Antarctica applies Bayesian log-odds penalty (~1.37 logits) vs Mexico
    res_mx = eng.analyze(BIRD_WAV, mode='global_v11', sensitivity='investigador', geo={'lat': 19.51, 'lon': -96.94, 'week': 18})
    res_ant = eng.analyze(BIRD_WAV, mode='global_v11', sensitivity='investigador', geo={'lat': -75.0, 'lon': 0.0, 'week': 18})
    s_mx = max((d['score'] for d in res_mx['detections'] if d['scientific'] == 'Haemorhous mexicanus'), default=0.0)
    s_ant = max((d['score'] for d in res_ant['detections'] if d['scientific'] == 'Haemorhous mexicanus'), default=0.0)
    assert s_ant < s_mx - 0.02
    import math
    logit = lambda p: math.log(p / (1.0 - p))
    assert (logit(s_mx) - logit(s_ant)) >= 1.0
