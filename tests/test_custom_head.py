import hashlib,json
import numpy as np
import pytest
from avescopio.custom_head import load_head,predict_head,refine_sequence

def fixture(tmp_path):
    chunks=[];offset=0
    def vector(values):
        nonlocal offset
        a=np.asarray(values,dtype='<f4');result={'offset':offset,'length':a.size};chunks.append(a.tobytes());offset+=a.nbytes;return result
    mean=vector(np.zeros(1024));scale=vector(np.ones(1024));members=[]
    for factor,t in [(1.,1.),(2.,2.)]:
        w=np.zeros((2,1024));w[0,0]=factor;w[1,0]=-factor
        members.append({'temperature':t,'layers':[{'in':1024,'out':2,'activation':'none','weights':vector(w),'bias':vector([.2,-.2])}]})
    data=b''.join(chunks);(tmp_path/'head.weights.bin').write_bytes(data)
    raw={'format_version':2,'embedding_dimensions':1024,'labels':[{'code':'a'},{'code':'other'}],'thresholds':[.5,.5],'temperature':.75,'mean':mean,'scale':scale,'members':members,'weights_file':'head.weights.bin','weights_bytes':len(data),'weights_sha256':hashlib.sha256(data).hexdigest()}
    path=tmp_path/'head.json';path.write_text(json.dumps(raw),encoding='utf-8');return path,raw

def test_binary_ensemble_normalization_and_temperatures(tmp_path):
    path,_=fixture(tmp_path);head=load_head(path);x=np.zeros((3,1024),dtype='float32');x[:,0]=[-2,0,2]
    scores=predict_head(head,x);expected=1/(1+np.exp(-2*(x[:,0]+.15)/.75))
    np.testing.assert_allclose(scores[:,0],expected,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(scores.sum(axis=1),1.,atol=1e-7)

def test_binary_weights_refuse_corruption_or_truncation(tmp_path):
    path,_=fixture(tmp_path);binary=tmp_path/'head.weights.bin';data=bytearray(binary.read_bytes());data[-1]^=1;binary.write_bytes(data)
    with pytest.raises(ValueError,match='integrity'):load_head(path)
    binary.write_bytes(data[:-4])
    with pytest.raises(ValueError,match='integrity'):load_head(path)

def test_invalid_scale_or_layer_shape_is_rejected(tmp_path):
    path,raw=fixture(tmp_path);raw['members'][0]['layers'][0]['out']=3;path.write_text(json.dumps(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='dimensions'):load_head(path)

def test_original_v1_numpy_prediction_remains_compatible(tmp_path):
    w=np.zeros((2,1024));w[0,0]=1;w[1,0]=-1
    raw={'embedding_dimensions':1024,'labels':[{'code':'a'},{'code':'other'}],'mean':[0.]*1024,'scale':[1.]*1024,'temperature':2.,'layers':[{'in':1024,'out':2,'activation':'none','weights':w.ravel().tolist(),'bias':[0.,0.]}]}
    path=tmp_path/'legacy.json';path.write_text(json.dumps(raw),encoding='utf-8');x=np.zeros(1024);x[0]=2
    assert abs(predict_head(load_head(path),x)[0]-1/(1+np.exp(-2)))<1e-7

def test_sigmoid_multilabel_output_and_validation(tmp_path):
    path,raw=fixture(tmp_path);raw['output_activation']='sigmoid';path.write_text(json.dumps(raw),encoding='utf-8')
    head=load_head(path);x=np.zeros((1,1024),dtype='float32');x[0,0]=2.
    scores=predict_head(head,x)
    assert abs(scores[0,0]-1/(1+np.exp(-(2.+.15)/.75)))<1e-6
    assert abs(scores[0,1]-1/(1+np.exp(-(-2.-.15)/.75)))<1e-6
    raw['output_activation']='invalid';path.write_text(json.dumps(raw),encoding='utf-8')
    with pytest.raises(ValueError,match='activation'):load_head(path)

def test_stage2_refine_sequence_gating_and_confuser_suppression():
    head={'labels':[{'code':'sp1'},{'code':'other'}],'postprocess':{'version':1,'confuser_weight':1.0,'non_bird_weight':0.6,'temporal':{'local_weight':0.08,'bout_weight':0.25,'bout_radius':10,'bout_topk':3,'bout_center':0.20,'rec_weight':0.14,'rec_radius':50,'rec_topk':5,'rec_center':0.20,'min_windows':4,'full_gate_windows':10}}}
    raw=np.array([[0.92 if i in (1,2,5,6) else 0.04 if i==3 else 0.35 if i==4 else 0.01,0.1] for i in range(12)],dtype='float32')
    ref=refine_sequence(head,raw,max_other_bird=np.zeros(12),max_non_bird=np.zeros(12),silent=np.zeros(12,dtype=bool))
    assert ref[4,0]>0.40
    assert ref[3,0]<0.12
    iso=np.array([[0.55 if i==6 else 0.01,0.1] for i in range(12)],dtype='float32')
    mob=np.array([0.9 if i==6 else 0.0 for i in range(12)],dtype='float32')
    iso_ref=refine_sequence(head,iso,max_other_bird=mob,max_non_bird=np.zeros(12),silent=np.zeros(12,dtype=bool))
    assert iso_ref[6,0]<0.40
