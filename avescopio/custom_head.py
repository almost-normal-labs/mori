"""NumPy inference for exported regional heads; no PyTorch needed to run them."""
from pathlib import Path
import hashlib,json
import numpy as np

def load_head(path):
    path=Path(path);head=json.loads(path.read_text(encoding='utf-8'))
    if head.get('format_version',1) not in [1,2]:raise ValueError('Unsupported regional classifier format')
    if head.get('format_version')==2:
        filename=head['weights_file']
        if Path(filename).name!=filename:raise ValueError('Invalid regional weight path')
        binary=(path.parent/filename).read_bytes()
        if len(binary)!=head['weights_bytes'] or hashlib.sha256(binary).hexdigest()!=head['weights_sha256']:raise ValueError('Regional weight integrity mismatch')
        data=np.frombuffer(binary,dtype='<f4')
        def vector(spec):
            offset=spec['offset'];length=spec['length']
            if not isinstance(offset,int) or offset<0 or offset%4 or length<1 or offset//4+length>len(data):raise ValueError('Invalid regional weight extent')
            result=data[offset//4:offset//4+length]
            if not np.isfinite(result).all():raise ValueError('Non-finite regional weights')
            return result
        head['mean']=vector(head['mean']);head['scale']=vector(head['scale'])
        for member in head['members']:
            for layer in member['layers']:
                layer['weights']=vector(layer['weights']);layer['bias']=vector(layer['bias'])
    if head.get('embedding_dimensions')!=1024 or len(head['labels'])<2:raise ValueError('Invalid regional classifier dimensions')
    for name in ['mean','scale']:
        values=np.asarray(head[name])
        if values.shape!=(1024,) or not np.isfinite(values).all():raise ValueError('Invalid regional scaling')
    if np.any(np.asarray(head['scale'])<=0):raise ValueError('Invalid regional scale')
    for member in head.get('members',[{'layers':head.get('layers'),'temperature':1.}]):
        if not np.isfinite(member['temperature']) or member['temperature']<=0:raise ValueError('Invalid member temperature')
        width=1024
        for layer in member['layers']:
            if layer['in']!=width or np.size(layer['weights'])!=layer['in']*layer['out'] or np.size(layer['bias'])!=layer['out']:raise ValueError('Invalid regional layer dimensions')
            width=layer['out']
        if width!=len(head['labels']):raise ValueError('Invalid regional output dimensions')
    if not np.isfinite(head['temperature']) or head['temperature']<=0:raise ValueError('Invalid regional temperature')
    if head.get('output_activation','softmax') not in ['softmax','sigmoid']:raise ValueError('Invalid regional output activation')
    return head

def predict_head(head,embeddings):
    x=np.clip((np.asarray(embeddings,dtype='float32')-np.asarray(head['mean'],dtype='float32'))/np.asarray(head['scale'],dtype='float32'),-8,8)
    logits=[]
    for member in head.get('members',[{'layers':head.get('layers'),'temperature':1.}]):
        z=x
        for layer in member['layers']:
            z=z@np.asarray(layer['weights'],dtype='float32').reshape(layer['out'],layer['in']).T+np.asarray(layer['bias'],dtype='float32')
            if layer['activation']=='relu':z=np.maximum(z,0)
        logits.append(z/member.get('temperature',1.))
    z=sum(logits)/len(logits)/head['temperature']
    if head.get('output_activation','softmax')=='sigmoid':return 1./(1.+np.exp(-np.clip(z,-80.,80.)))
    e=np.exp(z-z.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def refine_sequence(head,raw_probs,max_other_bird=None,max_non_bird=None,silent=None):
    """Stage-2 confuser suppression + leave-neighborhood-out multi-scale temporal context."""
    pp=head.get('postprocess')
    probs=np.asarray(raw_probs,dtype='float32').copy()
    if not pp or probs.ndim!=2 or len(probs)==0:return probs
    n_target=sum(1 for l in head['labels'] if l.get('code')!='other')
    p=np.clip(probs[:,:n_target],1e-6,1.-1e-6)
    z=np.log(p/(1.-p))
    cw=float(pp.get('confuser_weight',0.));nw=float(pp.get('non_bird_weight',0.))
    if cw>0 and max_other_bird is not None:
        mob=np.asarray(max_other_bird,dtype='float32').reshape(-1,1)
        z=z-cw*np.maximum(0.,mob-p)
    if nw>0 and max_non_bird is not None:
        mnb=np.asarray(max_non_bird,dtype='float32').reshape(-1,1)
        z=z-nw*mnb
    tp=pp.get('temporal')
    T=len(z)
    if tp and T>=int(tp.get('min_windows',4)):
        min_w=int(tp.get('min_windows',4));full_w=max(min_w+1,int(tp.get('full_gate_windows',14)))
        gate=float(min(1.,max(0.,(T-min_w+1)/(full_w-min_w+1))))
        p_act=1./(1.+np.exp(-np.clip(z,-80.,80.)))
        if silent is not None:p_act=np.where(np.asarray(silent,dtype=bool).reshape(-1,1),0.,p_act)
        pad=np.pad(z,((1,1),(0,0)),mode='edge')
        z_loc=0.25*pad[:-2]+0.50*pad[1:-1]+0.25*pad[2:]
        br=int(tp.get('bout_radius',20));bk=int(tp.get('bout_topk',3));bc=float(tp.get('bout_center',0.15))
        rr=int(tp.get('rec_radius',120));rk=int(tp.get('rec_topk',5));rc=float(tp.get('rec_center',0.15))
        bout_ev=np.zeros_like(p_act);rec_ev=np.zeros_like(p_act)
        for t in range(T):
            a,b=max(0,t-br),min(T,t+br+1)
            idx=[i for i in range(a,b) if abs(i-t)>1]
            if idx:
                sub=p_act[idx];k=min(bk,len(sub))
                bout_ev[t]=np.partition(sub,-k,axis=0)[-k:].mean(axis=0)
            ra,rb=max(0,t-rr),min(T,t+rr+1)
            ridx=[i for i in range(ra,rb) if abs(i-t)>2]
            if ridx:
                rsub=p_act[ridx];k2=min(rk,len(rsub))
                rec_ev[t]=np.partition(rsub,-k2,axis=0)[-k2:].mean(axis=0)
        wl=float(tp.get('local_weight',0.));wb=float(tp.get('bout_weight',0.));wr=float(tp.get('rec_weight',0.))
        pos_gate=np.clip((p_act-0.12)/0.20,0.,1.)
        db=(bout_ev-bc)*4.;dr=(rec_ev-rc)*3.
        dctx=wb*np.where(db>0,db*pos_gate,db)+wr*np.where(dr>0,dr*pos_gate,dr)
        z=(1.-gate*wl)*z+(gate*wl)*z_loc+gate*dctx
    probs[:,:n_target]=1./(1.+np.exp(-np.clip(z,-80.,80.)))
    return probs
