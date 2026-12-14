/* MIT — Regional classifiers, legacy JSON and verified float32 binary ensembles. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioHead=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  function requireValue(condition){if(!condition)throw new Error('El clasificador regional está incompleto o no es compatible.');}
  function decode(raw,binary=null){
    const version=raw.format_version||1;requireValue(version===1||version===2);
    requireValue(raw.embedding_dimensions===1024&&Array.isArray(raw.labels)&&raw.labels.length>1&&raw.labels.length<=1000);
    const view=binary?new DataView(binary):null;
    if(version===2)requireValue(view&&view.byteLength===raw.weights_bytes&&view.byteLength<=64*1024*1024);
    function vector(source,length){
      let values;
      if(version===2){requireValue(source&&Number.isSafeInteger(source.offset)&&source.offset>=0&&source.offset%4===0&&source.length===length&&source.offset+length*4<=view.byteLength);values=new Float32Array(length);for(let i=0;i<length;i++)values[i]=view.getFloat32(source.offset+i*4,true);}
      else{requireValue((Array.isArray(source)||ArrayBuffer.isView(source))&&source.length===length);values=Float32Array.from(source);}
      requireValue(values.every(Number.isFinite));return values;
    }
    const mean=vector(raw.mean,1024),scale=vector(raw.scale,1024);requireValue(scale.every(v=>v>0));
    const members=version===2?raw.members:[{name:raw.architecture,temperature:1,layers:raw.layers}];requireValue(Array.isArray(members)&&members.length>=1&&members.length<=5);
    const decoded=members.map(member=>{
      requireValue(Number.isFinite(member.temperature)&&member.temperature>0&&member.temperature<=16&&Array.isArray(member.layers)&&member.layers.length>=1&&member.layers.length<=8);
      let width=1024;
      const layers=member.layers.map((layer,i)=>{requireValue(layer.in===width&&Number.isSafeInteger(layer.out)&&layer.out>0&&layer.out<=4096&&['relu','none'].includes(layer.activation));width=layer.out;if(i===member.layers.length-1)requireValue(width===raw.labels.length&&layer.activation==='none');return {in:layer.in,out:layer.out,activation:layer.activation,weights:vector(layer.weights,layer.in*layer.out),bias:vector(layer.bias,layer.out)};});
      return {name:member.name,temperature:member.temperature,layers};
    });
    requireValue(Number.isFinite(raw.temperature)&&raw.temperature>0&&raw.temperature<=16);
    requireValue(Array.isArray(raw.thresholds)&&raw.thresholds.length===raw.labels.length&&raw.thresholds.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
    const output_activation=raw.output_activation||'softmax';requireValue(['softmax','sigmoid'].includes(output_activation));
    const postprocess=raw.postprocess||null;
    if(postprocess!==null)requireValue(typeof postprocess==='object'&&!Array.isArray(postprocess));
    return {version:raw.version,architecture:raw.architecture,labels:raw.labels,thresholds:raw.thresholds,temperature:raw.temperature,output_activation,postprocess,mean,scale,members:decoded};
  }
  function compile(tf,raw,binary=null){
    const decoded=decode(raw,binary),created=[];
    const keep=t=>{created.push(t);return t};
    try{
      return {version:decoded.version,architecture:decoded.architecture,labels:decoded.labels,thresholds:decoded.thresholds,temperature:decoded.temperature,output_activation:decoded.output_activation,postprocess:decoded.postprocess,meanTensor:keep(tf.tensor1d(decoded.mean)),scaleTensor:keep(tf.tensor1d(decoded.scale)),members:decoded.members.map(member=>({temperature:member.temperature,layers:member.layers.map(layer=>({activation:layer.activation,kernel:keep(tf.tidy(()=>tf.tensor2d(layer.weights,[layer.out,layer.in]).transpose())),biasTensor:keep(tf.tensor1d(layer.bias))}))}))};
    }catch(error){created.forEach(t=>t.dispose());throw error;}
  }
  function predict(tf,head,embedding){return tf.tidy(()=>{
    const scaled=embedding.sub(head.meanTensor).div(head.scaleTensor).clipByValue(-8,8);
    const logits=head.members.map(member=>{let x=scaled;for(const layer of member.layers){x=x.matMul(layer.kernel).add(layer.biasTensor);if(layer.activation==='relu')x=x.relu();}return x.div(member.temperature);});
    const combined=tf.addN(logits).div(head.members.length).div(head.temperature);
    return head.output_activation==='sigmoid'?combined.sigmoid():combined.softmax();
  });}
  function sigmoidScalar(v){return 1/(1+Math.exp(-Math.max(-80,Math.min(80,v))));}
  function topKMean(values,k){
    if(!values.length)return 0;
    const take=Math.min(k,values.length);
    values.sort((a,b)=>b-a);
    let sum=0;for(let i=0;i<take;i++)sum+=values[i];
    return sum/take;
  }
  function refineSequence(head,rawRows,{maxOtherBird=null,maxNonBird=null,silent=null}={}){
    const pp=head?.postprocess;
    if(!pp||!Array.isArray(rawRows)||!rawRows.length)return rawRows;
    const T=rawRows.length,C=head.labels.filter(l=>l.code!=='other').length;
    const out=rawRows.map(r=>Float32Array.from(r));
    const z=Array.from({length:T},(_,t)=>{
      const row=new Float32Array(C);
      for(let c=0;c<C;c++){const p=Math.max(1e-6,Math.min(1-1e-6,out[t][c]));row[c]=Math.log(p/(1-p));}
      return row;
    });
    const cw=Number(pp.confuser_weight||0),nw=Number(pp.non_bird_weight||0);
    if(cw>0&&maxOtherBird)for(let t=0;t<T;t++){const mob=maxOtherBird[t]||0;for(let c=0;c<C;c++){const p=Math.max(1e-6,Math.min(1-1e-6,out[t][c]));z[t][c]-=cw*Math.max(0,mob-p);}}
    if(nw>0&&maxNonBird)for(let t=0;t<T;t++){const mnb=maxNonBird[t]||0;for(let c=0;c<C;c++)z[t][c]-=nw*mnb;}
    const tp=pp.temporal;
    if(tp&&T>=(tp.min_windows??4)){
      const minW=tp.min_windows??4,fullW=Math.max(minW+1,tp.full_gate_windows??14);
      const gate=Math.min(1,Math.max(0,(T-minW+1)/(fullW-minW+1)));
      const pAct=Array.from({length:T},(_,t)=>{const row=new Float32Array(C);if(!silent?.[t])for(let c=0;c<C;c++)row[c]=sigmoidScalar(z[t][c]);return row;});
      const br=tp.bout_radius??20,bk=tp.bout_topk??3,bc=tp.bout_center??0.15;
      const rr=tp.rec_radius??120,rk=tp.rec_topk??5,rc=tp.rec_center??0.15;
      const wl=Number(tp.local_weight||0),wb=Number(tp.bout_weight||0),wr=Number(tp.rec_weight||0);
      const zNext=Array.from({length:T},()=>new Float32Array(C));
      for(let t=0;t<T;t++){
        const prev=z[Math.max(0,t-1)],cur=z[t],next=z[Math.min(T-1,t+1)];
        const a=Math.max(0,t-br),b=Math.min(T,t+br+1),ra=Math.max(0,t-rr),rb=Math.min(T,t+rr+1);
        for(let c=0;c<C;c++){
          const zLoc=0.25*prev[c]+0.5*cur[c]+0.25*next[c];
          const bVals=[];for(let i=a;i<b;i++)if(Math.abs(i-t)>1)bVals.push(pAct[i][c]);
          const rVals=[];for(let i=ra;i<rb;i++)if(Math.abs(i-t)>2)rVals.push(pAct[i][c]);
          const bEv=topKMean(bVals,bk),rEv=topKMean(rVals,rk);
          const posGate=Math.min(1,Math.max(0,(pAct[t][c]-0.12)/0.20));
          const db=(bEv-bc)*4,dr=(rEv-rc)*3;
          const dctx=wb*(db>0?db*posGate:db)+wr*(dr>0?dr*posGate:dr);
          zNext[t][c]=(1-gate*wl)*cur[c]+(gate*wl)*zLoc+gate*dctx;
        }
      }
      for(let t=0;t<T;t++)for(let c=0;c<C;c++)out[t][c]=sigmoidScalar(zNext[t][c]);
    }else{
      for(let t=0;t<T;t++)for(let c=0;c<C;c++)out[t][c]=sigmoidScalar(z[t][c]);
    }
    return out;
  }
  function dispose(head){if(!head)return;head.meanTensor?.dispose();head.scaleTensor?.dispose();for(const member of head.members)for(const layer of member.layers){layer.kernel?.dispose();layer.biasTensor?.dispose();}}
  return {decode,compile,predict,refineSequence,dispose};
});
