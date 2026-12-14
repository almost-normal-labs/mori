/* MIT — Deterministic real FFT used when the browser GPU fails parity. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioFFT=api;
  if(typeof tf!=='undefined')tf.registerKernel({kernelName:'STFT',backendName:'cpu',kernelFunc:({backend,inputs:{signal,frameLength,frameStep}})=>{const values=backend.data.get(signal.dataId).values,result=api.stftReal(values,frameLength,frameStep);return backend.makeTensorInfo(result.shape,'float32',result.values);}});
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  const plans=new Map();
  function plan(n){if(plans.has(n))return plans.get(n);if(n<2||(n&(n-1)))throw new Error('FFT length must be a power of two.');const window=new Float64Array(n),cos=new Float64Array(n/2),sin=new Float64Array(n/2),reverse=new Uint32Array(n);const bits=Math.log2(n);for(let i=0;i<n;i++){window[i]=.5-.5*Math.cos(2*Math.PI*i/n);let v=i,r=0;for(let k=0;k<bits;k++){r=(r<<1)|(v&1);v>>=1;}reverse[i]=r;if(i<n/2){cos[i]=Math.cos(-2*Math.PI*i/n);sin[i]=Math.sin(-2*Math.PI*i/n);}}const result={window,cos,sin,reverse};plans.set(n,result);return result;}
  function stftReal(signal,n,step){
    const p=plan(n),frames=Math.max(0,Math.floor((signal.length-n)/step)+1),bins=n/2+1,output=new Float32Array(frames*bins),real=new Float64Array(n),imag=new Float64Array(n);
    for(let frame=0;frame<frames;frame++){
      for(let i=0;i<n;i++){real[p.reverse[i]]=signal[frame*step+i]*p.window[i];imag[i]=0;}
      for(let size=2;size<=n;size*=2){const half=size/2,stride=n/size;for(let base=0;base<n;base+=size)for(let j=0;j<half;j++){const a=base+j,b=a+half,k=j*stride,tr=real[b]*p.cos[k]-imag[b]*p.sin[k],ti=real[b]*p.sin[k]+imag[b]*p.cos[k];real[b]=real[a]-tr;imag[b]=imag[a]-ti;real[a]+=tr;imag[a]+=ti;}}
      for(let i=0;i<bins;i++)output[frame*bins+i]=real[i];
    }
    return {shape:[frames,bins],values:output};
  }
  return {stftReal};
});
