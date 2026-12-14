/* MIT — Avescopio 2.0. Spectrogram viewer: drawing uses only ImageData, overlays are DOM. */
'use strict';
(function(root){
  const RATE=48000,N=1024,HALF=N/2,MAX_HZ=12000,MAX_BIN=Math.round(MAX_HZ/(RATE/N)),BINS=MAX_BIN+1,RANGE_DB=72;
  const hann=new Float32Array(N),rev=new Uint16Array(N),cos=new Float32Array(HALF),sin=new Float32Array(HALF),re=new Float32Array(N),im=new Float32Array(N);
  const BITS=Math.log2(N);
  for(let i=0;i<N;i++){hann[i]=.5-.5*Math.cos(2*Math.PI*i/(N-1));let r=0;for(let b=0;b<BITS;b++)r|=((i>>b)&1)<<(BITS-1-b);rev[i]=r;}
  for(let i=0;i<HALF;i++){cos[i]=Math.cos(-2*Math.PI*i/N);sin[i]=Math.sin(-2*Math.PI*i/N);}
  // Ramp from the brand's night green through "selva" to the lime accent, ending almost white.
  const STOPS=[[0,[6,13,10]],[.2,[15,34,25]],[.4,[20,80,58]],[.6,[42,154,108]],[.78,[143,209,90]],[.9,[214,240,138]],[1,[246,253,230]]];
  const LUT=new Uint8ClampedArray(256*3);
  for(let i=0;i<256;i++){const v=i/255;let j=1;while(j<STOPS.length-1&&STOPS[j][0]<v)j++;const [a,ca]=STOPS[j-1],[b,cb]=STOPS[j],t=(v-a)/(b-a||1);for(let c=0;c<3;c++)LUT[i*3+c]=Math.round(ca[c]+(cb[c]-ca[c])*t);}
  const COLORS=['#F2A541','#5CC8E6','#F07E9B','#A6D46A','#B49CF0','#F59E6B','#5ED6B4','#E9D45B'];
  function spectrum(samples,offset,out,keepMax){
    for(let i=0;i<N;i++){const source=rev[i],value=samples[offset+source];re[i]=(Number.isFinite(value)?value:0)*hann[source];im[i]=0;}
    for(let size=2;size<=N;size<<=1){const half=size>>1,step=N/size;for(let i=0;i<N;i+=size)for(let k=0,t=0;k<half;k++,t+=step){const a=i+k,b=a+half,wr=cos[t],wi=sin[t],tr=re[b]*wr-im[b]*wi,ti=re[b]*wi+im[b]*wr;re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti;}}
    for(let k=0;k<BINS;k++){const power=re[k]*re[k]+im[k]*im[k];if(!keepMax||power>out[k])out[k]=power;}
  }
  function render(canvas,samples,{start=0,end=null}={}){
    const ctx=canvas&&canvas.getContext?canvas.getContext('2d'):null;if(!ctx||!samples||!samples.length)return null;
    const total=samples.length/RATE;end=end==null?total:Math.min(end,total);start=Math.max(0,Math.min(start,end-1/RATE));
    const dpr=Math.min(2,root.devicePixelRatio||1),width=Math.max(240,Math.min(2400,Math.round((canvas.clientWidth||900)*dpr))),height=Math.max(96,Math.min(720,Math.round((canvas.clientHeight||170)*dpr)));
    canvas.width=width;canvas.height=height;
    const s0=Math.floor(start*RATE),s1=Math.max(s0+1,Math.floor(end*RATE)),perColumn=(s1-s0)/width,frames=Math.max(1,Math.min(4,Math.floor(perColumn/HALF)));
    const power=new Float32Array(width*BINS),column=new Float32Array(BINS);let peak=0;
    for(let x=0;x<width;x++){
      for(let f=0;f<frames;f++)spectrum(samples,Math.round(s0+(x+(f+.5)/frames)*perColumn-HALF),column,f>0);
      power.set(column,x*BINS);for(let k=2;k<BINS;k++)if(column[k]>peak)peak=column[k];
    }
    const floor=10*Math.log10(peak+1e-12)-RANGE_DB,image=ctx.createImageData(width,height),data=image.data;
    for(let y=0;y<height;y++){
      const position=(height-1-y)/Math.max(1,height-1)*MAX_BIN,k0=Math.floor(position),k1=Math.min(MAX_BIN,k0+1),t=position-k0;
      for(let x=0;x<width;x++){const base=x*BINS,p=power[base+k0]*(1-t)+power[base+k1]*t;let v=(10*Math.log10(p+1e-12)-floor)/RANGE_DB;v=v<0?0:v>1?1:v;const c=(v*255|0)*3,i=(y*width+x)*4;data[i]=LUT[c];data[i+1]=LUT[c+1];data[i+2]=LUT[c+2];data[i+3]=255;}
    }
    ctx.putImageData(image,0,0);return {start,end,width,height};
  }
  function ticks(start,end,max=7){const span=Math.max(1e-3,end-start),steps=[.25,.5,1,2,5,10,15,30,60,120,300];const step=steps.find(s=>span/s<=max)||600,values=[];for(let t=Math.ceil(start/step-1e-9)*step;t<=end+1e-6;t+=step)values.push(+t.toFixed(3));return {step,values};}
  function label(seconds,step){const m=Math.floor(seconds/60),s=seconds-m*60,digits=step<1?2:0;return`${m}:${(digits?s.toFixed(digits):String(Math.round(s))).padStart(digits?5:2,'0')}`;}
  function color(index){return COLORS[index%COLORS.length];}
  root.AvescopioVisor={RATE,MAX_HZ,render,ticks,label,color};
})(typeof window!=='undefined'?window:globalThis);
