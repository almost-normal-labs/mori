/* MIT — Audio decoding, signal diagnostics and evidence WAV exports. */
(function(root,factory){const api=factory(root);if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioAudio=api;})(typeof globalThis!=='undefined'?globalThis:this,function(root){
  'use strict';const RATE=48000,MAX_BYTES=100*1024*1024,MAX_SECONDS=600;
  function checkAbort(signal){if(signal?.aborted)throw new DOMException('Operación cancelada.','AbortError');}
  async function digest(file,signal){if(!file||!file.size||file.size>MAX_BYTES)throw new Error('Selecciona un archivo no vacío de hasta 100 MB.');checkAbort(signal);const bytes=await file.arrayBuffer();checkAbort(signal);const result=await root.crypto.subtle.digest('SHA-256',bytes);checkAbort(signal);return {bytes,sha256:Array.from(new Uint8Array(result),v=>v.toString(16).padStart(2,'0')).join('')};}
  function preflightWav(bytes){
    if(bytes.byteLength<12)return;const view=new DataView(bytes),tag=offset=>String.fromCharCode(...new Uint8Array(bytes,offset,4));if(tag(0)!=='RIFF'||tag(8)!=='WAVE')return;let byteRate=0;
    for(let offset=12;offset+8<=bytes.byteLength;){const kind=tag(offset),size=view.getUint32(offset+4,true);if(offset+8+size>bytes.byteLength)throw new Error('El WAV está incompleto.');if(kind==='fmt '&&size>=16)byteRate=view.getUint32(offset+16,true);if(kind==='data'&&byteRate&&size/byteRate>MAX_SECONDS)throw new Error('El archivo excede 10 minutos. Divídelo antes de analizarlo.');offset+=8+size+(size%2);}
  }
  function mixChannels(decoded){
    const pcm=new Float32Array(decoded.length);let strongest=0;
    for(let c=0;c<decoded.numberOfChannels;c++){const values=decoded.getChannelData(c);let energy=0;for(let i=0;i<pcm.length;i++){pcm[i]+=values[i]/decoded.numberOfChannels;energy+=values[i]*values[i];}strongest=Math.max(strongest,energy);}
    if(decoded.numberOfChannels>1&&strongest/pcm.length>1e-8){let energy=0;for(const x of pcm)energy+=x*x;if(energy<strongest*.01)throw new Error('Los canales estéreo se cancelan al mezclarse. Selecciona un canal del original y exporta un nuevo archivo mono antes de analizar.');}return pcm;
  }
  function signalStats(samples){
    if(!samples.length)throw new Error('El audio está vacío.');let energy=0,peak=0,clipped=0;
    for(const value of samples){if(!Number.isFinite(value))throw new Error('El audio contiene muestras no válidas.');const amplitude=Math.abs(value);energy+=value*value;peak=Math.max(peak,amplitude);if(amplitude>=.9999)clipped++;}
    const rms=Math.sqrt(energy/samples.length),clippedRatio=clipped/samples.length;
    return {rms_dbfs:rms?20*Math.log10(rms):-160,peak_dbfs:peak?20*Math.log10(peak):-160,clipped_ratio:clippedRatio,silent:peak<1e-5,low_level:rms>0&&20*Math.log10(rms)<-55,possible_clipping:clippedRatio>.001};
  }
  async function decode(file,{signal}={}){
    const {bytes,sha256}=await digest(file,signal);preflightWav(bytes);const Context=root.AudioContext||root.webkitAudioContext;
    if(!Context)throw new Error('Este navegador no admite decodificación de audio.');let decoded;const context=new Context({sampleRate:RATE});
    try{decoded=await context.decodeAudioData(bytes);}catch(error){throw new Error('Formato de audio no reconocido o archivo dañado.');}finally{await context.close();}
    checkAbort(signal);if(decoded.duration>MAX_SECONDS)throw new Error('El archivo excede 10 minutos. Divídelo antes de analizarlo.');if(!decoded.length)throw new Error('El audio está vacío.');
    let pcm=mixChannels(decoded);
    if(decoded.sampleRate!==RATE){const offline=new root.OfflineAudioContext(1,Math.ceil(decoded.duration*RATE),RATE),source=offline.createBufferSource(),mono=offline.createBuffer(1,pcm.length,decoded.sampleRate);mono.getChannelData(0).set(pcm);source.buffer=mono;source.connect(offline.destination);source.start();decoded=await offline.startRendering();pcm=decoded.getChannelData(0).slice();}
    checkAbort(signal);
    const quality=signalStats(pcm);checkAbort(signal);return {pcm,sha256,duration:pcm.length/RATE,quality};
  }
  function wavClip(samples,start,end,rate=RATE){
    if(!Number.isFinite(start)||!Number.isFinite(end)||start<0||end<=start||end>samples.length/rate+.001)throw new Error('El intervalo de exportación no es válido.');
    const first=Math.floor(start*rate),last=Math.min(samples.length,Math.ceil(end*rate)),count=last-first;if(!count)throw new Error('El intervalo no tiene muestras.');
    const buffer=new ArrayBuffer(44+count*2),view=new DataView(buffer),write=(offset,text)=>{for(let i=0;i<text.length;i++)view.setUint8(offset+i,text.charCodeAt(i));};
    write(0,'RIFF');view.setUint32(4,36+count*2,true);write(8,'WAVE');write(12,'fmt ');view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);view.setUint32(24,rate,true);view.setUint32(28,rate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);write(36,'data');view.setUint32(40,count*2,true);
    for(let i=0;i<count;i++){const value=samples[first+i];if(!Number.isFinite(value))throw new Error('El fragmento contiene muestras no válidas.');const clamped=Math.max(-1,Math.min(1,value));view.setInt16(44+i*2,Math.round(clamped*(clamped<0?32768:32767)),true);}return buffer;
  }
  function clipName(file,scientific,start,end){const stem=String(file).replace(/\.[^.]+$/,'').replace(/[<>:"/\\|?*\u0000-\u001f]/g,'_').slice(0,90);const species=String(scientific).replace(/[^\p{L}\p{N}._ -]/gu,'_').slice(0,60);return `${stem}__${species}__${start.toFixed(3)}-${end.toFixed(3)}s.wav`;}
  return {RATE,MAX_BYTES,MAX_SECONDS,decode,digest,signalStats,wavClip,clipName,preflightWav,mixChannels};
});
