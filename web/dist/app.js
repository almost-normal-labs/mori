/* MIT — Avescopio. All audio inference and notebook storage run locally. */
'use strict';
const $=id=>document.getElementById(id);
const N=window.AvescopioNotebook,A=window.AvescopioAudio,APP_VERSION='2.0';
const CUSTOM_MODEL_VERSION='avescopio-mx-v5';
let pcm=null,file=null,audioUrl=null,worker=null,busy=false,decoding=false,requestingMic=false,report=null,recording=null,stream=null,recordTimer=null,recordTicker=null,recordStarted=0,trainingReport=null,exampleInfo=null,audioLoadToken=0,audioSha256=null,signalQuality=null,pendingAnalysis=null,activeJob=null,storageBlocked=false,recoveryRaw=null;
const STORAGE='avescopio.notebook.v1';
const notebookStore=new window.AvescopioStore.Store({normalize:N.normalizeRecords});
let notebook=[],pendingWrites=0,notebookLimit=25,reportNeedsRescue=false,editsNeedRescue=false;
const failedEdits=new Map(),reviewLimits=new Map();
try{recoveryRaw=localStorage.getItem(STORAGE);notebook=notebookStore.read();}catch{storageBlocked=true;}
function emit(name,detail={}){try{document.dispatchEvent(new CustomEvent(name,{detail}));}catch{}}
let discardRecording=false;
function setRecordLabel(on){const b=$('record-btn');b.setAttribute('aria-label',on?`Terminar de escuchar · ${fmt((Date.now()-recordStarted)/1000)}`:'Escuchar');}
function notice(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error)}
function fmt(seconds){const m=Math.floor(seconds/60),s=seconds-m*60;return`${String(m).padStart(2,'0')}:${s.toFixed(1).padStart(4,'0')}`}
function mediaLocked(){return busy||decoding||requestingMic||recording!==null;}
function applyLocks(){const locked=mediaLocked();$('analyze-btn').disabled=locked||!pcm;for(const id of ['audio-file','example-btn','clear-btn','model-select','threshold','site-name','observation-date','project-name','observer-name','observation-time','batch-files','geo-lat','geo-lon','geo-locate','geo-clear'])if($(id))$(id).disabled=locked;$('record-btn').disabled=busy||decoding||requestingMic;document.dispatchEvent(new Event('avescopio-locks'));}
function setBusy(value,mode='single'){busy=value;applyLocks();$('cancel-btn').hidden=!value||mode==='batch';$('progress-wrap').hidden=!value||mode==='batch';}
function contextMetadata(){return N.validateContext({project:$('project-name').value,observer:$('observer-name').value,site:$('site-name').value,observation_date:$('observation-date').value,observation_time:$('observation-time').value,time_zone:Intl.DateTimeFormat().resolvedOptions().timeZone||'',threshold:Number($('threshold').value)});}
function analysisSnapshot(audio,source,context=contextMetadata(),attribution=null){return {id:crypto.randomUUID(),file:source.name,audio_sha256:audio.sha256,audio_bytes:source.size,app_version:APP_VERSION,duration:audio.duration,signal_quality:audio.quality,audio_attribution:attribution,...context};}
function updateOnline(){document.documentElement.classList.toggle('is-offline',!navigator.onLine);}
window.addEventListener('online',updateOnline);window.addEventListener('offline',updateOnline);updateOnline();
$('observation-date').value=new Date(Date.now()-new Date().getTimezoneOffset()*60000).toISOString().slice(0,10);
$('threshold').addEventListener('input',()=>{$('threshold-value').textContent=Number($('threshold').value).toFixed(2)});
const MODEL_HINTS={
  global:'6,522 etiquetas globales. Recomendado para uso general sin servidor.',
  custom:'Clasificador regional MX v5 (multi-micrófono + Etapa 2 temporal y supresión de confusores): 16 especies calibradas para campo.',
  global_v11:'Avescopio Mundial v11 · Modo Investigador (11,377 taxones, 9,788 aves, 100% Apache 2.0): fusión Noisy-OR calibrada + decodificador jerárquico de 2 etapas + GPS bayesiano.',
  global_v11_cientifico:'Avescopio Mundial v11 · Modo Científico ultra-limpio (11,377 taxones, 100% Apache 2.0): máxima precisión y mínimo absoluto de especies fantasma.',
  global_v11_excursionista:'Avescopio Mundial v11 · Modo Excursionista alto recall (11,377 taxones, 100% Apache 2.0): prioriza no perder especies durante caminatas y expediciones.',
  mexico_799_v9:'Avescopio v9 México local (RTX GPU/CPU, 100% Apache 2.0): 799 aves de México con Google Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 bayesiano + contexto temporal v9.',
  sota_v9_super:'Avescopio v9 SOTA Super local (RTX GPU/CPU): máximo mAP en las 16 especies del álbum (v7 Super + BirdNET+ V3.0 + Geomodel V3.0.5 + temporal v9).',
  sota_v9_apache:'Avescopio v9 Apache 2.0 local (RTX GPU/CPU): 16 especies con Perch 2.0 + BirdNET+ V3.0 a 32 kHz + Geomodel V3.0.5 bayesiano.',
  sota_v7_super:'Avescopio v7 SOTA local (RTX GPU/CPU): Super-Ensemble Triple-Foundation v7.',
  mexico_799_v7:'Avescopio v7 México local (RTX GPU/CPU): 799 aves de México v7.',
  sota_fusion_v6:'Avescopio SOTA v6 local (GPU/CPU): fusión Google Perch 2.0 + BirdNET 2.4.',
  perch2_global:'Google DeepMind Perch 2.0 local (GPU/CPU): 14,795 especies globales (aves, anfibios, mamíferos e insectos).'
};
function isLocalSotaEngine(engine){return ['global_v11','global_v11_cientifico','global_v11_excursionista','mexico_799_v9','sota_v9_super','sota_v9_apache','sota_v7_super','mexico_799_v7','sota_fusion_v6','perch2_sota_v6','perch2_global'].includes(engine);}
function updateModelHint(){$('model-hint').textContent=MODEL_HINTS[$('model-select').value]||'';}
$('model-select').addEventListener('change',updateModelHint);updateModelHint();
async function detectLocalSota(){
  try{
    if(!/^https?:$/i.test(location.protocol))return;
    const r=await fetch('/api/sota/status',{cache:'no-store'});
    if(!r.ok)return;
    const info=await r.json();
    if(!info?.available)return;
    const sel=$('model-select'),hw=info.provider==='CUDAExecutionProvider'?'RTX GPU':'CPU';
    const modes=Array.isArray(info.modes)?info.modes:[];
    const hasV11=modes.includes('global_v11');
    const hasV9=modes.includes('mexico_799_v9');
    const hasV7=modes.includes('sota_v7_super');
    const options=hasV11?[
      ['global_v11',`Avescopio Mundial v11 · Investigador (${info.species_birds_global||9788} aves · ${hw})`],
      ['global_v11_cientifico',`Avescopio Mundial v11 · Científico estricto (${hw})`],
      ['global_v11_excursionista',`Avescopio Mundial v11 · Excursionista alto recall (${hw})`],
      ['mexico_799_v9',`Avescopio v9 México · ${info.species_mexico||799} especies (${hw})`],
      ['perch2_global',`Google Perch 2.0 Global (${info.species_global||14795} especies · ${hw})`],
    ]:hasV9?[
      ['mexico_799_v9',`Avescopio v9 México · ${info.species_mexico||799} especies Apache 2.0 (${hw})`],
      ['sota_v9_super',`Avescopio v9 SOTA Super (16 especies · ${hw})`],
      ['sota_v9_apache',`Avescopio v9 Dual Apache 2.0 (16 especies · ${hw})`],
      ['perch2_global',`Google Perch 2.0 Global (${info.species_global||14795} especies · ${hw})`],
    ]:hasV7?[
      ['sota_v7_super',`Avescopio v7 SOTA · Triple-Foundation (16 especies · ${hw})`],
      ['mexico_799_v7',`Avescopio v7 México · ${info.species_mexico||799} especies Triple-Foundation (${hw})`],
      ['perch2_global',`Google Perch 2.0 Global (${info.species_global||14795} especies · ${hw})`],
    ]:[
      ['sota_fusion_v6',`Avescopio SOTA v6 · Perch 2.0 + BirdNET (16 especies · ${hw})`],
      ['perch2_global',`Google Perch 2.0 Global (${info.species_global||14795} especies · ${hw})`],
    ];
    for(const [val,label] of options){
      if(![...sel.options].some(o=>o.value===val)){const opt=new Option(label,val);sel.append(opt);}
    }
    $('engine-status').textContent=`${hasV9?'SOTA v9':hasV7?'SOTA v7':'SOTA v6'} local listo · ${hw}`;
  }catch{}
}
detectLocalSota();
function birdnetWeek(dateStr){const m=String(dateStr||'').match(/^(\d{4})-(\d{2})-(\d{2})$/);if(!m)return -1;const month=Number(m[2]),day=Number(m[3]);if(month<1||month>12||day<1||day>31)return -1;return Math.max(1,Math.min(48,(month-1)*4+Math.min(4,Math.floor((day-1)/8)+1)));}
function geoFilterPayload(){
  const latStr=$('geo-lat')?.value?.trim()??'',lonStr=$('geo-lon')?.value?.trim()??'';
  if(!latStr||!lonStr)return null;
  const lat=Number(latStr),lon=Number(lonStr);
  if(!Number.isFinite(lat)||!Number.isFinite(lon)||lat<-90||lat>90||lon<-180||lon>180)return null;
  return {lat,lon,week:birdnetWeek($('observation-date')?.value)};
}
function syncGeoButtons(){const has=!!($('geo-lat')?.value?.trim()||$('geo-lon')?.value?.trim());if($('geo-clear'))$('geo-clear').hidden=!has;}
$('geo-lat')?.addEventListener('input',syncGeoButtons);$('geo-lon')?.addEventListener('input',syncGeoButtons);
$('geo-clear')?.addEventListener('click',()=>{if($('geo-lat'))$('geo-lat').value='';if($('geo-lon'))$('geo-lon').value='';syncGeoButtons();});
$('geo-locate')?.addEventListener('click',()=>{
  if(!navigator.geolocation){notice('Este navegador no ofrece geolocalización local. Puedes escribir latitud y longitud manualmente.',true);return;}
  notice('Obteniendo ubicación local…');
  navigator.geolocation.getCurrentPosition(pos=>{if($('geo-lat'))$('geo-lat').value=pos.coords.latitude.toFixed(4);if($('geo-lon'))$('geo-lon').value=pos.coords.longitude.toFixed(4);syncGeoButtons();notice('Coordenadas cargadas para el filtro geográfico local.');},err=>notice('No se pudo obtener la ubicación: '+err.message,true),{timeout:10000,maximumAge:300000});
});
const VIEW_LABELS={analysis:'Escuchar',collection:'Mis aves',notebook:'Salidas',models:'Acerca de'};
document.querySelectorAll('.nav').forEach(button=>button.addEventListener('click',()=>{
  document.querySelectorAll('.nav').forEach(b=>{const on=b.dataset.view===button.dataset.view;b.classList.toggle('active',on);if(on)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  ['analysis','notebook','collection','models'].forEach(v=>$(v+'-view').hidden=v!==button.dataset.view);
  document.title=`${VIEW_LABELS[button.dataset.view]} · Avescopio`;
  if(button.dataset.view==='notebook')renderNotebook();
  if(button.dataset.view==='collection')window.AvescopioCollection?.show();
  if(button.dataset.view==='analysis')ensureVisorSize();
  window.scrollTo(0,0);
}));
function resetResults(){report=null;activeSegmentId=null;$('results-empty').hidden=false;$('results-content').hidden=true;$('result-count').textContent='0 especies';$('result-list').replaceChildren();$('timeline').replaceChildren();$('timeline').hidden=true;}
async function loadAudio(nextFile,attribution=null){
  if(mediaLocked())return false;
  if(reportNeedsRescue){notice('Exporta el JSON del resultado sin guardar antes de cambiar de audio.',true);return false;}
  const loadId=++audioLoadToken;
  decoding=true;applyLocks();
  notice('Decodificando el audio…');
  try{
    const decoded=await A.decode(nextFile),samples=decoded.pcm,digest=decoded.sha256;
    if(loadId!==audioLoadToken)return;
    pcm=samples;file=nextFile;audioSha256=digest;signalQuality=decoded.quality;exampleInfo=attribution;stopAt=null;resetResults();
    if(audioUrl)URL.revokeObjectURL(audioUrl);audioUrl=URL.createObjectURL(file);$('audio-player').src=audioUrl;
    $('file-name').textContent=file.name;$('file-meta').textContent=`${fmt(decoded.duration)} · ${(file.size/1024/1024).toFixed(2)} MB · mono a 48 kHz · SHA-256 ${digest.slice(0,12)}…`;
    $('audio-attribution').textContent=attribution?`Ejemplo real: ${attribution.scientific} · ${attribution.author} · XC${attribution.id} · ${attribution.license}`:'';
    $('audio-details').hidden=false;$('dropzone').hidden=true;
    const q=decoded.quality;$('signal-quality').textContent=`Nivel RMS ${q.rms_dbfs.toFixed(1)} dBFS · pico ${q.peak_dbfs.toFixed(1)} dBFS${q.silent?' · Señal prácticamente silenciosa':q.possible_clipping?' · Posible saturación':q.low_level?' · Señal de nivel muy bajo':''}`;$('signal-quality').classList.toggle('attention',q.silent||q.possible_clipping||q.low_level);
    $('spectrogram-label').textContent='ESPECTROGRAMA · AUDIO COMPLETO';$('spectrum-reset').hidden=true;
    view={start:0,end:samples.length/48000};band=null;renderVisor();notice('');emit('avescopio-audio',{ok:true});return true;
  }catch(error){if(loadId===audioLoadToken){notice('No se pudo cargar el audio: '+error.message,true);emit('avescopio-audio',{ok:false,message:'No se pudo cargar el audio: '+error.message});}return false;}
  finally{decoding=false;applyLocks();}
}
$('audio-file').addEventListener('change',event=>{if(event.target.files[0])loadAudio(event.target.files[0])});
['dragenter','dragover'].forEach(type=>$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.add('dragover')}));
['dragleave','drop'].forEach(type=>$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.remove('dragover');if(type==='drop'&&e.dataTransfer.files[0])loadAudio(e.dataTransfer.files[0])}));
$('clear-btn').addEventListener('click',()=>{if(mediaLocked())return;if(reportNeedsRescue){notice('Exporta el JSON del resultado sin guardar antes de quitar el audio.',true);return;}++audioLoadToken;pcm=null;file=null;exampleInfo=null;audioSha256=null;resetResults();$('audio-player').pause();stopAt=null;$('audio-player').removeAttribute('src');if(audioUrl)URL.revokeObjectURL(audioUrl);audioUrl=null;view=null;band=null;$('visor-band').hidden=true;$('playhead').hidden=true;$('audio-details').hidden=true;$('dropzone').hidden=false;$('audio-file').value='';$('analyze-btn').disabled=true;notice('');});
$('example-btn').addEventListener('click',async()=>{
  try{notice('Cargando una grabación pública de ejemplo…');const r=await fetch('example/info.json');if(!r.ok)throw new Error('Ejemplo aún no disponible.');const info=await r.json();const audio=await fetch('example/bird.wav');if(!audio.ok)throw new Error('No se pudo descargar el audio de ejemplo.');await loadAudio(new File([await audio.blob()],`XC${info.id} · ${info.common}.wav`,{type:'audio/wav'}),info);}catch(e){notice(e.message,true);emit('avescopio-audio',{ok:false,message:e.message});}
});
$('record-btn').addEventListener('click',async()=>{
  if(recording&&recording.state==='recording'){recording.stop();return;}
  if(reportNeedsRescue){notice('Exporta el JSON del resultado sin guardar antes de grabar otro audio.',true);return;}
  if(mediaLocked())return;
  if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){notice('La grabación requiere un navegador compatible y HTTPS, o localhost. Puedes cargar un archivo.',true);return;}
  requestingMic=true;applyLocks();
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true});requestingMic=false;const chunks=[];
    recording=new MediaRecorder(stream);recordStarted=Date.now();const capture=recording,captureStream=stream;let bytes=0,finished=false;
    const finish=async(error=null)=>{if(finished)return;finished=true;clearTimeout(recordTimer);clearInterval(recordTicker);captureStream.getTracks().forEach(t=>t.stop());$('record-btn').classList.remove('recording');setRecordLabel(false);if(recording===capture)recording=null;stream=null;applyLocks();if(error){notice('Error de grabación: '+error,true);emit('avescopio-recording',{state:'error',message:'Error de grabación: '+error});return;}if(discardRecording){discardRecording=false;notice('Grabación descartada.');emit('avescopio-recording',{state:'discarded'});return;}emit('avescopio-recording',{state:'stopped'});const mime=capture.mimeType||'audio/webm';await loadAudio(new File(chunks,`Campo ${new Date().toISOString().replace(/[:.]/g,'-')}.${mime.includes('mp4')?'m4a':'webm'}`,{type:mime}));};
    capture.ondataavailable=e=>{if(e.data.size){bytes+=e.data.size;if(bytes>A.MAX_BYTES){finish('Se alcanzó el límite de 100 MB. Usa una grabación más corta.');try{capture.stop();}catch{}return;}chunks.push(e.data);}};
    capture.onstop=()=>finish();capture.onerror=e=>{finish(e.error?.message||'El dispositivo interrumpió la grabación.');try{if(capture.state!=='inactive')capture.stop();}catch{}};
    for(const track of captureStream.getTracks())track.addEventListener('ended',()=>{if(!finished&&capture.state==='recording')capture.stop();});
    recording.start(1000);discardRecording=false;$('record-btn').classList.add('recording');applyLocks();
    const tick=()=>setRecordLabel(true);tick();recordTicker=setInterval(tick,500);recordTimer=setTimeout(()=>{if(recording?.state==='recording')recording.stop()},600000);notice('');emit('avescopio-recording',{state:'started',stream:captureStream});
  }catch(error){notice('No se pudo acceder al micrófono: '+error.message,true);stream?.getTracks().forEach(t=>t.stop());recording=null;emit('avescopio-recording',{state:'error',message:'No se pudo acceder al micrófono: '+error.message});}finally{requestingMic=false;applyLocks();}
});
function stopRecording(discard=false){if(recording&&recording.state==='recording'){discardRecording=!!discard;recording.stop();}}
window.addEventListener('pagehide',()=>{clearTimeout(recordTimer);clearInterval(recordTicker);stream?.getTracks().forEach(t=>t.stop());worker?.terminate();});
function createWorker(){
  if(worker)return worker;
  worker=new Worker('js/inference-worker.js');
  const instance=worker;
  worker.onerror=e=>{if(worker!==instance)return;const error=new Error('El motor del navegador falló: '+e.message);if(activeJob){const job=activeJob;activeJob=null;job.reject(error);}else{notice(error.message,true);setBusy(false);emit('avescopio-analysis',{state:'error',message:error.message});}worker?.terminate();worker=null;};
  worker.onmessage=async({data})=>{
    if(worker!==instance)return;
    if(data.job_id&&(data.job_id!==(activeJob?.snapshot.id||pendingAnalysis?.id)))return;
    if(data.type==='result'&&data.engine==='custom'&&data.model_version!==CUSTOM_MODEL_VERSION)data={...data,type:'error',message:'Se cargó una versión regional anterior. Recarga la aplicación y vuelve a preparar los archivos sin conexión antes de analizar con Avescopio MX v5.'};
    if(data.type==='progress'){const progress=data.phase==='analysis'?30+data.value*.7:data.phase==='verify'?25:data.value*.2;if(activeJob)activeJob.onProgress(progress);else{$('analysis-progress').value=Math.max($('analysis-progress').value,progress);$('progress-text').textContent=data.text;$('progress-pct').textContent=Math.round($('analysis-progress').value)+'%';}}
    if(data.type==='ready'){$('engine-status').textContent='BirdNET · inferencia local';}
    if(data.type==='compatibility'){$('engine-status').textContent=data.backend==='cpu'?'Motor compatible CPU · referencia verificada':'Motor WebGL · referencia verificada';}
    if(data.type==='error'){worker?.terminate();worker=null;if(activeJob){const job=activeJob;activeJob=null;job.reject(new Error(data.message));}else{pendingAnalysis=null;notice(data.message,true);setBusy(false);emit('avescopio-analysis',{state:'error',message:data.message});}}
    if(data.type==='cancelled'){if(activeJob){const job=activeJob;activeJob=null;job.reject(new DOMException('Análisis cancelado.','AbortError'));}else{notice('Análisis cancelado.');setBusy(false);emit('avescopio-analysis',{state:'cancelled'});}}
    if(data.type==='result'){
      let output;try{output=N.normalizeRecord({...activeJob?.snapshot||pendingAnalysis,analyzed_at:new Date().toISOString(),engine:data.engine,model_version:data.model_version,runtime_backend:data.runtime_backend,reference_cosine:data.reference_cosine,windows:data.windows,segments:mergeDetections(data.detections),sample_rate:48000,window_seconds:3,hop_seconds:1.5,notes:'',reviewed:false});}catch(error){if(activeJob){const job=activeJob;activeJob=null;job.reject(error);}else{notice(error.message,true);setBusy(false);emit('avescopio-analysis',{state:'error',message:error.message});}return;}
      if(activeJob){const job=activeJob;activeJob=null;job.resolve(output);return;}
      report=output;
      renderResults();if(window.matchMedia&&window.matchMedia('(max-width: 980px)').matches)reveal(document.querySelector('.results-panel'));const saved=await saveAnalysis(output);reportNeedsRescue=!saved;pendingAnalysis=null;setBusy(false);if(saved&&file&&output.audio_sha256===audioSha256)window.AvescopioCollection?.keep(output,file,pcm);if(saved)notice(output.segments.length?'Análisis guardado automáticamente. Escucha y revisa los intervalos antes de confirmar.':'Análisis sin detecciones guardado. Esto no demuestra ausencia de aves.');$('engine-status').textContent=data.runtime_backend==='cpu'?'Motor compatible CPU · referencia verificada':'Motor WebGL · referencia verificada';emit('avescopio-analysis',{state:'done',saved});
    }
  };return worker;
}
async function runLocalSotaRequest(audioBlob,filename,snapshot,engine,geo,{signal,onProgress=()=>{}}={}){
  onProgress(20);
  const apiMode=engine.startsWith('global_v11')?'global_v11':engine;
  const sens=engine==='global_v11_cientifico'?'cientifico':engine==='global_v11_excursionista'?'excursionista':'investigador';
  const q=new URLSearchParams({mode:apiMode,sensitivity:sens,threshold:String(snapshot.threshold),filename:filename||'audio.wav'});
  if(geo&&Number.isFinite(geo.lat)&&Number.isFinite(geo.lon)){q.set('lat',String(geo.lat));q.set('lon',String(geo.lon));q.set('week',String(geo.week??-1));}
  const res=await fetch('/api/sota/analyze?'+q.toString(),{method:'POST',body:audioBlob,signal});
  onProgress(85);
  const data=await res.json().catch(()=>({error:'Respuesta no válida del motor SOTA local.'}));
  if(!res.ok)throw new Error(data.error||'El motor SOTA local falló.');
  onProgress(100);
  const segs=(data.detections||[]).map(d=>({...d,id:crypto.randomUUID(),start:Math.max(0,Math.min(snapshot.duration,d.start)),end:Math.max(0,Math.min(snapshot.duration,d.end))})).filter(d=>d.end>d.start);
  return N.normalizeRecord({...snapshot,analyzed_at:new Date().toISOString(),engine,model_version:data.model_version,runtime_backend:data.runtime_backend,windows:data.windows,segments:segs,sample_rate:32000,window_seconds:5,hop_seconds:1.5,notes:'',reviewed:false});
}
let sotaAbort=null;
$('analyze-btn').addEventListener('click',async()=>{if(!pcm||mediaLocked())return;if(reportNeedsRescue){notice('Exporta el JSON del resultado sin guardar antes de analizar de nuevo.',true);return;}const engine=$('model-select').value,geo=geoFilterPayload();try{pendingAnalysis=analysisSnapshot({duration:pcm.length/48000,sha256:audioSha256,quality:signalQuality},file,contextMetadata(),exampleInfo);setBusy(true);$('analysis-progress').value=0;$('progress-pct').textContent='0%';if(isLocalSotaEngine(engine)){$('progress-text').textContent='Analizando en el motor SOTA v9 local (Perch 2.0 + BirdNET+ V3.0)…';notice('Ejecutando Avescopio SOTA v9 localmente en tu equipo…');sotaAbort=new AbortController();const blob=file||new Blob([A.wavClip(pcm,0,pcm.length/48000)],{type:'audio/wav'});const output=await runLocalSotaRequest(blob,file?.name||'audio.wav',pendingAnalysis,engine,geo,{signal:sotaAbort.signal,onProgress:v=>{$('analysis-progress').value=v;$('progress-pct').textContent=Math.round(v)+'%';}});sotaAbort=null;report=output;renderResults();if(window.matchMedia&&window.matchMedia('(max-width: 980px)').matches)reveal(document.querySelector('.results-panel'));const saved=await saveAnalysis(output);reportNeedsRescue=!saved;pendingAnalysis=null;setBusy(false);if(saved&&file&&output.audio_sha256===audioSha256)window.AvescopioCollection?.keep(output,file,pcm);if(saved)notice(output.segments.length?'Análisis SOTA guardado automáticamente. Escucha y revisa los intervalos antes de confirmar.':'Análisis SOTA sin detecciones guardado. Esto no demuestra ausencia de aves.');$('engine-status').textContent=`SOTA v9 · ${output.runtime_backend}`;emit('avescopio-analysis',{state:'done',saved});return;}$('progress-text').textContent='Preparando el modelo…';notice('La primera carga descarga el motor y el modelo. El audio se analiza aquí.');const copy=pcm.slice();createWorker().postMessage({type:'analyze',job_id:pendingAnalysis.id,buffer:copy.buffer,engine,threshold:pendingAnalysis.threshold,geo},[copy.buffer]);}catch(error){sotaAbort=null;pendingAnalysis=null;worker?.terminate();worker=null;setBusy(false);if(error.name==='AbortError'){notice('Análisis cancelado. Puedes volver a comenzar.');emit('avescopio-analysis',{state:'cancelled'});return;}notice(error.message,true);emit('avescopio-analysis',{state:'error',message:error.message});}});
$('cancel-btn').addEventListener('click',()=>{sotaAbort?.abort();sotaAbort=null;worker?.terminate();worker=null;pendingAnalysis=null;setBusy(false);notice('Análisis cancelado. Puedes volver a comenzar.');emit('avescopio-analysis',{state:'cancelled'});});
function runQueuedAnalysis(samples,snapshot,engine,{signal,onProgress=()=>{},geo=null,sourceFile=null}={}){
  if(isLocalSotaEngine(engine)){
    const blob=sourceFile||new Blob([A.wavClip(samples,0,samples.length/48000)],{type:'audio/wav'});
    return runLocalSotaRequest(blob,sourceFile?.name||snapshot.file,snapshot,engine,geo,{signal,onProgress});
  }
  if(activeJob)return Promise.reject(new Error('Ya hay un archivo en análisis.'));
  return new Promise((resolve,reject)=>{
    const cleanup=()=>signal?.removeEventListener('abort',abort);
    const abort=()=>{if(activeJob?.snapshot.id!==snapshot.id)return;activeJob=null;worker?.terminate();worker=null;cleanup();reject(new DOMException('Archivo cancelado.','AbortError'));};
    activeJob={snapshot,onProgress,resolve:value=>{cleanup();resolve(value)},reject:error=>{cleanup();reject(error)}};
    signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted){abort();return;}
    try{createWorker().postMessage({type:'analyze',job_id:snapshot.id,buffer:samples.buffer,engine,threshold:snapshot.threshold,geo},[samples.buffer]);}catch(error){activeJob=null;cleanup();reject(error);}
  });
}
window.addEventListener('beforeunload',event=>{if(mediaLocked()||pendingWrites||reportNeedsRescue||editsNeedRescue){event.preventDefault();event.returnValue='';}});
function mergeDetections(raw){
  const groups=new Map();for(const d of raw){if(!groups.has(d.scientific))groups.set(d.scientific,[]);groups.get(d.scientific).push(d)}
  const result=[];for(const group of groups.values()){group.sort((a,b)=>a.start-b.start);let current=null;for(const detection of group){if(current&&detection.start<=current.end+.001){current.end=Math.max(current.end,detection.end);current.score=Math.max(current.score,detection.score);current.window_count++;}else{current={...detection,id:crypto.randomUUID(),window_count:1};result.push(current)}}}return result.sort((a,b)=>b.score-a.score);
}
function element(tag,className,text){const e=document.createElement(tag);if(className)e.className=className;if(text!==undefined)e.textContent=text;return e;}
const REVIEW_OPTIONS=[['pending','Por revisar'],['confirmed','Confirmada'],['rejected','Descartada'],['uncertain','No concluyente']];
function reveal(target,block='start'){if(target&&typeof target.scrollIntoView==='function')target.scrollIntoView({behavior:'smooth',block});}
function reviewCounts(segments){const counts={pending:0,confirmed:0,rejected:0,uncertain:0};for(const s of segments)counts[s.status in counts?s.status:'pending']++;return counts;}
function fillReviewBar(bar,segments){bar.replaceChildren();const counts=reviewCounts(segments),total=segments.length||1;for(const [key,cls] of [['confirmed','c'],['uncertain','u'],['rejected','r']]){if(!counts[key])continue;const part=element('i',cls);part.style.width=`${counts[key]/total*100}%`;bar.append(part);}return counts;}
function xenoCantoLink(scientific){const link=element('a','','Comparar en Xeno-canto ↗');link.href='https://xeno-canto.org/explore?query='+encodeURIComponent(scientific);link.target='_blank';link.rel='noopener noreferrer';link.title='Escuchar grabaciones de referencia de esta especie';return link;}
function refreshReviewSummary(){
  if(!report)return;const total=report.segments.length,counts=fillReviewBar($('review-bar'),report.segments),reviewed=total-counts.pending;
  $('review-text').textContent=total?`${reviewed} de ${total} ${total===1?'intervalo revisado':'intervalos revisados'} · ${counts.confirmed} ${counts.confirmed===1?'confirmado':'confirmados'}`:'Sin intervalos que revisar.';
  $('next-pending').hidden=!counts.pending;
  const tag=document.querySelector('.review-tag');tag.textContent=!total?'SIN DETECCIONES':report.reviewed?'REVISADA':'POR REVISAR';tag.classList.toggle('done',total>0&&!!report.reviewed);
  const status=new Map(report.segments.map(s=>[s.id,s.status]));for(const lane of $('timeline').querySelectorAll('.lane-seg'))if(status.has(lane.dataset.segmentId))lane.dataset.status=status.get(lane.dataset.segmentId);
}
function setActiveSegment(id){activeSegmentId=id;for(const item of document.querySelectorAll('#result-list .segment-row,#timeline .lane-seg'))item.classList.toggle('active',!!id&&item.dataset.segmentId===id);}
function renderTimeline(lanes){
  const timeline=$('timeline');timeline.replaceChildren();const total=report?.duration||(pcm?pcm.length/48000:0);
  if(!lanes.length||!total||!pcm){timeline.hidden=true;return;}
  const visible=lanes.slice(0,12);
  for(const lane of visible){
    const row=element('div','lane'),name=element('div','lane-name'),track=element('div','lane-track');row.style.setProperty('--sp',lane.color);
    name.append(element('i'),element('span','',lane.first.common),element('small','',`${lane.segments.length}×`));
    for(const segment of lane.segments){const bar=element('button','lane-seg');bar.type='button';bar.dataset.segmentId=segment.id;bar.dataset.status=segment.status;bar.style.left=`${Math.max(0,segment.start/total*100)}%`;bar.style.width=`${Math.max(.4,(segment.end-segment.start)/total*100)}%`;bar.title=`${lane.first.common} · ${fmt(segment.start)}–${fmt(segment.end)} · puntaje ${segment.score.toFixed(2)}`;bar.setAttribute('aria-label',`Escuchar ${lane.first.common}, ${fmt(segment.start)} a ${fmt(segment.end)}`);bar.addEventListener('click',()=>{playInterval(segment.start,segment.end,segment.id);reveal([...$('result-list').querySelectorAll('.segment-row')].find(r=>r.dataset.segmentId===segment.id),'nearest');});track.append(bar);}
    row.append(name,track);timeline.append(row);
  }
  if(lanes.length>visible.length)timeline.append(element('p','timeline-more',`${lanes.length-visible.length} especies o sonidos más en la lista de resultados.`));
  timeline.hidden=false;
}
function renderResults(){
  const groups=new Map();for(const segment of report.segments){if(!groups.has(segment.scientific))groups.set(segment.scientific,[]);groups.get(segment.scientific).push(segment)}
  const birdCount=[...groups.keys()].filter(s=>N.labelKind(s)==='bird').length,soundCount=groups.size-birdCount;
  $('results-empty').hidden=true;$('results-content').hidden=false;$('result-count').textContent=`${birdCount} ${birdCount===1?'especie':'especies'}${soundCount?' · '+soundCount+' sonidos adicionales':''}`;$('summary-species').textContent=birdCount;$('summary-label').textContent=birdCount===1?'especie candidata':'especies candidatas';$('summary-duration').textContent=`${fmt(report.duration)} de audio · ${report.windows} ${report.windows===1?'ventana':'ventanas'} · umbral ${Number(report.threshold).toFixed(2)}${soundCount?' · '+soundCount+' sonidos adicionales':''}`;
  $('result-list').replaceChildren();$('result-list').style.setProperty('--threshold',String(report.threshold));
  const lanes=[];let index=0;const known=window.AvescopioCollection?.knownSpecies(report.id);
  for(const segments of groups.values()){
    const first=segments[0],color=window.AvescopioVisor.color(index++),best=Math.max(...segments.map(s=>s.score)),kind=N.labelKind(first.scientific),seconds=segments.reduce((sum,s)=>sum+(s.end-s.start),0);
    const card=element('article','species-result'),header=element('div','species-heading'),title=element('h3','',first.common),score=element('div','species-score',best.toFixed(2));card.dataset.kind=kind;card.style.setProperty('--sp',color);
    title.append(element('em','',first.scientific));score.append(element('small','','máximo'));if(kind==='bird'&&known&&!known.has(first.scientific))title.prepend(element('span','new-badge','Nueva en tu colección'));header.append(element('span','swatch'),title,score);card.append(header);
    const bar=element('div','score-bar'),fill=element('i');fill.style.width=`${best*100}%`;bar.title=`Puntaje máximo ${best.toFixed(3)} · la marca indica el umbral ${Number(report.threshold).toFixed(2)}`;bar.append(fill,element('b'));card.append(bar);
    const meta=element('div','species-meta');meta.append(element('span','',`${segments.length} ${segments.length===1?'intervalo':'intervalos'} · ${seconds.toFixed(1)} s`));if(kind==='bird')meta.append(xenoCantoLink(first.scientific));card.append(meta);
    if(kind==='sound')card.append(element('p','hint','Sonido adicional del modelo. No cuenta como especie de ave.'));
    const ordered=[...segments].sort((a,b)=>a.start-b.start);
    for(const segment of ordered){
      const row=element('div','segment-row'),button=element('button','play-segment',`▷ ${fmt(segment.start)}–${fmt(segment.end)}`);row.dataset.segmentId=segment.id;row.dataset.status=segment.status;button.title=`Escuchar el intervalo · puntaje ${segment.score.toFixed(3)}`;button.addEventListener('click',()=>playInterval(segment.start,segment.end,segment.id));
      const select=element('select');select.setAttribute('aria-label',`Revisión de ${first.common}, ${fmt(segment.start)}`);REVIEW_OPTIONS.forEach(([value,text])=>{const opt=element('option','',text);opt.value=value;select.append(opt)});select.value=segment.status;select.addEventListener('change',()=>{segment.status=select.value;segment.reviewed_at=new Date().toISOString();row.dataset.status=select.value;report.reviewed=report.segments.every(s=>s.status!=='pending');refreshReviewSummary();persistUpdatedReport({...segment});});
      const clip=element('button','text-btn','WAV ↓');clip.title='Exportar el fragmento';clip.addEventListener('click',()=>{try{if(!pcm||audioSha256!==report.audio_sha256)throw new Error('Carga el audio original para exportar el fragmento.');download(A.wavClip(pcm,segment.start,segment.end),A.clipName(report.file,segment.scientific,segment.start,segment.end),'audio/wav');}catch(e){notice(e.message,true)}});row.append(button,select,clip);card.append(row);
    }
    lanes.push({first,color,segments:ordered});$('result-list').append(card);
  }
  if(!groups.size)$('result-list').append(element('p','hint','No hubo candidatos por encima del umbral. La salida se conserva como esfuerzo de muestreo; no demuestra ausencia de aves.'));
  renderTimeline(lanes);refreshReviewSummary();setActiveSegment(activeSegmentId);
}
$('next-pending').addEventListener('click',()=>{
  if(!report)return;const rows=[...$('result-list').querySelectorAll('.segment-row')],current=rows.findIndex(r=>r.dataset.segmentId===activeSegmentId);
  let row=null;for(let step=1;step<=rows.length;step++){const candidate=rows[(Math.max(current,-1)+step)%rows.length];if(candidate.dataset.status==='pending'){row=candidate;break;}}
  const segment=row&&report.segments.find(s=>s.id===row.dataset.segmentId);if(!segment)return;
  playInterval(segment.start,segment.end,segment.id);reveal(row,'nearest');row.querySelector('select')?.focus({preventScroll:true});
});
let stopAt=null;
function playInterval(start,end,segmentId=null){const player=$('audio-player');$('notebook-player').pause();player.currentTime=start;stopAt=end;player.play().catch(error=>notice(error.message,true));if(pcm){const total=pcm.length/48000,pad=Math.min(1.5,Math.max(.5,(end-start)*.3));view={start:Math.max(0,start-pad),end:Math.min(total,end+pad)};band={start,end};renderVisor();$('spectrogram-label').textContent=`FRAGMENTO ${fmt(start)}–${fmt(end)}`;$('spectrum-reset').hidden=false;}setActiveSegment(segmentId);}
$('spectrum-reset').addEventListener('click',()=>{if(pcm){stopAt=null;view={start:0,end:pcm.length/48000};renderVisor();$('spectrogram-label').textContent='ESPECTROGRAMA · AUDIO COMPLETO';$('spectrum-reset').hidden=true;}});
$('audio-player').addEventListener('timeupdate',()=>{if(stopAt!==null&&$('audio-player').currentTime>=stopAt){$('audio-player').pause();stopAt=null}updatePlayhead();});
$('audio-player').addEventListener('play',()=>$('notebook-player').pause());$('notebook-player').addEventListener('play',()=>$('audio-player').pause());
function notebookMessage(text,error=false){$('notebook-message').textContent=text;$('notebook-message').classList.toggle('error',error)}
async function commitNotebook(change){
  pendingWrites++;
  try{const result=await notebookStore.transact(change);notebook=result.records;storageBlocked=false;recoveryRaw=null;$('notebook-count').textContent=notebook.length;refreshProjectOptions();renderProjectSummary();document.dispatchEvent(new Event('avescopio-records'));return result;}
  catch(e){const text='No se pudo guardar. Los datos anteriores se conservan. Exporta el JSON del análisis antes de cerrar. '+e.message;notice(text,true);notebookMessage(text,true);return null;}
  finally{pendingWrites--;}
}
async function saveAnalysis(value){return !!await commitNotebook(records=>{if(!records.some(r=>r.id===value.id))records.unshift(structuredClone(value));});}
async function saveReport(){if(!report)return false;const id=report.id,saved=failedEdits.has(id)?!!await updateNotebookEntry(id,()=>{},report):await saveAnalysis(report);if(report?.id===id)reportNeedsRescue=!saved;return saved;}
async function persistUpdatedReport(segment){const snapshot=structuredClone(report),saved=await updateNotebookEntry(snapshot.id,entry=>{const target=entry.segments.find(s=>s.id===segment.id);if(!target)throw new Error('El intervalo cambió en otra pestaña. Actualiza la vista.');target.status=segment.status;target.reviewed_at=segment.reviewed_at;},snapshot);if(report?.id===snapshot.id)reportNeedsRescue=!saved;}
$('save-btn').addEventListener('click',async()=>{if(await saveReport())notice('Salida guardada en este navegador.');});
function reviewSelect(value,label,onChange){const select=element('select');select.setAttribute('aria-label',label);[['pending','Por revisar'],['confirmed','Confirmada'],['rejected','Descartada'],['uncertain','No concluyente']].forEach(([v,text])=>{const option=element('option','',text);option.value=v;select.append(option)});select.value=value;select.addEventListener('change',()=>onChange(select.value));return select;}
async function updateNotebookEntry(id,update,fallback=null){const editedAt=new Date().toISOString(),operation=entry=>{update(entry);entry.updated_at=editedAt;},operations=[...(failedEdits.get(id)||[]),operation];failedEdits.set(id,operations);const result=await commitNotebook(records=>{let entry=records.find(r=>r.id===id);if(!entry&&fallback){entry=structuredClone(fallback);records.unshift(entry);}if(!entry)throw new Error('El registro ya no está disponible.');for(const apply of operations)apply(entry);});if(!result){editsNeedRescue=true;notebookMessage('Edición conservada en esta sesión. Respaldar todo JSON incluye los cambios que no se pudieron guardar.',true);return null;}const remaining=(failedEdits.get(id)||[]).filter(apply=>!operations.includes(apply));if(remaining.length)failedEdits.set(id,remaining);else failedEdits.delete(id);editsNeedRescue=failedEdits.size>0;const entry=notebook.find(r=>r.id===id);if(report?.id===id){report=structuredClone(entry);renderResults();}notebookMessage('Cambios guardados en este navegador.');return entry;}
function withFailedEdits(records){return records.map(record=>{const operations=failedEdits.get(record.id);if(!operations)return record;const result=structuredClone(record);for(const apply of operations)apply(result);return N.normalizeRecord(result);});}
function refreshProjectOptions(){const selected=$('notebook-project').value,projects=[...new Set(notebook.map(r=>r.project||'').filter(Boolean))].sort((a,b)=>a.localeCompare(b,'es'));$('project-options').replaceChildren();$('notebook-project').replaceChildren(new Option('Todos los proyectos',''),new Option('Sin proyecto','__unassigned'));for(const project of projects){$('project-options').append(new Option(project,project));$('notebook-project').append(new Option(project,'project:'+project));}if([...$('notebook-project').options].some(o=>o.value===selected))$('notebook-project').value=selected;}
function inSelectedProject(entry){const selected=$('notebook-project').value;if(!selected)return true;if(selected==='__unassigned')return !entry.project;return entry.project===selected.slice(8);}
function renderProjectSummary(){const records=visibleEntries(),stats=N.projectStats(records),unknown=records.filter(r=>!r.audio_sha256).length;$('project-summary').replaceChildren();for(const [value,label] of [[stats.unique_audio,unknown?'archivos estimados en la vista':'audios únicos en la vista'],[(stats.unique_duration/60).toFixed(1),unknown?'minutos estimados de audio':'minutos de audio único'],[stats.confirmed_taxa,'taxones confirmados'],[stats.analyses,'análisis en la vista']]){const card=element('div','campaign-stat');card.append(element('strong','',value),element('small','',label));$('project-summary').append(card);}$('notebook-summary').textContent=`${records.length} de ${notebook.filter(inSelectedProject).length} registros · ${stats.confirmed_segments} intervalos confirmados en la vista${unknown?` · ${unknown} registros sin huella: no es posible deduplicar todo el esfuerzo.`:''}`;}
function folded(text){return String(text||'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();}
function visibleEntries(){
  const query=folded($('notebook-search').value),filter=$('notebook-filter').value;
  return withFailedEdits(notebook).filter(entry=>{
    if(!inSelectedProject(entry))return false;
    const content=[entry.project,entry.observer,entry.file,entry.site,entry.notes,...entry.segments.flatMap(s=>[s.common,s.scientific,s.reviewed_common,s.reviewed_scientific,s.reviewer])].join(' ');
    if(query&&!folded(content).includes(query))return false;
    return filter==='all'||filter==='empty'&&!entry.segments.length||filter==='pending'&&entry.segments.some(s=>s.status==='pending')||filter==='reviewed'&&entry.reviewed||filter==='confirmed'&&entry.segments.some(s=>s.status==='confirmed');
  });
}
function renderNotebook(){
  $('notebook-more').hidden=true;
  const open=new Set([...$('notebook-list').querySelectorAll('article[data-record-id] > details[open]')].map(d=>d.parentElement.dataset.recordId));
  const entries=visibleEntries();renderProjectSummary();
  let lastDay=null;$('notebook-list').replaceChildren();if(!entries.length){$('notebook-list').append(element('p','hint',notebook.length?'No hay registros que coincidan con los filtros.':'Cada vez que escuchas o subes un audio se guarda aquí una salida. También puedes restaurar un respaldo JSON.'));return;}
  for(const entry of entries.slice(0,notebookLimit)){
    const card=element('article','notebook-entry'),header=element('div','notebook-entry-heading'),tag=element('span','phase-state',entry.segments.length?(entry.reviewed?'REVISIÓN TERMINADA':'POR REVISAR'):'SIN DETECCIONES');tag.dataset.state=entry.segments.length?(entry.reviewed?'done':'pending'):'empty';card.dataset.recordId=entry.id;const when=entry.observation_time||(entry.analyzed_at?new Date(entry.analyzed_at).toTimeString().slice(0,5):''),title=element('div','entry-title');title.append(element('span','entry-time',when||'—'),element('h2','',entry.site||'Sitio sin especificar'));header.append(title,tag);
    const chips=element('ul','entry-meta');for(const [text,mono] of [[entry.project||'Sin proyecto'],[entry.observation_date||'Fecha sin especificar'],[entry.file],[fmt(entry.duration),true],[entry.model_version,true]]){chips.append(element('li',mono?'mono':'',text));}card.append(header,chips);
    if(entry.segments.length){const bar=element('div','entry-bar');bar.setAttribute('aria-hidden','true');fillReviewBar(bar,entry.segments);card.append(bar);}
    const names=[...new Set(entry.segments.map(s=>s.scientific))],candidateCount=names.filter(s=>N.labelKind(s)==='bird').length,soundCount=names.length-candidateCount;
    const detail=element('details'),summary=element('summary','',`${candidateCount} ${candidateCount===1?'especie candidata':'especies candidatas'}${soundCount?' · '+soundCount+' sonidos adicionales':''} · Revisar intervalos y notas`);detail.open=open.has(entry.id);detail.append(summary);
    if(entry.observer||entry.observation_time)detail.append(element('p','hint',[entry.observer?'Investigador: '+entry.observer:'',entry.observation_time?'Hora local: '+entry.observation_time+(entry.time_zone?' · '+entry.time_zone:''):''].filter(Boolean).join(' · ')));
    let filled=false;const fill=()=>{if(filled)return;filled=true;
    const segmentList=element('div'),moreSegments=element('button','text-btn');detail.append(segmentList,moreSegments);let shown=0;
    const fillSegments=limit=>{for(const s of entry.segments.slice(shown,limit)){
      const row=element('div','notebook-segment'),info=element('div');info.append(element('strong','',s.common),element('em','',s.scientific),element('small','',`${fmt(s.start)}–${fmt(s.end)} · Puntaje ${s.score.toFixed(3)}`));
      if(N.labelKind(s.scientific)==='sound')info.append(element('small','','Sonido adicional; no es una especie de ave.'));
      row.append(info,reviewSelect(s.status,`Revisión guardada de ${s.common}, ${fmt(s.start)}`,async value=>{const updated=await updateNotebookEntry(entry.id,r=>{const segment=r.segments.find(x=>x.id===s.id);segment.status=value;segment.reviewed_at=new Date().toISOString()});if(updated)renderNotebook();}));segmentList.append(row);appendEvidenceAndCorrections(entry,s,segmentList);
    }shown=Math.min(limit,entry.segments.length);reviewLimits.set(entry.id,shown);moreSegments.hidden=shown>=entry.segments.length;moreSegments.textContent=`Mostrar siguientes ${Math.min(50,entry.segments.length-shown)} intervalos`;};fillSegments(reviewLimits.get(entry.id)||50);moreSegments.addEventListener('click',()=>fillSegments(shown+50));
    if(!entry.segments.length)detail.append(element('p','hint','Análisis sin detecciones sobre el umbral. Conserva el esfuerzo de muestreo; este resultado no demuestra ausencia de aves.'));
    appendRecordLink(entry,detail);
    const noteLabel=element('label','notes-label','Notas de campo'),notes=element('textarea');notes.rows=3;notes.maxLength=5000;notes.value=entry.notes;notes.placeholder='Hábitat, condiciones, dudas o criterios de revisión…';notes.setAttribute('aria-label',`Notas de ${entry.site||entry.file}`);notes.addEventListener('input',()=>{const value=notes.value;updateNotebookEntry(entry.id,r=>{r.notes=value});});noteLabel.append(notes);detail.append(noteLabel);
    const trace=element('p','trace');trace.textContent=entry.audio_sha256?`SHA-256 del audio original: ${entry.audio_sha256}`:'Registro anterior: no tiene huella del audio. Conserva el archivo original.';detail.append(trace,element('p','hint',`Motor ${entry.engine}${entry.runtime_backend?' · cálculo '+entry.runtime_backend:''} · umbral ${entry.threshold.toFixed(2)} · ventanas ${entry.window_seconds} s · salto ${entry.hop_seconds} s · aplicación ${entry.app_version}`));
    };if(detail.open)fill();detail.addEventListener('toggle',()=>{if(detail.open)fill();});
    const exportButton=element('button','text-btn','Exportar este registro JSON ↓');exportButton.addEventListener('click',async()=>{await notebookStore.tail;const current=withFailedEdits(notebook).find(r=>r.id===entry.id)||entry;download(JSON.stringify(current,null,2),`avescopio-${entry.id}.json`,'application/json');});card.append(detail,exportButton);
    const collection=window.AvescopioCollection;if(collection){const day=collection.dayLabel(entry);if(day!==lastDay){$('notebook-list').append(element('h3','day-head',day));lastDay=day;}try{collection.decorateEntry(card,entry);}catch{}}
    $('notebook-list').append(card);
  }
  $('notebook-more').hidden=entries.length<=notebookLimit;$('notebook-more').textContent=`Mostrar siguientes ${Math.min(25,entries.length-notebookLimit)} registros`;
}
$('notebook-more').addEventListener('click',()=>{notebookLimit+=25;renderNotebook();});
for(const [id,event] of [['notebook-search','input'],['notebook-filter','change'],['notebook-project','change']])$(id).addEventListener(event,()=>{notebookLimit=25;renderNotebook();});
$('notebook-refresh').addEventListener('click',()=>{try{notebook=notebookStore.read();refreshProjectOptions();renderNotebook();notebookMessage('Vista actualizada con los datos guardados.');}catch(error){notebookMessage(error.message,true);}});
window.addEventListener('storage',event=>{if(event.key!==STORAGE)return;try{notebook=notebookStore.read();$('notebook-count').textContent=notebook.length;refreshProjectOptions();renderProjectSummary();notebookMessage('Hay cambios de otra pestaña. Actualiza la vista para verlos; tus ediciones se guardan sobre la versión más reciente.');}catch(error){notebookMessage('No se pudieron leer los cambios de otra pestaña. Los datos no se reemplazaron. '+error.message,true);}});
$('import-notebook').addEventListener('change',async event=>{
  const input=event.target,backup=input.files[0];if(!backup)return;
  try{if(backup.size>10*1024*1024)throw new Error('El respaldo excede 10 MB.');const incoming=N.parseBackup(await backup.text()),saved=await commitNotebook(records=>{const result=N.mergeRecords(records,incoming,()=>crypto.randomUUID());records.splice(0,records.length,...result.records);return result;});if(!saved)return;const result=saved.value;renderNotebook();notebookMessage(`Restauración terminada: ${result.added} añadidos, ${result.duplicates} duplicados omitidos, ${result.conflicts} conflictos conservados como copias. Los registros existentes se mantienen.`);}catch(e){notebookMessage('No se importó ningún registro. '+e.message,true);}finally{input.value='';}
});
function download(text,name,type){const a=document.createElement('a'),url=URL.createObjectURL(new Blob([text],{type}));a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function csvCell(value){return N.csvCell(value)}
$('export-btn').addEventListener('click',()=>{if(report)download(N.csv([report]),`avescopio-${report.id}.csv`,'text/csv;charset=utf-8');});
$('json-btn').addEventListener('click',()=>{if(report){download(JSON.stringify(report,null,2),`avescopio-${report.id}.json`,'application/json');reportNeedsRescue=false;}});
$('export-notebook').addEventListener('click',async()=>{await notebookStore.tail;try{notebook=notebookStore.read();download(JSON.stringify({schema_version:2,app_version:APP_VERSION,exported_at:new Date().toISOString(),records:withFailedEdits(notebook)}),'avescopio-bitacora.json','application/json');editsNeedRescue=false;}catch(error){if(failedEdits.size&&notebook.length){try{download(JSON.stringify({schema_version:2,app_version:APP_VERSION,recovery_source:'session_snapshot',exported_at:new Date().toISOString(),records:withFailedEdits(notebook)}),'avescopio-recuperacion-sesion.json','application/json');editsNeedRescue=false;notebookMessage('Se exportó la copia de esta sesión con las ediciones pendientes. El almacenamiento no pudo leerse; puede haber cambios de otras pestañas que esta copia no incluya.',true);}catch(rescueError){notebookMessage('No se pudo generar la recuperación: '+rescueError.message,true);}}else if(recoveryRaw)download(recoveryRaw,'avescopio-recuperacion-original.json','application/json');else notebookMessage('No se pudieron leer las salidas: '+error.message,true);}});
$('export-notebook-csv').addEventListener('click',async()=>{await notebookStore.tail;try{notebook=notebookStore.read();download(N.csv(visibleEntries()),'avescopio-vista.csv','text/csv;charset=utf-8');}catch(error){notebookMessage('No se pudieron leer las salidas para exportar: '+error.message,true);}});
$('notebook-count').textContent=notebook.length;
$('concurrency-note').hidden=!!notebookStore.locks?.request;
if(storageBlocked)notebookMessage('No se pudieron leer las salidas guardadas. Respaldar todo JSON rescata el contenido original si está disponible. No se reemplazará con una bitácora vacía.',true);
let view=null,band=null,activeSegmentId=null,playheadFrame=0,resizeTimer=null;
function renderVisor(){
  if(!pcm||!view)return;try{window.AvescopioVisor.render($('spectrogram'),pcm,view);}catch(error){console.warn('Espectrograma',error);}
  const axis=$('time-axis'),span=Math.max(1e-3,view.end-view.start),{step,values}=window.AvescopioVisor.ticks(view.start,view.end,window.innerWidth<560?4:7);axis.replaceChildren();
  for(const t of values){const position=(t-view.start)/span,label=element('span',position<.04?'first':position>.96?'last':'',window.AvescopioVisor.label(t,step));label.style.left=`${position*100}%`;axis.append(label);}
  updateBand();updatePlayhead();
}
function updateBand(){const box=$('visor-band');if(!band||!view){box.hidden=true;return;}const span=view.end-view.start,a=Math.max(0,(band.start-view.start)/span),b=Math.min(1,(band.end-view.start)/span);box.hidden=b<=0||a>=1;box.style.left=`${a*100}%`;box.style.width=`${Math.max(0,b-a)*100}%`;}
function updatePlayhead(){const head=$('playhead'),player=$('audio-player');if(!view||!pcm||!player.getAttribute('src')){head.hidden=true;return;}const position=(player.currentTime-view.start)/(view.end-view.start);head.hidden=!(position>=0&&position<=1)||(player.paused&&!player.currentTime);head.style.left=`${position*100}%`;}
function playheadLoop(){updatePlayhead();playheadFrame=$('audio-player').paused?0:requestAnimationFrame(playheadLoop);}
function ensureVisorSize(){const canvas=$('spectrogram');if(!pcm||!view||!canvas.clientWidth)return;const expected=Math.max(240,Math.min(2400,Math.round(canvas.clientWidth*Math.min(2,window.devicePixelRatio||1))));if(canvas.width!==expected)renderVisor();}
$('audio-player').addEventListener('play',()=>{if(!playheadFrame&&typeof requestAnimationFrame==='function')playheadFrame=requestAnimationFrame(playheadLoop);});
$('audio-player').addEventListener('seeked',updatePlayhead);
$('spectrogram').addEventListener('click',event=>{if(!pcm||!view)return;const rect=$('spectrogram').getBoundingClientRect();if(!rect.width)return;const player=$('audio-player'),t=view.start+(event.clientX-rect.left)/rect.width*(view.end-view.start);$('notebook-player').pause();stopAt=null;player.currentTime=Math.max(0,Math.min(pcm.length/48000,t));player.play().catch(error=>notice(error.message,true));});
window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(!$('analysis-view').hidden&&!$('audio-details').hidden)ensureVisorSize();},180);});
async function loadTrainingReport(){
  try{
    const response=await fetch('models/custom/report.json');if(!response.ok)return;trainingReport=await response.json();
    const status=$('training-status');if(trainingReport.model_version!==CUSTOM_MODEL_VERSION){status.replaceChildren(element('p','report-stale','El informe guardado corresponde a una versión anterior. Recarga la aplicación y vuelve a preparar los archivos sin conexión para consultar la evidencia de Avescopio MX v5.'));$('species-table').replaceChildren();return;}
    const current=trainingReport.confirmation||trainingReport.test,ext=trainingReport.external_field_18h,mex=trainingReport.mexico_field_wabad,fc=trainingReport.field_confirmation,percent=value=>(value*100).toFixed(1)+'%';status.replaceChildren();
    const metrics=element('div','metrics');
    const items=ext
      ?[['Externo 18.2 h · F1',ext.v5.f1.toFixed(3)],['Con filtro geo · Prec.',percent(ext.v5_geo.precision)],['Focal · Exactitud',percent(current.accuracy)]]
      :fc?[['Campo · Precisión',percent(fc.v5.precision)],['Campo · F1',fc.v5.f1.toFixed(3)],['Focal · Exactitud',percent(current.accuracy)]]
      :[['Audios de confirmación',trainingReport.confirmation_n],['F1 macro',current.macro_f1.toFixed(3)],['Exactitud',percent(current.accuracy)]];
    for(const [label,value] of items){const metric=element('div','metric');metric.append(element('strong','',value),element('small','',label));metrics.append(metric)}
    status.append(metrics);
    if(ext){
      status.append(element('p','',`Banco externo independiente (0% Cornell, ${ext.v5.hours} h en 11 sitios WABAD + Powdermill AudioMoth): MX v5 F1 ${ext.v5.f1.toFixed(3)} / mAP ${ext.v5.mean_ap_window.toFixed(3)} (${percent(ext.v5.precision)} prec.) y con filtro geográfico ${percent(ext.v5_geo.precision)} prec., ${ext.v5_geo.false_per_hour.toFixed(2)} falsas/h, F1 ${ext.v5_geo.f1.toFixed(3)} frente a BirdNET 2.4 (${percent(ext.birdnet.precision)}, F1 ${ext.birdnet.f1.toFixed(3)}, mAP ${ext.birdnet.mean_ap_window.toFixed(3)}).`));
    }
    if(mex){
      status.append(element('p','',`México real WABAD (${mex.v5.hours} h en Veracruz, Yucatán y Durango): MX v5 ${percent(mex.v5.precision)} prec., F1 ${mex.v5.f1.toFixed(3)} (${percent(mex.v5_geo.precision)} con filtro geo) frente a BirdNET 2.4 (${percent(mex.birdnet.precision)}, F1 ${mex.birdnet.f1.toFixed(3)}) y MX v3 (${percent(mex.v3.precision)}, ${mex.v3.false_per_hour.toFixed(0)} falsas/h).`));
    }
    status.append(element('p','',`Confirmación focal (${trainingReport.confirmation_n} audios): v3 ${percent(trainingReport.baseline.accuracy)} → v5 ${percent(current.accuracy)} (F1 macro ${current.macro_f1.toFixed(3)}). En ${trainingReport.mexico_n} audios con coordenadas mexicanas: ${percent(trainingReport.baseline_mexico.accuracy)} → ${percent(trainingReport.mexico.accuracy)}.`));
    status.append(element('p','hint','Entrenado con múltiples micrófonos (focal + Cornell + WABAD + mezclas sintéticas) y Etapa 2 temporal + supresión de confusores. BirdNET global sigue como motor predeterminado.'));
    const protocol=element('a','','Protocolo v5 y criterios ↗');protocol.href='models/custom/PROTOCOLO-v5.md';protocol.target='_blank';protocol.rel='noopener';status.append(protocol);
    const f1Cell=(value,className)=>{const cell=element('td'),box=element('div','f1 '+className),track=element('i'),fill=element('b');fill.style.width=`${Math.max(0,Math.min(1,value))*100}%`;track.append(fill);box.append(track,element('span','',value.toFixed(3)));cell.append(box);return cell;};
    const wrap=element('div','panel table-wrap'),table=element('table'),thead=element('thead'),tr=element('tr');['Especie','Audios','Origen México¹','F1 v3','F1 v5'].forEach(t=>tr.append(element('th','',t)));thead.append(tr);table.append(thead);const tbody=element('tbody');for(const s of trainingReport.species){const row=element('tr'),name=element('td','',s.common);name.append(element('br'),element('em','',s.scientific));row.append(name,element('td','num',s.recordings),element('td','num',s.mexico_recordings),f1Cell(s.baseline_test_f1,'old'),f1Cell(s.test_f1,s.test_f1>s.baseline_test_f1?'up':''));tbody.append(row)}table.append(tbody);wrap.append(table,element('p','hint','¹ Coordenadas dentro de un polígono aproximado de México (Natural Earth). F1 por especie en la confirmación focal reservada (350 audios).'));$('species-table').replaceChildren(wrap);
  }catch(error){console.warn('Training report',error)}
}loadTrainingReport();
navigator.serviceWorker?.addEventListener('controllerchange',loadTrainingReport);
// Exposed only for repeatable local QA of preprocessing and exports.
window.AvescopioQA={get report(){return report},get pcm(){return pcm},mergeDetections,csvCell};
