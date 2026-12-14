/* MIT — Campaign queue and review evidence. Files stay in this browser session. */
'use strict';
let linkedOriginal=null,linkedPcm=null,linkedStopAt=null,lastQueueSnapshot=null,linkToken=0;
const annotationDrafts=new Map();
function getEntry(id){return notebook.find(r=>r.id===id);}
function draftKey(record,segment){return record.id+'/'+segment.id;}
function hasOriginal(entry){return !!entry.audio_sha256&&(entry.audio_sha256===audioSha256||entry.audio_sha256===linkedOriginal?.sha256||!!window.AvescopioCollection?.hasCopy(entry.audio_sha256));}
async function sourceFor(entry){return originalFor(entry)||await window.AvescopioCollection?.copyFor(entry.audio_sha256)||null;}
function originalFor(entry){if(!entry.audio_sha256)return null;if(entry.audio_sha256===audioSha256&&file)return {file,url:audioUrl,sha256:audioSha256};if(entry.audio_sha256===linkedOriginal?.sha256)return linkedOriginal;return null;}
async function linkOriginal(entry,source){
  const token=++linkToken;
  try{const result=await A.digest(source);if(token!==linkToken)return;if(result.sha256!==entry.audio_sha256)throw new Error('La huella no coincide. Este archivo no es el original del análisis; no se vinculó.');
    $('notebook-player').pause();if(linkedOriginal)URL.revokeObjectURL(linkedOriginal.url);linkedOriginal={file:source,url:URL.createObjectURL(source),sha256:result.sha256};linkedPcm=null;notebookMessage('Audio original vinculado y verificado para esta sesión.');renderNotebook();
  }catch(error){notebookMessage(error.message,true);}
}
async function playSaved(entry,segment){
  const original=await sourceFor(entry);if(!original){notebookMessage('No hay copia de este audio en el navegador. Vincula el archivo original; su huella debe coincidir.',true);return;}
  const player=$('notebook-player');$('audio-player').pause();if(player.getAttribute('src')!==original.url)player.src=original.url;
  $('notebook-player-name').textContent=`${entry.file} · ${fmt(segment.start)}–${fmt(segment.end)}`;$('notebook-player-wrap').hidden=false;linkedStopAt=segment.end;
  try{player.currentTime=segment.start;await player.play();}catch(error){notebookMessage('No se pudo reproducir: '+error.message,true);}
}
$('notebook-player').addEventListener('timeupdate',()=>{if(linkedStopAt!==null&&$('notebook-player').currentTime>=linkedStopAt){$('notebook-player').pause();linkedStopAt=null;}});
async function exportSavedClip(entry,segment){
  const original=await sourceFor(entry);if(!original){notebookMessage('Vincula el original antes de exportar un fragmento.',true);return;}
  try{let samples;if(entry.audio_sha256===audioSha256&&pcm)samples=pcm;else{if(!linkedPcm||linkedPcm.sha256!==entry.audio_sha256){const decoded=await A.decode(original.file);if(decoded.sha256!==entry.audio_sha256)throw new Error('El original cambió. Vuelve a vincularlo.');linkedPcm={sha256:decoded.sha256,pcm:decoded.pcm};}samples=linkedPcm.pcm;}
    download(A.wavClip(samples,segment.start,segment.end),A.clipName(entry.file,segment.reviewed_scientific||segment.scientific,segment.start,segment.end),'audio/wav');notebookMessage('Fragmento WAV exportado. Conserva también el JSON del análisis y el original.');
  }catch(error){notebookMessage(error.message,true);}
}
function appendRecordLink(entry,parent){
  const box=element('div','original-link'),label=element('label','secondary-btn import-label',window.AvescopioCollection?.hasCopy(entry.audio_sha256)?'✓ Copia guardada · vincular otro archivo':hasOriginal(entry)?'✓ Original vinculado · cambiar':'Vincular audio original'),input=element('input');input.type='file';input.accept='audio/*,.wav,.mp3,.ogg,.flac,.m4a,.webm';input.setAttribute('aria-label',`Vincular original de ${entry.file}`);input.disabled=!entry.audio_sha256;input.addEventListener('change',async()=>{if(input.files[0])await linkOriginal(entry,input.files[0]);input.value='';});label.append(input);box.append(label,element('small','',entry.audio_sha256?(window.AvescopioCollection?.hasCopy(entry.audio_sha256)?'Hay una copia de este audio en el navegador. Nada se sube.':'Se comprueba la huella. El archivo no se sube.'):'Registro antiguo sin huella: reanaliza el original para vincularlo con seguridad.'));parent.append(box);
  const projectLabel=element('label','notes-label','Proyecto del registro'),projectInput=element('input');projectInput.value=entry.project||'';projectInput.maxLength=200;projectInput.setAttribute('aria-label',`Proyecto de ${entry.file}`);projectInput.setAttribute('list','project-options');projectInput.addEventListener('change',async()=>{const value=projectInput.value.trim();if(await updateNotebookEntry(entry.id,r=>{r.project=value}))renderNotebook();});projectLabel.append(projectInput);parent.append(projectLabel);
}
function appendEvidenceAndCorrections(entry,segment,parent){
  const actions=element('div','evidence-actions'),play=element('button','secondary-btn',`▷ Escuchar ${fmt(segment.start)}–${fmt(segment.end)}`),clip=element('button','text-btn','Exportar fragmento WAV ↓');play.addEventListener('click',()=>playSaved(entry,segment));clip.addEventListener('click',()=>exportSavedClip(entry,segment));actions.append(play,clip);parent.append(actions);
  if(segment.reviewed_scientific||segment.reviewed_common)parent.append(element('p','corrected-label',`Corrección registrada: ${segment.reviewed_scientific||segment.reviewed_common}${segment.reviewer?' · '+segment.reviewer:''}. La predicción original se conserva arriba.`));
  const editor=element('details','annotation-editor'),summary=element('summary','','Corregir identificación y registrar revisión');editor.append(summary,element('p','hint','La corrección se guarda por separado. Confirma o descarta la detección con el selector de revisión.'));
  const key=draftKey(entry,segment),draft=annotationDrafts.get(key)||{reviewed_scientific:segment.reviewed_scientific||'',reviewed_common:segment.reviewed_common||'',reviewer:segment.reviewer||'',review_notes:segment.review_notes||''},fields={};
  const grid=element('div','annotation-grid');
  for(const [name,label,placeholder] of [['reviewed_scientific','Nombre científico revisado','Género especie o taxón propuesto'],['reviewed_common','Nombre común revisado','Opcional'],['reviewer','Revisado por','Nombre o iniciales'],['review_notes','Fundamento de la revisión','Rasgos, dudas o comparación con especies similares']]){
    const group=element('label','notes-label',label),input=element(name==='review_notes'?'textarea':'input');input.value=draft[name];input.maxLength=name==='review_notes'?2000:200;input.placeholder=placeholder;input.setAttribute('aria-label',`${label}: ${segment.scientific}, ${fmt(segment.start)}`);input.addEventListener('input',()=>{const value={};for(const [k,field] of Object.entries(fields))value[k]=field.value;annotationDrafts.set(key,value);});fields[name]=input;group.append(input);grid.append(group);
  }
  const save=element('button','secondary-btn','Guardar corrección');save.addEventListener('click',async()=>{const values={};for(const [key,input] of Object.entries(fields))values[key]=input.value.trim();save.disabled=true;const updated=await updateNotebookEntry(entry.id,r=>{const s=r.segments.find(s=>s.id===segment.id);Object.assign(s,values,{reviewed_at:new Date().toISOString()});});save.disabled=false;if(updated){annotationDrafts.delete(key);renderNotebook();notebookMessage('Corrección y autoría guardadas. La predicción del modelo se conserva.');}});editor.append(grid,save);parent.append(editor);
}

const batchQueue=new window.AvescopioBatch.Queue(async(item,{signal,onProgress})=>{
  if(item.unsavedResult){if(!await saveAnalysis(item.unsavedResult))throw new Error('No se pudo guardar. Rescata el JSON de este archivo.');const result=item.unsavedResult;delete item.unsavedResult;return result;}
  onProgress(1);const decoded=await A.decode(item.file,{signal});onProgress(8);
  const snapshot=analysisSnapshot(decoded,item.file,item.context,null),result=await runQueuedAnalysis(decoded.pcm,snapshot,item.context.engine,{signal,onProgress,geo:item.context.geo||null,sourceFile:item.file});
  if(!await saveAnalysis(result)){item.unsavedResult=result;throw new Error('Análisis terminado pero no guardado. Rescata su JSON antes de cerrar.');}window.AvescopioCollection?.keep(result,item.file,decoded.pcm);return result;
},snapshot=>{lastQueueSnapshot=snapshot;renderBatch(snapshot);});
function renderBatch(snapshot=batchQueue.snapshot()){
  const done=snapshot.items.filter(i=>i.status==='done').length,errors=snapshot.items.filter(i=>i.status==='error').length,cancelled=snapshot.items.filter(i=>i.status==='cancelled').length,queued=snapshot.items.filter(i=>i.status==='queued').length;
  $('batch-start').disabled=snapshot.running||mediaLocked()||!queued;$('batch-start').textContent=done||errors||cancelled?'Continuar pendientes →':'Iniciar cola →';$('batch-files').disabled=mediaLocked()||snapshot.running;
  $('batch-pause').disabled=!snapshot.running||snapshot.pauseRequested;$('batch-cancel').disabled=!snapshot.activeId;$('batch-stop').disabled=!snapshot.running;$('batch-retry').disabled=snapshot.running||!(errors+cancelled);$('batch-clear').disabled=snapshot.running||!snapshot.items.some(i=>i.status!=='queued');
  $('batch-summary').textContent=snapshot.items.length?`${done} completados · ${errors} fallidos · ${cancelled} cancelados · ${queued} pendientes${snapshot.pauseRequested?' · Se pausará al terminar el archivo actual':''}`:'Sin archivos en la cola.';
  $('batch-list').replaceChildren();for(const item of snapshot.items){
    const row=element('article','batch-row'),name=element('div','batch-file');name.append(element('strong','',item.name),element('small','',`${(item.size/1024/1024).toFixed(2)} MB · ${{queued:'Pendiente',running:'Analizando',done:'Guardado',error:'Falló',cancelled:'Cancelado'}[item.status]}${item.status==='running'?' · '+Math.round(item.progress)+'%':''}`));row.append(name);
    if(item.error)row.append(element('p','error',item.error));
    if(item.analysisId){const open=element('button','text-btn','Revisar resultado');open.disabled=mediaLocked();open.addEventListener('click',()=>{const record=getEntry(item.analysisId);if(!record)return;$('notebook-search').value=record.file;$('notebook-filter').value='all';$('notebook-project').value='';document.querySelector('.nav[data-view="notebook"]').click();});row.append(open);}
    if(item.unsavedResult){const rescue=element('button','secondary-btn','Rescatar JSON');rescue.addEventListener('click',()=>download(JSON.stringify(item.unsavedResult,null,2),`avescopio-rescate-${item.unsavedResult.id}.json`,'application/json'));row.append(rescue);}
    if(item.status==='running'){const progress=element('progress');progress.max=100;progress.value=item.progress;progress.setAttribute('aria-label',`Progreso de ${item.name}`);row.append(progress);}$('batch-list').append(row);
  }
}
$('batch-files').addEventListener('change',event=>{try{batchQueue.add([...event.target.files]);}catch(error){notice(error.message,true);}event.target.value='';});
$('batch-start').addEventListener('click',async()=>{
  if(mediaLocked()||batchQueue.running)return;let context;try{context={...contextMetadata(),engine:$('model-select').value,geo:geoFilterPayload(),batch_id:crypto.randomUUID()};}catch(error){notice(error.message,true);return;}for(const item of batchQueue.items)if(item.status==='queued'&&!item.context)item.context=structuredClone(context);
  setBusy(true,'batch');try{await batchQueue.start();}finally{setBusy(false);renderBatch();notice('Cola detenida o terminada. Los resultados guardados están en Salidas.');}
});
$('batch-pause').addEventListener('click',()=>batchQueue.pause());$('batch-cancel').addEventListener('click',()=>batchQueue.cancelCurrent());$('batch-stop').addEventListener('click',()=>batchQueue.stop());$('batch-retry').addEventListener('click',()=>batchQueue.retry());$('batch-clear').addEventListener('click',()=>batchQueue.clearFinished());
document.addEventListener('avescopio-locks',()=>renderBatch());
window.addEventListener('beforeunload',event=>{if(annotationDrafts.size||batchQueue.items.some(i=>i.unsavedResult||['queued','running'].includes(i.status))){event.preventDefault();event.returnValue='';}});
refreshProjectOptions();renderProjectSummary();renderBatch();
