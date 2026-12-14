/* MIT — Pure validation, merge and export rules shared by app and tests. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioNotebook=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const STATUSES=['pending','confirmed','rejected','uncertain'];
  // The ten non-bird classes present in the pinned BirdNET 2.4 label file.
  const SOUND_LABELS=new Set(['Dog','Engine','Environmental','Fireworks','Gun','Human non-vocal','Human vocal','Human whistle','Noise','Siren']);
  function labelKind(scientific){return SOUND_LABELS.has(scientific)?'sound':'bird';}
  function fail(message){throw new Error(message)}
  function string(value,name,max=500,optional=false){if(optional&&(value===undefined||value===null))return '';if(typeof value!=='string'||value.length>max||(!optional&&!value.trim()))fail(`${name}: texto no válido.`);return value;}
  function number(value,name,min,max){if(typeof value!=='number'||!Number.isFinite(value)||value<min||value>max)fail(`${name}: número fuera de rango.`);return value;}
  function hash(value,name){if(value===undefined||value===null||value==='')return null;if(typeof value!=='string'||!(/^[a-f0-9]{64}$/i).test(value))fail(`${name}: huella SHA-256 no válida.`);return value.toLowerCase();}
  function observationDate(value){const date=string(value,'Fecha',10,true);if(date&&(!/^\d{4}-\d{2}-\d{2}$/.test(date)||!Number.isFinite(Date.parse(date))||new Date(date).toISOString().slice(0,10)!==date))fail('Fecha de observación no válida.');return date;}
  function validateContext(raw){const result={};for(const key of ['project','observer','site','observation_time','time_zone'])result[key]=string(raw[key],key,key==='site'?500:200,true).trim();result.observation_date=observationDate(raw.observation_date);result.threshold=number(raw.threshold,'Umbral',0,1);if(result.observation_time&&!/^([01]\d|2[0-3]):[0-5]\d$/.test(result.observation_time))fail('Hora de observación no válida.');return result;}
  function normalizeRecord(raw){
    if(!raw||typeof raw!=='object'||Array.isArray(raw))fail('Registro no válido.');
    const duration=number(raw.duration,'Duración',0,86400);
    if(!Array.isArray(raw.segments)||raw.segments.length>20000)fail('Lista de intervalos no válida.');
    const segments=raw.segments.map((s,i)=>{
      if(!s||typeof s!=='object')fail(`Intervalo ${i+1} no válido.`);
      const start=number(s.start,'Inicio',0,duration),end=number(s.end,'Fin',start,duration);
      if(end<=start)fail('Un intervalo debe tener duración positiva.');
      if(!STATUSES.includes(s.status))fail('Estado de revisión no válido.');
      const result={id:string(s.id,'ID de intervalo',160),scientific:string(s.scientific,'Especie científica',200),common:string(s.common,'Nombre común',200),code:string(s.code,'Código',100,true),score:number(s.score,'Puntaje',0,1),start,end,status:s.status,window_count:number(s.window_count??1,'Ventanas del intervalo',1,100000)};
      result.label_kind=labelKind(result.scientific);
      if(s.effective_threshold!==undefined)result.effective_threshold=number(s.effective_threshold,'Umbral efectivo',0,1);
      for(const key of ['reviewed_scientific','reviewed_common','reviewer','review_notes'])if(s[key]!==undefined)result[key]=string(s[key],key,key==='review_notes'?2000:200,true);
      if(s.reviewed_at){result.reviewed_at=string(s.reviewed_at,'Fecha de revisión',50);if(!Number.isFinite(Date.parse(result.reviewed_at)))fail('Fecha de revisión no válida.');}
      return result;
    });
    if(new Set(segments.map(s=>s.id)).size!==segments.length)fail('IDs de intervalos duplicados.');
    const date=observationDate(raw.observation_date);
    const analyzed=string(raw.analyzed_at,'Fecha de análisis',50);
    if(!Number.isFinite(Date.parse(analyzed)))fail('Fecha de análisis no válida.');
    if(!['global','custom','mexico_799_v9','sota_v9_super','sota_v9_apache','sota_v7_super','mexico_799_v7','sota_fusion_v6','perch2_sota_v6','perch2_global'].includes(raw.engine))fail('Motor no reconocido.');
    const result={schema_version:2,id:string(raw.id,'ID de análisis',160),file:string(raw.file,'Archivo',500),duration,site:string(raw.site,'Sitio',500,true),observation_date:date,analyzed_at:analyzed,engine:raw.engine,model_version:string(raw.model_version,'Versión del modelo',200),threshold:number(raw.threshold,'Umbral',0,1),windows:number(raw.windows,'Ventanas',1,100000),segments,sample_rate:number(raw.sample_rate,'Frecuencia de muestreo',1,384000),window_seconds:number(raw.window_seconds,'Duración de ventana',.01,600),hop_seconds:number(raw.hop_seconds,'Salto de ventana',.01,600),audio_sha256:hash(raw.audio_sha256,'Audio'),audio_bytes:raw.audio_bytes==null?null:number(raw.audio_bytes,'Tamaño',0,1024**3),app_version:string(raw.app_version,'Versión de aplicación',100,true)||'1.0',notes:string(raw.notes,'Notas',5000,true),reviewed:segments.length>0&&segments.every(s=>s.status!=='pending')};
    if(raw.audio_bytes===null)result.audio_bytes=null;
    if(raw.audio_attribution&&typeof raw.audio_attribution==='object'){
      result.audio_attribution={};for(const key of ['id','author','license','source','scientific','common','start_in_original','duration','curated_demo','split'])if(['string','number','boolean'].includes(typeof raw.audio_attribution[key]))result.audio_attribution[key]=raw.audio_attribution[key];
    }else result.audio_attribution=null;
    if(raw.model_sha256)result.model_sha256=hash(raw.model_sha256,'Modelo');
    if(raw.runtime_backend!==undefined)result.runtime_backend=string(raw.runtime_backend,'Motor de cálculo',50);
    if(raw.reference_cosine!==undefined)result.reference_cosine=number(raw.reference_cosine,'Compatibilidad',-1,1.000001);
    if(raw.imported_from_id)result.imported_from_id=string(raw.imported_from_id,'Origen de importación',160);
    for(const key of ['project','observer','batch_id','observation_time','time_zone'])if(raw[key]!==undefined)result[key]=string(raw[key],key,200,true);
    if(result.observation_time&&!/^([01]\d|2[0-3]):[0-5]\d$/.test(result.observation_time))fail('Hora de observación no válida.');
    if(raw.updated_at){result.updated_at=string(raw.updated_at,'Fecha de edición',50);if(!Number.isFinite(Date.parse(result.updated_at)))fail('Fecha de edición no válida.');}
    if(raw.signal_quality){const q=raw.signal_quality;result.signal_quality={rms_dbfs:number(q.rms_dbfs,'Nivel RMS',-1000,1000),peak_dbfs:number(q.peak_dbfs,'Nivel pico',-1000,1000),clipped_ratio:number(q.clipped_ratio,'Saturación',0,1),silent:!!q.silent,low_level:!!q.low_level,possible_clipping:!!q.possible_clipping};}
    return result;
  }
  function normalizeRecords(records,allowDuplicateIds=false){if(!Array.isArray(records)||records.length>10000)fail('El respaldo debe contener hasta 10,000 registros.');let total=0;const result=records.map(normalizeRecord);if(!allowDuplicateIds&&new Set(result.map(r=>r.id)).size!==result.length)fail('IDs de análisis duplicados.');for(const r of result)total+=r.segments.length;if(total>100000)fail('El respaldo contiene demasiados intervalos.');return result;}
  function parseBackup(text){
    if(typeof text!=='string'||text.length>10*1024*1024)fail('El respaldo excede 10 MB.');
    let parsed;try{parsed=JSON.parse(text)}catch{fail('El archivo no contiene JSON válido.')}
    if(parsed&&parsed.schema_version!==undefined&&![1,2].includes(parsed.schema_version))fail('Versión de respaldo no compatible.');
    const list=Array.isArray(parsed)?parsed:parsed?.records??(parsed?.segments?[parsed]:null);
    return normalizeRecords(list);
  }
  function fingerprint(record){const {id,imported_from_id,...rest}=normalizeRecord(record);return JSON.stringify(rest);}
  function mergeRecords(existing,incoming,makeId){
    const records=normalizeRecords(existing),ids=new Set(records.map(r=>r.id)),contents=new Set(records.map(fingerprint));
    let added=0,duplicates=0,conflicts=0;
    for(const source of normalizeRecords(incoming,true)){
      const content=fingerprint(source);if(contents.has(content)){duplicates++;continue;}
      const record=structuredClone(source);
      if(ids.has(record.id)){record.imported_from_id=record.id;do{record.id=makeId()}while(ids.has(record.id));conflicts++;}
      ids.add(record.id);contents.add(content);records.push(record);added++;
    }
    return {records:normalizeRecords(records),added,duplicates,conflicts};
  }
  function csvCell(value){let text=String(value??'');if(/^[\u0000-\u0020]*[=+\-@]/.test(text)||/^[\t\r\n]/.test(text))text="'"+text;return '"'+text.replaceAll('"','""')+'"';}
  function csv(records){
    const fields=['analysis_id','file','site','date','duration_seconds','scientific_name','common_name','start_seconds','end_seconds','score','review','model','threshold','effective_threshold','sample_rate','window_seconds','hop_seconds','audio_sha256','audio_bytes','app_version','notes','analyzed_at','runtime_backend','reference_cosine','project','observer','observation_time','time_zone','batch_id','reviewed_scientific_name','reviewed_common_name','reviewer','reviewed_at','review_notes','rms_dbfs','clipped_ratio','label_kind'];
    const rows=[];for(const r of normalizeRecords(records)){for(const s of r.segments.length?r.segments:[null])rows.push([r.id,r.file,r.site,r.observation_date,r.duration,s?.scientific,s?.common,s?.start,s?.end,s?.score,s?.status||'no_detections',r.model_version,r.threshold,s?(s.effective_threshold??(r.engine==='global'?r.threshold:null)):null,r.sample_rate,r.window_seconds,r.hop_seconds,r.audio_sha256,r.audio_bytes,r.app_version,r.notes,r.analyzed_at,r.runtime_backend,r.reference_cosine,r.project,r.observer,r.observation_time,r.time_zone,r.batch_id,s?.reviewed_scientific,s?.reviewed_common,s?.reviewer,s?.reviewed_at,s?.review_notes,r.signal_quality?.rms_dbfs,r.signal_quality?.clipped_ratio,s?.label_kind]);}
    return '\uFEFF'+[fields,...rows].map(row=>row.map(csvCell).join(',')).join('\r\n');
  }
  function projectStats(records){const audio=new Map(),taxa=new Set();let confirmed=0;for(const r of normalizeRecords(records)){const key=r.audio_sha256||r.id;audio.set(key,Math.max(audio.get(key)||0,r.duration));for(const s of r.segments)if(s.status==='confirmed'){confirmed++;const scientific=(s.reviewed_scientific||s.scientific).trim();if(labelKind(scientific)==='bird')taxa.add(scientific.toLowerCase());}}return {analyses:records.length,unique_audio:audio.size,unique_duration:[...audio.values()].reduce((a,b)=>a+b,0),confirmed_segments:confirmed,confirmed_taxa:taxa.size};}
  return {STATUSES,normalizeRecord,normalizeRecords,parseBackup,mergeRecords,csvCell,csv,projectStats,validateContext,labelKind};
});
