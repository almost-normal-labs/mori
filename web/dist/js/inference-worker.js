/* Avescopio inference. BirdNET custom layers are attributed separately. */
importScripts('tfjs-4.14.0.min.js','birdnet-layers.js','fft-compatible.js','custom-head.js');
let model,baseModel,areaModel=null,head,labels=[],cancelled=false,initialized=false,runtimeInfo=null;
let currentJobId=null;
function send(value){postMessage({...value,job_id:currentJobId});}
const RATE=48000,WINDOW=144000,HOP=72000;
const NON_BIRD_RE=/Noise|Human|Engine|Dog|Siren|Environmental|Power tools|Fireworks|Gun/;
const GEO_OCC_MIN=0.03,GEO_SOFT_MULT=0.25;
async function loadModels(){
  const bird=await tf.loadLayersModel('../models/birdnet/model.json',{onProgress:p=>send({type:'progress',phase:'model',value:Math.round(p*100),text:'Cargando red acústica…'})});
  baseModel=bird;
  model=tf.model({inputs:bird.inputs,outputs:[bird.outputs[0],bird.getLayer('GLOBAL_AVG_POOL').output]});
  const response=await fetch('../models/birdnet/labels/es.txt');if(!response.ok)throw new Error('No se pudieron cargar las etiquetas.');
  labels=(await response.text()).trim().split(/\r?\n/).map(line=>{const i=line.indexOf('_');return{scientific:line.slice(0,i),common:line.slice(i+1)}});
  try{
    const r=await fetch('../models/custom/head.json');
    if(r.ok){
      const metadata=await r.json();let binary=null;
      if(metadata.format_version===2){
        if(!/^[a-zA-Z0-9._-]+\.bin$/.test(metadata.weights_file)||!/^([a-f0-9]{64})$/.test(metadata.weights_sha256))throw new Error('Manifiesto regional no válido.');
        const weights=await fetch('../models/custom/'+metadata.weights_file);if(!weights.ok)throw new Error('No se pudieron descargar los pesos regionales.');binary=await weights.arrayBuffer();
        const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',binary)),v=>v.toString(16).padStart(2,'0')).join('');if(digest!==metadata.weights_sha256)throw new Error('Los pesos regionales no superan la comprobación SHA-256.');
      }
      head=AvescopioHead.compile(tf,metadata,binary);
    }
  }catch(e){console.warn('Custom model unavailable',e)}
}
function clearModels(){
  try{(model||baseModel)?.dispose();}catch(error){console.warn('Model cleanup',error.message)}
  try{areaModel?.dispose();}catch(error){console.warn('Area model cleanup',error.message)}
  AvescopioHead.dispose(head);
  model=null;baseModel=null;areaModel=null;head=null;
}
async function getGeoOccurrence(geo){
  if(!geo||!Number.isFinite(geo.lat)||!Number.isFinite(geo.lon))return null;
  if(geo.lat<-90||geo.lat>90||geo.lon<-180||geo.lon>180)return null;
  const week=Number.isFinite(geo.week)?Math.max(1,Math.min(48,Math.round(geo.week))):-1;
  try{
    if(!areaModel)areaModel=await tf.loadGraphModel('../models/birdnet/area-model/model.json');
    const out=tf.tidy(()=>{const raw=areaModel.predict(tf.tensor2d([[geo.lat,geo.lon,week]],[1,3]));return Array.isArray(raw)?raw[0]:raw;});
    try{const occ=Float32Array.from(await out.data());return {occ,lat:geo.lat,lon:geo.lon,week};}
    finally{out.dispose();}
  }catch(e){console.warn('Geo area-model unavailable',e);return null;}
}
async function checkCompatibility(){
  send({type:'progress',phase:'verify',value:100,text:'Comprobando el motor con un audio de referencia…'});
  const refResponse=await fetch('../example/compatibility.json');if(!refResponse.ok)throw new Error('Falta la referencia de compatibilidad. Prepara de nuevo los archivos sin conexión.');const reference=await refResponse.json();
  const wavResponse=await fetch('../example/bird.wav');if(!wavResponse.ok)throw new Error('Falta el audio de referencia.');const bytes=await wavResponse.arrayBuffer();
  const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');if(sha!==reference.audio_sha256)throw new Error('El audio de referencia no supera la verificación de integridad.');
  const view=new DataView(bytes);let offset=12,dataOffset=-1,dataSize=0;
  while(offset+8<=bytes.byteLength){const tag=String.fromCharCode(...new Uint8Array(bytes,offset,4)),size=view.getUint32(offset+4,true);if(tag==='data'){dataOffset=offset+8;dataSize=size;break;}offset+=8+size+(size%2);}
  if(dataOffset<0||dataSize!==WINDOW*2)throw new Error('Referencia PCM no válida.');
  const pcm=new Float32Array(WINDOW);for(let i=0;i<WINDOW;i++)pcm[i]=view.getInt16(dataOffset+i*2,true)/32768;
  const outputs=tf.tidy(()=>model.predict(tf.tensor2d(pcm,[1,WINDOW]))),embedding=await outputs[1].data();
  let dot=0,a=0,b=0;for(let i=0;i<embedding.length;i++){dot+=embedding[i]*reference.embedding[i];a+=embedding[i]*embedding[i];b+=reference.embedding[i]*reference.embedding[i];}
  const cosine=dot/Math.sqrt(a*b);let customOK=true;
  if(head){const scores=customPredict(outputs[1]),values=await scores.data();let best=0;for(let i=1;i<values.length;i++)if(values[i]>values[best])best=i;customOK=head.labels[best].code===reference.expected_custom_code;scores.dispose();}
  outputs.forEach(t=>t.dispose());
  return {passed:Number.isFinite(cosine)&&cosine>=.995&&customOK,embedding_cosine:cosine,custom_reference_correct:customOK,backend:tf.getBackend()};
}
async function initialize(){
  if(initialized)return;
  tf.serialization.registerClass(MelSpecLayerSimple);
  try{tf.env().set('WEBGL_FORCE_F16_TEXTURES',false);tf.env().set('WEBGL_PACK',false);await tf.setBackend('webgl');}catch{await tf.setBackend('cpu');}
  await tf.ready();let check;
  try{await loadModels();check=await checkCompatibility();}
  catch(error){if(tf.getBackend()==='cpu')throw error;check={passed:false};console.warn('GPU compatibility check failed',error.message);}
  if(!check.passed&&tf.getBackend()!=='cpu'){
    send({type:'progress',phase:'verify',value:100,text:'Activando cálculo compatible para este dispositivo…'});clearModels();await tf.setBackend('cpu');await tf.ready();await loadModels();check=await checkCompatibility();
  }
  if(!check.passed){clearModels();throw new Error('Este navegador no supera la comprobación numérica del modelo. Prueba otro navegador o dispositivo antes de usar sus resultados.');}
  runtimeInfo=check;initialized=true;send({type:'compatibility',...runtimeInfo});
}
function customPredict(embedding){
  return AvescopioHead.predict(tf,head,embedding);
}
async function run(data){
  cancelled=false;await initialize();
  if(data.engine==='custom'&&!head)throw new Error('El clasificador entrenado todavía no está disponible. Usa BirdNET global.');
  const samples=new Float32Array(data.buffer);
  if(!samples.length||samples.length>RATE*600)throw new Error('El audio debe durar entre un instante y 10 minutos.');
  const count=Math.max(1,Math.ceil(Math.max(0,samples.length-WINDOW)/HOP)+1);
  const geoState=data.geo?await getGeoOccurrence(data.geo):null;
  const useStage2=data.engine==='custom'&&!!head.postprocess;
  let targetSet=null,nonBirdArr=null,nonBirdSet=null,targetBnIdx=null;
  if(data.engine==='custom'){
    const pp=head.postprocess;
    targetBnIdx=Array.isArray(pp?.target_birdnet_indices)?pp.target_birdnet_indices:head.labels.filter(l=>l.code!=='other').map(l=>labels.findIndex(x=>x.scientific===l.scientific));
    if(useStage2){
      targetSet=new Set(targetBnIdx.filter(i=>i>=0));
      nonBirdArr=Array.isArray(pp.non_bird_indices)?pp.non_bird_indices:labels.map((l,i)=>NON_BIRD_RE.test(l.scientific)?i:-1).filter(i=>i>=0);
      nonBirdSet=new Set(nonBirdArr);
    }
  }
  const detections=[];
  const rawRows=useStage2?new Array(count):null;
  const maxOtherBird=useStage2?new Float32Array(count):null;
  const maxNonBird=useStage2?new Float32Array(count):null;
  const silentFlags=useStage2?new Uint8Array(count):null;
  for(let i=0;i<count;i++){
    if(cancelled){send({type:'cancelled'});return;}
    const offset=i*HOP,chunk=new Float32Array(WINDOW);chunk.set(samples.subarray(offset,Math.min(offset+WINDOW,samples.length)));
    let energy=0;for(const value of chunk)energy+=value*value;
    if(energy/WINDOW>1e-10){
      const tensors=tf.tidy(()=>model.predict(tf.tensor2d(chunk,[1,WINDOW])));
      let customTensor;
      if(data.engine==='custom')customTensor=customPredict(tensors[1]);
      try{
        const scores=await (data.engine==='custom'?customTensor:tensors[0]).data();
        if(scores.some(score=>!Number.isFinite(score)))throw new Error('El motor produjo puntajes no válidos. Prueba de nuevo o cambia de navegador.');
        if(useStage2){
          const bnScores=await tensors[0].data();
          let mob=0,mnb=0;
          for(let k=0;k<nonBirdArr.length;k++){const v=bnScores[nonBirdArr[k]];if(v>mnb)mnb=v;}
          for(let k=0;k<bnScores.length;k++){if(!targetSet.has(k)&&!nonBirdSet.has(k)&&bnScores[k]>mob)mob=bnScores[k];}
          maxOtherBird[i]=mob;maxNonBird[i]=mnb;
          rawRows[i]=Float32Array.from(scores);
        }else{
          for(let j=0;j<scores.length;j++){
            const label=data.engine==='custom'?head.labels[j]:labels[j];
            if(!label||label.code==='other')continue;
            let score=scores[j];
            if(geoState){
              const bnIdx=data.engine==='custom'?targetBnIdx[j]:j;
              if(bnIdx>=0&&bnIdx<geoState.occ.length&&(data.engine==='custom'||!NON_BIRD_RE.test(label.scientific))&&geoState.occ[bnIdx]<GEO_OCC_MIN)score*=GEO_SOFT_MULT;
            }
            const cutoff=data.engine==='custom'?Math.max(data.threshold,head.thresholds?.[j]??0.5):data.threshold;
            if(score>=cutoff)detections.push({scientific:label.scientific,common:label.common,code:label.code||'',score,effective_threshold:cutoff,start:offset/RATE,end:Math.min(offset+WINDOW,samples.length)/RATE,status:'pending'});
          }
        }
      }finally{tensors.forEach(t=>t.dispose());customTensor?.dispose();}
    }else if(useStage2){
      silentFlags[i]=1;rawRows[i]=new Float32Array(head.labels.length);
    }
    send({type:'progress',phase:'analysis',value:Math.round((i+1)/count*100),text:`Analizando intervalo ${i+1} de ${count}…`});
    await new Promise(resolve=>setTimeout(resolve,0));
  }
  if(useStage2){
    if(cancelled){send({type:'cancelled'});return;}
    const refined=AvescopioHead.refineSequence(head,rawRows,{maxOtherBird,maxNonBird,silent:silentFlags});
    for(let i=0;i<count;i++){
      if(silentFlags[i])continue;
      const offset=i*HOP,row=refined[i];
      for(let j=0;j<row.length;j++){
        const label=head.labels[j];
        if(!label||label.code==='other')continue;
        let score=row[j];
        if(geoState){
          const bnIdx=targetBnIdx[j];
          if(bnIdx>=0&&bnIdx<geoState.occ.length&&geoState.occ[bnIdx]<GEO_OCC_MIN)score*=GEO_SOFT_MULT;
        }
        const cutoff=Math.max(data.threshold,head.thresholds?.[j]??0.5);
        if(score>=cutoff)detections.push({scientific:label.scientific,common:label.common,code:label.code||'',score,effective_threshold:cutoff,start:offset/RATE,end:Math.min(offset+WINDOW,samples.length)/RATE,status:'pending'});
      }
    }
  }
  send({type:'result',detections,engine:data.engine,model_version:data.engine==='custom'?head.version:'birdnet-2.4',runtime_backend:runtimeInfo.backend,reference_cosine:runtimeInfo.embedding_cosine,windows:count,geo_filter:geoState?{lat:geoState.lat,lon:geoState.lon,week:geoState.week}:null});
}
self.onmessage=async({data})=>{
  if(data.type==='cancel'){cancelled=true;return;}
  try{
    if(data.type==='analyze'){currentJobId=data.job_id||null;await run(data);}
    if(data.type==='initialize'){await initialize();send({type:'ready',custom:!!head});}
    if(data.type==='audit'){
      await initialize();
      const outputs=tf.tidy(()=>model.predict(tf.tensor2d(new Float32Array(data.buffer),[1,WINDOW])));
      send({type:'audit',scores:Array.from(await outputs[0].data()),embedding:Array.from(await outputs[1].data())});outputs.forEach(t=>t.dispose());
    }
  }catch(error){send({type:'error',message:error.message||String(error)});}
};
