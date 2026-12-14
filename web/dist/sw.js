'use strict';
const VERSION='avescopio-2.0-20261212-v13-global11',MARKER='.__avescopio_offline_ready__',PREFIX='avescopio-';
const CORE=['./','index.html','styles-2.0.css','app.js','icon.svg','manifest.webmanifest','offline-assets.json','icons/apple-touch-icon.png','icons/icon-192.png','fonts/outfit-latin-wght-normal.woff2','fonts/dm-sans-latin-wght-normal.woff2','fonts/dm-sans-latin-wght-italic.woff2','fonts/dm-mono-latin-400-normal.woff2','fonts/dm-mono-latin-500-normal.woff2','js/notebook.js','js/notebook-store.js','js/audio-core.js','js/batch-queue.js','js/visor.js','js/audio-vault.js','js/collection.js','js/listen.js','js/campaign-ui.js','js/offline.js','js/ui.js','js/inference-worker.js','js/custom-head.js','js/birdnet-layers.js','js/fft-compatible.js','js/v11-fusion.js','js/tfjs-4.14.0.min.js','THIRD_PARTY.md'];
let downloading=false;
self.addEventListener('install',event=>{event.waitUntil(caches.open(VERSION).then(cache=>cache.addAll(CORE)));self.skipWaiting()});
self.addEventListener('activate',event=>{event.waitUntil(self.clients.claim())});
function localRequest(url){const parsed=new URL(url,self.location);if(parsed.origin!==self.location.origin||!parsed.pathname.startsWith(new URL(self.registration.scope).pathname))throw new Error('Archivo fuera de la aplicación.');return new Request(parsed.href,{credentials:'same-origin'});}
async function offlineStatus(){
  const cache=await caches.open(VERSION),marker=await cache.match(localRequest(MARKER));
  if(!marker)return {type:'offline-status',ready:false,complete:0,total:0};
  const manifest=await marker.json();let complete=0;
  for(const item of manifest.files)if(await cache.match(localRequest(item.url)))complete++;
  return {type:'offline-status',ready:complete===manifest.files.length,complete,total:manifest.files.length,verified_at:manifest.verified_at};
}
const hex=bytes=>Array.from(new Uint8Array(bytes),v=>v.toString(16).padStart(2,'0')).join('');
async function sha256(bytes){return hex(await crypto.subtle.digest('SHA-256',bytes));}
// Earlier releases keep their verified models in their own caches. They are reused only when the bytes match the current manifest.
async function previousCaches(){if(typeof caches.keys!=='function')return [];return (await caches.keys()).filter(name=>name.startsWith(PREFIX)&&name!==VERSION&&!name.includes('-stage-')).reverse();}
async function verifiedPrevious(request,item){
  for(const name of await previousCaches()){
    const response=await (await caches.open(name)).match(request);if(!response)continue;
    const bytes=await response.arrayBuffer();if(bytes.byteLength===item.bytes&&await sha256(bytes)===item.sha256)return {response,bytes};
  }
  return null;
}
async function legacyFallback(request){
  try{
    const cache=await caches.open(VERSION),stored=await cache.match(localRequest('offline-assets.json'));if(!stored)return null;
    const manifest=await stored.json(),path=new URL(request.url).pathname.slice(new URL(self.registration.scope).pathname.length),item=manifest.files?.find(file=>file.url===path);
    if(!item)return null;const found=await verifiedPrevious(localRequest(item.url),item);if(!found)return null;
    const headers=new Headers(found.response.headers);headers.delete('content-encoding');headers.delete('content-length');return new Response(found.bytes,{headers,status:200});
  }catch{return null;}
}
async function removePreviousCaches(){for(const name of await previousCaches())await caches.delete(name);}
async function withTimeout(request,options={},milliseconds=6000,consume=null){const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),milliseconds);try{const response=await fetch(request,{...options,signal:controller.signal});return consume?await consume(response):response;}catch(error){if(controller.signal.aborted)throw new Error('La descarga excedió el tiempo de espera. Comprueba la conexión y vuelve a preparar.');throw error;}finally{clearTimeout(timer)}}
async function downloadAsset(request,options={}){return withTimeout(request,options,120000,async response=>{if(!response.ok)throw new Error('No se pudo descargar '+request.url);return {response,bytes:await response.arrayBuffer()};});}
self.addEventListener('fetch',event=>{
  const url=new URL(event.request.url);if(event.request.method!=='GET'||url.origin!==self.location.origin)return;
  event.respondWith((async()=>{
    const cache=await caches.open(VERSION),cached=await cache.match(event.request);
    if(cached)return cached;
    try{const response=await withTimeout(event.request);if(response.ok){try{await cache.put(event.request,response.clone());}catch(error){console.warn('No se pudo actualizar la caché',error.message);}}return response;}
    catch(error){if(cached)return cached;const legacy=await legacyFallback(event.request);if(legacy)return legacy;if(event.request.mode==='navigate')return(await cache.match(localRequest('index.html')))||Response.error();return Response.error();}
  })());
});
async function prepareModels(port){
  if(downloading){port.postMessage({type:'cache-error',message:'Ya hay una preparación en curso. Espera a que termine.'});return;}
  downloading=true;const stageName=VERSION+'-stage-'+crypto.randomUUID();
  try{
    const manifest=await withTimeout(localRequest('offline-assets.json'),{cache:'no-store'},15000,async r=>{if(!r.ok)throw new Error('No se pudo cargar el manifiesto de archivos.');return r.json();});if(manifest.schema_version!==2||!Array.isArray(manifest.files)||!manifest.files.length)throw new Error('El manifiesto sin conexión no es compatible.');
    const active=await caches.open(VERSION),stage=await caches.open(stageName);let done=0;
    for(const item of manifest.files){
      if(!/^[a-f0-9]{64}$/.test(item.sha256)||!Number.isSafeInteger(item.bytes)||item.bytes<0)throw new Error('El manifiesto contiene un archivo no válido.');
      const request=localRequest(item.url);let response=await active.match(request),wasCached=!!response;
      let bytes;if(!response){const previous=await verifiedPrevious(request,item);if(previous){({response,bytes}=previous);wasCached=true;}else({response,bytes}=await downloadAsset(request));}else bytes=await response.arrayBuffer();
      let sha=await sha256(bytes);
      if(wasCached&&(sha!==item.sha256||bytes.byteLength!==item.bytes)){
        ({response,bytes}=await downloadAsset(request,{cache:'reload'}));sha=await sha256(bytes);
      }
      if(sha!==item.sha256||bytes.byteLength!==item.bytes)throw new Error(`La integridad de ${item.url} no coincide. Reintenta con conexión.`);
      const headers=new Headers(response.headers);headers.delete('content-encoding');headers.delete('content-length');
      await stage.put(request,new Response(bytes,{headers,status:200}));
      port.postMessage({type:'cache-progress',done:++done,total:manifest.files.length});
    }
    await active.delete(localRequest(MARKER));
    for(const request of await stage.keys())await active.put(request,await stage.match(request));
    await active.put(localRequest(MARKER),new Response(JSON.stringify({files:manifest.files,verified_at:new Date().toISOString()}),{headers:{'Content-Type':'application/json'}}));
    await removePreviousCaches();
    port.postMessage({...await offlineStatus(),type:'cache-ready'});
  }catch(error){port.postMessage({type:'cache-error',message:error.message});}
  finally{await caches.delete(stageName);downloading=false;}
}
self.addEventListener('message',event=>{
  const port=event.ports[0];if(!port)return;
  if(event.data.type==='cache-models')event.waitUntil(prepareModels(port));
  if(event.data.type==='get-offline-status')event.waitUntil(offlineStatus().then(value=>port.postMessage(value)).catch(error=>port.postMessage({type:'cache-error',message:error.message})));
});
