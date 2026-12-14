/* MIT — Avescopio 2.0. Copias de los audios originales y sonogramas de cada especie, guardados sólo en este navegador (IndexedDB). */
'use strict';
(function(root){
  const NAME='avescopio-audio',VERSION=1;let opening=null;
  function available(){try{return !!root.indexedDB&&typeof root.indexedDB.open==='function';}catch{return false;}}
  function open(){
    if(!available())return Promise.reject(new Error('Este navegador no permite guardar copias de audio.'));
    if(!opening)opening=new Promise((resolve,reject)=>{
      const request=root.indexedDB.open(NAME,VERSION);
      request.onupgradeneeded=()=>{const db=request.result;if(!db.objectStoreNames.contains('audio'))db.createObjectStore('audio',{keyPath:'sha256'});if(!db.objectStoreNames.contains('thumbs'))db.createObjectStore('thumbs',{keyPath:'key'});};
      request.onsuccess=()=>{const db=request.result;db.onversionchange=()=>{db.close();opening=null;};resolve(db);};
      request.onerror=()=>{opening=null;reject(request.error||new Error('No se pudo abrir el almacenamiento de audio.'));};
    });
    return opening;
  }
  function run(store,mode,action){
    return open().then(db=>new Promise((resolve,reject)=>{
      const tx=db.transaction(store,mode),request=action(tx.objectStore(store));let result;
      if(request)request.onsuccess=()=>{result=request.result;};
      tx.oncomplete=()=>resolve(result);
      tx.onerror=tx.onabort=()=>{const error=tx.error||new Error('No se pudo usar el almacenamiento de audio.');reject(error.name==='QuotaExceededError'?new Error('No hay espacio suficiente para guardar la copia del audio.'):error);};
    }));
  }
  const Vault={
    available,
    putAudio(sha256,blob,name){return run('audio','readwrite',s=>s.put({sha256,blob,name:String(name||''),type:blob.type||'',bytes:blob.size,saved_at:new Date().toISOString()}));},
    getAudio(sha256){return run('audio','readonly',s=>s.get(sha256));},
    audioKeys(){return run('audio','readonly',s=>s.getAllKeys()).then(keys=>keys||[]);},
    async audioBytes(){const rows=await run('audio','readonly',s=>s.getAll());return (rows||[]).reduce((sum,row)=>sum+(row.bytes||0),0);},
    clearAudio(){return run('audio','readwrite',s=>s.clear());},
    putThumb(key,data){return run('thumbs','readwrite',s=>s.put({key,data}));},
    async thumbs(){const rows=await run('thumbs','readonly',s=>s.getAll());return new Map((rows||[]).map(row=>[row.key,row.data]));},
    async persist(){try{if(root.navigator?.storage?.persist&&!(await root.navigator.storage.persisted()))await root.navigator.storage.persist();}catch{}}
  };
  root.AvescopioVault=Vault;
})(typeof window!=='undefined'?window:globalThis);
