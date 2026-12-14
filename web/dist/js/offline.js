/* MIT — Offline readiness is checked against a completed, verified asset set. */
'use strict';
(function(){
  const button=document.getElementById('offline-btn'),status=document.getElementById('offline-status');let preparing=false;
  function render(value){const ready=value.ready;status.classList.toggle('ready',ready);status.textContent=ready?'✓ Archivos sin conexión completos. Integridad verificada al descargar. Prueba el dispositivo sin red antes de salir a campo.':value.total?`Faltan archivos: ${value.complete} de ${value.total} disponibles. Vuelve a preparar la aplicación antes de salir.`:'Todavía no se ha completado la preparación sin conexión en este navegador.';button.textContent=ready?'✓ Lista para uso sin conexión':'↓ Preparar uso sin conexión';}
  async function request(type,onProgress){
    const registration=await navigator.serviceWorker.ready,target=navigator.serviceWorker.controller||registration.active;if(!target)throw new Error('El servicio sin conexión aún no está listo.');
    return new Promise((resolve,reject)=>{const channel=new MessageChannel();let timer;const renew=()=>{clearTimeout(timer);timer=setTimeout(()=>{channel.port1.close();reject(new Error('La preparación no respondió a tiempo. Comprueba la conexión y reintenta.'))},type==='cache-models'?120000:8000)};renew();channel.port1.onmessage=({data})=>{if(data.type==='cache-progress'){renew();onProgress?.(data);return;}clearTimeout(timer);channel.port1.close();if(data.type==='cache-error')reject(new Error(data.message));else resolve(data);};target.postMessage({type},[channel.port2]);});
  }
  async function refresh(){if(preparing)return;try{render(await request('get-offline-status'));}catch(error){status.textContent='No se pudo comprobar el modo sin conexión. Puedes preparar los archivos o recargar la aplicación.';status.classList.remove('ready');}}
  if(!('serviceWorker' in navigator)){button.disabled=true;status.textContent='Este navegador no ofrece modo sin conexión. Usa HTTPS y un navegador compatible.';return;}
  navigator.serviceWorker.register('sw.js').then(()=>refresh()).catch(error=>{status.textContent='No se pudo activar el modo sin conexión: '+error.message;});
  navigator.serviceWorker.addEventListener('controllerchange',refresh);
  window.addEventListener('online',refresh);window.addEventListener('offline',refresh);
  button.addEventListener('click',async()=>{
    if(preparing)return;preparing=true;button.disabled=true;status.classList.remove('ready');status.textContent='Preparando y verificando los archivos. Mantén esta página abierta…';
    try{const value=await request('cache-models',data=>{button.textContent=`Verificando ${data.done}/${data.total}…`});render(value);}
    catch(error){status.textContent=error.message;button.textContent='↓ Reintentar preparación';}
    finally{preparing=false;button.disabled=false;}
  });
})();
