/* MIT — A serial, cancellable queue; successful items never run twice on retry. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioBatch=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  class Queue{
    constructor(process,onChange=()=>{}){this.process=process;this.onChange=onChange;this.items=[];this.running=false;this.pauseRequested=false;this.active=null;this.controller=null;}
    emit(){this.onChange(this.snapshot());}
    snapshot(){return {running:this.running,pauseRequested:this.pauseRequested,activeId:this.active?.id||null,items:this.items.map(({file,...item})=>({...item,name:file.name,size:file.size}))};}
    add(files){if(this.running)throw new Error('Espera o pausa la cola antes de añadir archivos.');if(this.items.length+files.length>30)throw new Error('La cola admite hasta 30 archivos por sesión.');for(const file of files)this.items.push({id:crypto.randomUUID(),file,status:'queued',progress:0,error:null,analysisId:null});this.emit();}
    pause(){this.pauseRequested=true;this.emit();}
    cancelCurrent(){this.controller?.abort();}
    stop(){this.pauseRequested=true;this.cancelCurrent();this.emit();}
    retry(){if(this.running)return;for(const item of this.items)if(['error','cancelled'].includes(item.status)){item.status='queued';item.error=null;item.progress=0;}this.emit();}
    clearFinished(){if(this.running)return;this.items=this.items.filter(item=>item.status==='queued'||item.unsavedResult);this.emit();}
    async start(){
      if(this.running)return;this.running=true;this.pauseRequested=false;this.emit();
      try{while(!this.pauseRequested){
        const item=this.items.find(item=>item.status==='queued');if(!item)break;this.active=item;this.controller=new AbortController();item.status='running';this.emit();
        try{
          const result=await this.process(item,{signal:this.controller.signal,onProgress:value=>{if(Number.isFinite(value))item.progress=Math.max(item.progress,Math.max(0,Math.min(100,value)));this.emit();}});
          item.analysisId=result.id;item.status='done';item.progress=100;
        }catch(error){item.status=error.name==='AbortError'?'cancelled':'error';item.error=error.message||String(error);}
        this.active=null;this.controller=null;this.emit();
      }}finally{this.running=false;this.active=null;this.controller=null;this.emit();}
    }
  }
  return {Queue};
});
