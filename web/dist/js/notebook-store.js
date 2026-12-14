/* MIT — Serialized notebook transactions. Web Locks coordinate same-origin tabs. */
(function(root,factory){const api=factory(root);if(typeof module==='object'&&module.exports)module.exports=api;else root.AvescopioStore=api;})(typeof globalThis!=='undefined'?globalThis:this,function(root){
  'use strict';
  class Store{
    constructor({normalize,getStorage=()=>root.localStorage,locks=root.navigator?.locks,key='avescopio.notebook.v1'}={}){this.normalize=normalize;this.getStorage=getStorage;this.locks=locks;this.key=key;this.tail=Promise.resolve();}
    read(){const raw=this.getStorage().getItem(this.key);return this.normalize(JSON.parse(raw||'[]'));}
    transact(change){
      const run=()=>{const records=this.read(),value=change(records),normalized=this.normalize(records);this.getStorage().setItem(this.key,JSON.stringify(normalized));return {records:normalized,value};};
      const pending=this.tail.then(()=>this.locks?.request?this.locks.request(this.key,{mode:'exclusive'},run):run());
      this.tail=pending.catch(()=>{});return pending;
    }
  }
  return {Store};
});
