/* MIT — Avescopio 2.0. Colección de especies, álbum regional, historial y copias de audio en este navegador. */
'use strict';
(function(){
  const V=window.AvescopioVault,useVault=!!(V&&V.available());
  const OTHER='Fuera del conjunto',MONTHS=['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'];
  const copies=new Set(),copyUrls=new Map();
  let thumbs=new Map(),album=null,detailKey=null,filter='all',layout='grid',clearArmed=null,speciesStop=null;

  /* ── Datos ─────────────────────────────────────────── */
  function records(){try{return withFailedEdits(notebook);}catch{return Array.isArray(notebook)?notebook:[];}}
  function dayOf(record){return record.observation_date||String(record.analyzed_at||'').slice(0,10)||'';}
  function isoToday(offset=0){const d=new Date(Date.now()-offset*864e5);return`${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`;}
  function shortDate(iso){if(!/^\d{4}-\d{2}-\d{2}/.test(iso||''))return 'sin fecha';const [y,m,d]=iso.slice(0,10).split('-').map(Number);return`${d} ${MONTHS[m-1]} ${y}`;}
  function dayLabel(record){const day=dayOf(record);if(!day)return 'Sin fecha';if(day===isoToday())return 'Hoy · '+shortDate(day);if(day===isoToday(1))return 'Ayer · '+shortDate(day);return shortDate(day);}
  function hue(text){let h=7;for(const c of String(text))h=(h*31+c.charCodeAt(0))>>>0;return h%360;}
  function isBird(segment){if(segment.reviewed_scientific)return segment.reviewed_scientific!==OTHER;return segment.scientific!==OTHER&&N.labelKind(segment.scientific)==='bird';}
  function nameOf(segment){return segment.reviewed_scientific?(segment.reviewed_common||segment.reviewed_scientific):(segment.common||segment.scientific);}

  // One entry per species: rejected intervals never count; corrections count under the corrected name.
  function index(list=records(),exclude=null){
    const map=new Map();
    for(const record of list){if(record.id===exclude)continue;for(const segment of record.segments||[]){
      if(!isBird(segment)||segment.status==='rejected')continue;
      const scientific=segment.reviewed_scientific||segment.scientific;let e=map.get(scientific);
      if(!e){e={scientific,common:nameOf(segment),items:[],records:new Set(),confirmed:0,pending:0,best:null,firstAt:'',lastAt:'',firstDay:'',lastDay:'',sites:new Set()};map.set(scientific,e);}
      e.items.push({record,segment});e.records.add(record.id);
      if(segment.status==='confirmed')e.confirmed++;else if(segment.status==='pending')e.pending++;
      if(!e.best||segment.score>e.best.segment.score)e.best={record,segment};
      const at=record.analyzed_at||'';if(at){if(!e.firstAt||at<e.firstAt)e.firstAt=at;if(at>e.lastAt)e.lastAt=at;}
      const day=dayOf(record);if(day){if(!e.firstDay||day<e.firstDay)e.firstDay=day;if(day>e.lastDay)e.lastDay=day;}
      if(record.site)e.sites.add(record.site);
    }}
    const all=[...map.values()].sort((a,b)=>(a.firstAt||'~').localeCompare(b.firstAt||'~')||a.common.localeCompare(b.common,'es'));
    all.forEach((e,i)=>{e.number=i+1;});return all;
  }
  async function loadAlbum(){
    if(album)return album;
    try{const response=await fetch('models/custom/head.json');if(!response.ok)throw new Error();const head=await response.json();album=(head.labels||[]).filter(l=>l.scientific&&l.scientific!==OTHER).map((l,i)=>({scientific:l.scientific,common:l.common,n:i+1}));}catch{album=[];}
    return album;
  }

  /* ── Piezas visuales ───────────────────────────────── */
  function markSvg(className='sp-mark'){const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),use=document.createElementNS('http://www.w3.org/2000/svg','use');svg.setAttribute('class',className);svg.setAttribute('aria-hidden','true');use.setAttribute('href','#mark');svg.append(use);return svg;}
  function thumbFor(record,scientific){return thumbs.get(`${record.id}|${scientific}`);}
  const pad=n=>String(n).padStart(2,'0');
  function slotOf(scientific){return (album||[]).find(a=>a.scientific===scientific)||null;}
  function count(n,one,many){return `${n} ${n===1?one:many}`;}
  // Sonogram of the best interval, or the mark on the species colour when there is no picture yet.
  function stampArt(e){
    const box=element('span','c-art'),src=e&&e.best&&thumbFor(e.best.record,e.best.segment.scientific);
    if(src){const img=element('img');img.src=src;img.alt='';img.loading='lazy';box.append(img);box.classList.add('has-thumb');}
    else box.append(markSvg('c-art-mark'));
    return box;
  }
  function stampFace(a,e,box){
    box.style.setProperty('--h',hue(a.scientific));
    box.append(element('span','no',a.n?'N.º '+pad(a.n):''));
    if(e){
      if(e.confirmed)box.append(element('span','cnt','×'+e.records.size));else{const q=element('span','q','?');q.title='Por confirmar';box.append(q);}
      box.append(stampArt(e),element('b','',e.common));
    }else{const ghost=element('span','ghost');ghost.append(markSvg('ghost-mark'));box.append(ghost,element('b','',a.common),element('em','sci',a.scientific));}
    return box;
  }
  // One album slot: the stamp when the species is in the collection, its name in grey when it is still missing.
  function stamp(a,e,{mini=false}={}){
    const box=stampFace(a,e,element(mini?'span':'button','c-card'+(e?'':' off')));
    if(!mini){
      box.type='button';box.addEventListener('click',()=>openDetail(a.scientific));
      box.setAttribute('aria-label',e?`${a.n?'N.º '+a.n+'. ':''}${e.common}. ${count(e.records.size,'registro','registros')}. ${e.confirmed?'Confirmada':'Por confirmar'}.`:`${a.n?'N.º '+a.n+'. ':''}${a.common}, aún no la tienes.`);
    }
    return box;
  }
  function row(a,e){
    const button=element('button','c-row'+(e?'':' off'));button.type='button';button.addEventListener('click',()=>openDetail(a.scientific));
    let pic;if(e)pic=stampArt(e);else{pic=element('span','ghostbox');pic.append(markSvg('ghost-mark'));}
    pic.style.setProperty('--h',hue(a.scientific));
    const text=element('span','c-row-text');text.append(element('strong','',e?e.common:a.common));if(!e)text.append(element('em','sci',a.scientific));
    text.append(element('small','',`${a.n?'N.º '+pad(a.n)+' · ':''}${e?`${count(e.records.size,'registro','registros')} · ${e.lastDay?shortDate(e.lastDay):'sin fecha'}`:'Aún no la tienes'}`));
    if(e&&!e.confirmed)text.append(element('span','tag-q','Por confirmar'));
    button.append(pic,text);return button;
  }
  function seal(e){return element('span','sp-seal'+(e.confirmed?' ok':''),e.confirmed?'✓ Confirmada':'Por confirmar');}
  function stat(value,label){const box=element('div','stat');box.append(element('strong','',String(value)),element('small','',label));return box;}
  function ring(have,total,box=element('div','ring')){box.style.setProperty('--p',total?have/total:0);const label=element('span','',String(have));label.append(element('small','','/'+total));box.replaceChildren(label);box.setAttribute('aria-hidden','true');return box;}

  /* ── Vista Mis aves: el álbum regional y las otras aves ─ */
  function renderCollection(){
    const all=index(),found=new Map(all.map(e=>[e.scientific,e]));$('collection-count').textContent=all.length;
    const regional=!!(album&&album.length),slots=regional?album:all.map(e=>({scientific:e.scientific,common:e.common,n:null}));
    const inAlbum=new Set(slots.map(a=>a.scientific)),others=all.filter(e=>!inAlbum.has(e.scientific)),have=slots.filter(a=>found.has(a.scientific)).length;
    $('collection-sub').textContent=regional?`${have} de ${slots.length} estampas${have<slots.length?` · te faltan ${slots.length-have}`:''}${others.length?` · ${count(others.length,'otra ave','otras aves')}`:''}`:(all.length?count(all.length,'especie','especies'):'');
    $('collection-ring').hidden=!regional;if(regional)ring(have,slots.length,$('collection-ring'));
    const empty=!regional&&!all.length;$('collection-empty').hidden=!empty;$('collection-tools').hidden=empty;
    $('collection-filter').querySelector('[data-filter="missing"]').hidden=!regional;if(!regional&&filter==='missing')filter='all';
    for(const b of $('collection-filter').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.filter===filter));
    const layoutButton=$('collection-layout');layoutButton.setAttribute('aria-label',layout==='grid'?'Ver como lista':'Ver como cuadrícula');layoutButton.querySelector('use').setAttribute('href',layout==='grid'?'#i-list':'#i-grid');
    const wanted=e=>filter==='found'?!!e:filter==='missing'?!e:filter==='pending'?!!(e&&!e.confirmed):true;
    const shown=slots.filter(a=>wanted(found.get(a.scientific))),grid=$('collection-grid');
    grid.className=layout==='grid'?'c-grid':'c-list';
    grid.replaceChildren(...shown.map(a=>(layout==='grid'?stamp:row)(a,found.get(a.scientific))));
    if(!empty&&!shown.length)grid.append(element('p','hint c-none',{found:'Aún no tienes estampas. Escucha o sube un audio para encontrar la primera.',missing:'Ya tienes todas las estampas del álbum.',pending:'Nada por revisar: ya confirmaste todas tus aves.'}[filter]||'No hay aves aquí.'));
    const extra=others.filter(e=>filter==='pending'?!e.confirmed:filter!=='missing');
    $('collection-others').hidden=!extra.length;
    $('others-chips').replaceChildren(...extra.map(e=>{const chip=element('button','b-chip');chip.type='button';chip.style.setProperty('--h',hue(e.scientific));chip.append(element('span','',e.common),element('small','','×'+e.records.size));if(!e.confirmed){const q=element('span','qm','?');q.title='Por confirmar';chip.append(q);}chip.title=`${e.scientific} · ver su ficha`;chip.addEventListener('click',()=>openDetail(e.scientific));return chip;}));
    if(detailKey){const e=found.get(detailKey),a=slotOf(detailKey);if(e)fillDetail(e);else if(a)fillMissing(a);else closeDetail();}
  }
  function show(name){const button=document.querySelector(`.tabs .nav[data-view="${name}"]`);if(button&&button.getAttribute('aria-current')!=='page')button.click();}
  function openDetail(scientific){
    show('collection');const e=index().find(x=>x.scientific===scientific),a=slotOf(scientific);if(!e&&!a)return;
    detailKey=scientific;if(e)fillDetail(e);else fillMissing(a);$('collection-main').hidden=true;$('species-detail').hidden=false;window.scrollTo(0,0);$('species-back').focus({preventScroll:true});
  }
  function closeDetail(){detailKey=null;$('species-detail').hidden=true;$('collection-main').hidden=false;$('species-player').pause();$('species-player-wrap').hidden=true;}
  function fillDetail(e){
    const body=$('species-detail-body');body.replaceChildren();
    const hero=element('div','sd-hero'),titles=element('div','sd-titles');
    const a=slotOf(e.scientific);titles.append(element('span','sp-no',a?`N.º ${pad(a.n)} del álbum regional`:(album&&album.length?'Otras aves · fuera del álbum regional':'')),element('h1','',e.common),element('em','sd-sci',e.scientific));
    const actions=element('div','sd-actions');
    const best=element('button','btn btn-primary','▷ Escuchar su mejor canto');best.type='button';best.disabled=!canPlay(e.best.record);best.addEventListener('click',()=>playItem(e.best));
    actions.append(best,seal(e));if(typeof xenoCantoLink==='function')actions.append(xenoCantoLink(e.scientific));
    titles.append(actions);if(!canPlay(e.best.record))titles.append(element('small','sd-note','No hay copia del audio de su mejor registro en este navegador.'));
    const big=stampFace(a||{scientific:e.scientific,common:e.common,n:null},e,element('div','c-card sd-stamp'));big.setAttribute('aria-hidden','true');
    hero.append(big,titles);body.append(hero);
    const stats=element('div','sd-stats');stats.append(stat(e.records.size,e.records.size===1?'salida':'salidas'),stat(e.best.segment.score.toFixed(2),'mejor puntaje'),stat(shortDate(e.firstDay),'primera vez'),stat(e.items.length,e.items.length===1?'intervalo':'intervalos'),stat(e.confirmed,e.confirmed===1?'confirmado':'confirmados'),stat(shortDate(e.lastDay),'última vez'));body.append(stats);
    body.append(element('p','sd-sites',e.sites.size?'Sitios: '+[...e.sites].join(' · '):'Sin sitio registrado. Puedes anotarlo en «Datos de la grabación» antes de escuchar.'));
    body.append(element('h2','sd-list-title','Dónde y cuándo la oíste'));
    const list=element('div','sd-list');
    const items=[...e.items].sort((a,b)=>dayOf(b.record).localeCompare(dayOf(a.record))||(b.record.analyzed_at||'').localeCompare(a.record.analyzed_at||'')||a.segment.start-b.segment.start);
    for(const item of items.slice(0,200)){
      const row=element('div','sd-row');row.dataset.status=item.segment.status;
      const where=element('div','sd-where');where.append(element('strong','',item.record.site||item.record.file),element('small','',`${shortDate(dayOf(item.record))} · ${fmt(item.segment.start)}–${fmt(item.segment.end)} · puntaje ${item.segment.score.toFixed(2)}`));
      const state=element('span','status-pill',{confirmed:'Confirmada',pending:'Por revisar',uncertain:'No concluyente'}[item.segment.status]||'');state.dataset.status=item.segment.status;
      const play=element('button','btn-mini','▷');play.type='button';play.setAttribute('aria-label',`Escuchar ${e.common} en ${item.record.site||item.record.file}, ${fmt(item.segment.start)}`);play.disabled=!canPlay(item.record);play.title=play.disabled?'Sin copia del audio en este navegador':'Escuchar';play.addEventListener('click',()=>playItem(item));
      const open=element('button','link-btn','Ver salida');open.type='button';open.addEventListener('click',()=>goToRecord(item.record));
      row.append(play,where,state,open);list.append(row);
    }
    if(items.length>200)list.append(element('p','hint',`Se muestran los 200 intervalos más recientes de ${items.length}.`));
    body.append(list);
  }

  function fillMissing(a){
    const body=$('species-detail-body');body.replaceChildren();$('species-player-wrap').hidden=true;
    const hero=element('div','sd-hero'),titles=element('div','sd-titles'),big=stampFace(a,null,element('div','c-card off sd-stamp'));big.setAttribute('aria-hidden','true');
    titles.append(element('span','sp-no',`N.º ${pad(a.n)} del álbum regional`),element('h1','',a.common),element('em','sd-sci',a.scientific),element('p','sd-missing','Aún no la tienes. Cuando Avescopio reconozca su canto en una de tus grabaciones, su estampa se llenará aquí.'));
    if(typeof xenoCantoLink==='function'){const actions=element('div','sd-actions'),link=xenoCantoLink(a.scientific);link.textContent='Escuchar su canto en Xeno-canto ↗';actions.append(link);titles.append(actions);}
    hero.append(big,titles);body.append(hero);
  }

  /* ── Audio guardado ────────────────────────────────── */
  function canPlay(record){const sha=record.audio_sha256;return !!sha&&(copies.has(sha)||(sha===audioSha256&&!!audioUrl));}
  async function copyFor(sha){
    if(!sha)return null;
    if(sha===audioSha256&&audioUrl&&file)return {file,url:audioUrl,sha256:sha};
    if(copyUrls.has(sha))return copyUrls.get(sha);
    if(!useVault||!copies.has(sha))return null;
    try{const row=await V.getAudio(sha);if(!row)return null;const copy=new File([row.blob],row.name||'audio',{type:row.type||row.blob.type||''}),source={file:copy,url:URL.createObjectURL(copy),sha256:sha};copyUrls.set(sha,source);return source;}catch{return null;}
  }
  async function playItem({record,segment}){
    const source=await copyFor(record.audio_sha256),player=$('species-player');
    if(!source){$('species-player-name').textContent='Este registro no tiene copia del audio en este navegador.';$('species-player-wrap').hidden=false;return;}
    $('audio-player').pause();$('notebook-player').pause();if(player.getAttribute('src')!==source.url)player.src=source.url;
    $('species-player-name').textContent=`${nameOf(segment)} · ${record.site||record.file} · ${fmt(segment.start)}–${fmt(segment.end)}`;$('species-player-wrap').hidden=false;speciesStop=segment.end;
    try{player.currentTime=segment.start;await player.play();}catch(error){$('species-player-name').textContent='No se pudo reproducir: '+error.message;}
  }
  $('species-player').addEventListener('timeupdate',()=>{const p=$('species-player');if(speciesStop!==null&&p.currentTime>=speciesStop){p.pause();speciesStop=null;}});
  async function playWhole(record){
    const source=await copyFor(record.audio_sha256),player=$('notebook-player');if(!source){notebookMessage('Este registro no tiene copia del audio en este navegador.',true);return;}
    $('audio-player').pause();$('species-player').pause();if(player.getAttribute('src')!==source.url)player.src=source.url;
    $('notebook-player-name').textContent=`${record.site||'Sitio sin especificar'} · ${record.file}`;$('notebook-player-wrap').hidden=false;
    try{player.currentTime=0;await player.play();}catch(error){notebookMessage('No se pudo reproducir: '+error.message,true);}
  }
  function goToRecord(record){
    show('notebook');$('notebook-search').value=record.file;$('notebook-filter').value='all';$('notebook-project').value='';$('notebook-search').dispatchEvent(new Event('input'));
    const target=document.querySelector(`#notebook-list [data-record-id="${CSS.escape(record.id)}"]`);
    if(target){const details=target.querySelector('details');if(details&&!details.open)details.open=true;target.scrollIntoView?.({block:'start'});}
  }

  // After a saved analysis: keep a copy of the original audio and draw one sonogram per species.
  async function keep(output,source,samples){
    if(!useVault||!output||!output.audio_sha256||!source)return;
    try{if(!copies.has(output.audio_sha256)){await V.putAudio(output.audio_sha256,source,source.name);copies.add(output.audio_sha256);V.persist();}}
    catch(error){if(typeof notice==='function')notice('El análisis se guardó, pero no la copia del audio: '+error.message,true);}
    try{await drawThumbs(output,samples,source);}catch{}
    refresh(true);renderVault();
  }
  async function drawThumbs(output,samples,source){
    if(!window.AvescopioVisor)return;
    // Batch analyses hand their samples to the worker, so decode the kept copy again when needed.
    if((!samples||!samples.length)&&source&&window.AvescopioAudio){try{samples=(await window.AvescopioAudio.decode(source)).pcm;}catch{return;}}
    if(!samples||!samples.length)return;
    const best=new Map();for(const s of output.segments){if(!isBird(s))continue;const current=best.get(s.scientific);if(!current||s.score>current.score)best.set(s.scientific,s);}
    if(!best.size)return;
    const host=element('div');host.setAttribute('aria-hidden','true');host.style.cssText='position:fixed;left:-10000px;top:0;width:300px;height:124px;pointer-events:none';
    const canvas=document.createElement('canvas');canvas.style.cssText='display:block;width:300px;height:124px';host.append(canvas);document.body.append(host);
    const total=samples.length/48000;
    try{for(const [scientific,s] of best){
      const span=Math.min(6,Math.max(3,s.end-s.start+1)),mid=(s.start+s.end)/2;let start=Math.max(0,mid-span/2);const end=Math.min(total,start+span);start=Math.max(0,end-span);
      if(!window.AvescopioVisor.render(canvas,samples,{start,end}))continue;
      const key=`${output.id}|${scientific}`,data=canvas.toDataURL('image/webp',.8);if(!data.startsWith('data:image'))continue;
      thumbs.set(key,data);await V.putThumb(key,data);await new Promise(resolve=>setTimeout(resolve,0));
    }}finally{host.remove();}
  }
  async function renderVault(){
    const status=$('vault-status'),clear=$('vault-clear');
    if(!useVault){status.textContent='Este navegador no permite guardar copias de audio. Para escuchar un registro, vincula su archivo original.';clear.hidden=true;return;}
    try{const bytes=await V.audioBytes();status.textContent=copies.size?`Copias guardadas en este navegador: ${copies.size} ${copies.size===1?'grabación':'grabaciones'} · ${(bytes/1048576).toFixed(1)} MB. No van incluidas en el respaldo JSON.`:'Cada grabación analizada se guarda aquí como copia, para que puedas volver a escucharla sin buscar el archivo.';clear.hidden=!copies.size;}
    catch(error){status.textContent=error.message;}
  }
  $('vault-clear').addEventListener('click',async()=>{
    const button=$('vault-clear');
    if(!clearArmed){button.textContent='¿Borrar todas las copias? Toca otra vez';button.classList.add('armed');clearArmed=setTimeout(()=>{clearArmed=null;button.textContent='Borrar copias de audio';button.classList.remove('armed');},6000);return;}
    clearTimeout(clearArmed);clearArmed=null;button.textContent='Borrar copias de audio';button.classList.remove('armed');
    try{await V.clearAudio();copies.clear();for(const source of copyUrls.values())URL.revokeObjectURL(source.url);copyUrls.clear();notebookMessage('Copias de audio borradas. Los registros y sus resultados se conservan.');}catch(error){notebookMessage(error.message,true);}
    renderVault();refresh(true);
  });

  /* ── Bitácora: aves de cada registro ───────────────── */
  function decorateEntry(cardElement,entry){
    const species=new Map();
    for(const s of entry.segments){if(!isBird(s)||s.status==='rejected')continue;const scientific=s.reviewed_scientific||s.scientific,current=species.get(scientific)||{common:nameOf(s),confirmed:false,best:s};if(s.status==='confirmed')current.confirmed=true;if(s.score>current.best.score)current.best=s;species.set(scientific,current);}
    const block=element('div','entry-birds');let top=null;for(const value of species.values())if(!top||value.best.score>top.best.score)top=value;
    const src=top&&thumbFor(entry,top.best.scientific);
    if(src){const img=element('img','entry-thumb');img.src=src;img.alt='';img.loading='lazy';block.append(img);}
    const side=element('div','entry-side'),chips=element('div','bird-chips');
    if(species.size)for(const [scientific,value] of species){const chip=element('button','bird-chip');chip.type='button';chip.style.setProperty('--h',hue(scientific));chip.append(element('i'),element('span','',value.common));if(value.confirmed)chip.append(element('b','','✓'));chip.title=`${scientific} · ver en tu colección`;chip.addEventListener('click',()=>openDetail(scientific));chips.append(chip);}
    else chips.append(element('span','bird-none',entry.segments.length?'Sólo sonidos o detecciones descartadas':'Sin aves detectadas'));
    side.append(chips);
    if(canPlay(entry)){const play=element('button','btn-mini play-whole','▷ Escuchar grabación');play.type='button';play.addEventListener('click',()=>playWhole(entry));side.append(play);}
    else if(entry.audio_sha256)side.append(element('small','no-copy','Sin copia del audio en este navegador'));
    block.append(side);cardElement.firstElementChild.after(block);
  }

  /* ── Inicio: tus aves y la última salida ─────────────── */
  function duration(seconds){const t=Math.max(0,Math.round(Number(seconds)||0));return `${Math.floor(t/60)}:${String(t%60).padStart(2,'0')}`;}
  function renderHome(all){
    const box=$('home-collection');box.replaceChildren();
    const found=new Map(all.map(e=>[e.scientific,e])),regional=!!(album&&album.length),have=regional?album.filter(a=>found.has(a.scientific)).length:0;
    const others=regional?all.filter(e=>!album.some(a=>a.scientific===e.scientific)).length:0,pending=all.filter(e=>!e.confirmed).length;
    const birds=element('button','ac-card');birds.type='button';birds.addEventListener('click',()=>show('collection'));
    const head=element('span','ac-h');if(regional)head.append(ring(have,album.length));
    const titles=element('span','ac-titles');
    titles.append(element('span','eyebrow-s','Tus aves'),element('strong','',regional?`${have} de ${album.length} estampas`:count(all.length,'especie','especies')),element('small','',[pending?`${pending} por confirmar`:'',others?count(others,'otra ave','otras aves'):''].filter(Boolean).join(' · ')||(all.length?'Toca para ver tu álbum':'Aún no tienes aves')));
    head.append(titles,chevron());birds.append(head);
    const recent=[...all].sort((a,b)=>b.lastAt.localeCompare(a.lastAt)).filter(e=>!regional||slotOf(e.scientific)).slice(0,4);
    if(recent.length){const minis=element('span','minis');minis.append(...recent.map(e=>stamp(slotOf(e.scientific)||{scientific:e.scientific,common:e.common,n:null},e,{mini:true})));birds.append(minis);}
    else birds.append(element('span','minis-empty','Aquí verás tus últimas estampas.'));
    box.append(birds);
    const list=records(),last=list.length?[...list].sort((a,b)=>String(b.analyzed_at||'').localeCompare(String(a.analyzed_at||'')))[0]:null;
    if(last){
      const names=[...new Map(last.segments.filter(s=>isBird(s)&&s.status!=='rejected').map(s=>[s.reviewed_scientific||s.scientific,nameOf(s)])).values()];
      const card=element('button','ac-card ac-last');card.type='button';card.addEventListener('click',()=>goToRecord(last));
      const h=element('span','ac-h'),t=element('span','ac-titles');
      t.append(element('span','eyebrow-s','Última salida'),element('strong','',`${dayLabel(last).split(' · ')[0]}${last.observation_time?', '+last.observation_time:''}`),element('small','',`${last.site||'Sin sitio'} · ${duration(last.duration)}`));
      h.append(t,chevron());card.append(h);
      let top=null;for(const s of last.segments){if(!isBird(s)||s.status==='rejected')continue;if(!top||s.score>top.score)top=s;}
      const src=top&&thumbFor(last,top.scientific);if(src){const img=element('img','ac-sono');img.src=src;img.alt='';img.loading='lazy';card.append(img);}
      card.append(element('span','names',names.length?names.join(' · '):(last.segments.length?'Sólo sonidos o detecciones descartadas':'Sin aves')));
      box.append(card);
    }
  }
  function chevron(){const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),use=document.createElementNS('http://www.w3.org/2000/svg','use');svg.setAttribute('class','chev');svg.setAttribute('aria-hidden','true');use.setAttribute('href','#i-next');svg.append(use);return svg;}

  function refresh(withNotebook=false){
    const all=index();$('collection-count').textContent=all.length;renderHome(all);
    if(!$('collection-view').hidden)renderCollection();
    if(withNotebook&&!$('notebook-view').hidden&&typeof renderNotebook==='function')renderNotebook();
  }
  document.addEventListener('avescopio-records',()=>refresh());
  $('species-back').addEventListener('click',()=>{closeDetail();renderCollection();});
  $('collection-filter').addEventListener('click',event=>{const button=event.target.closest('button[data-filter]');if(!button)return;filter=button.dataset.filter;renderCollection();});
  $('collection-layout').addEventListener('click',()=>{layout=layout==='grid'?'list':'grid';renderCollection();});
  $('collection-start').addEventListener('click',()=>show('analysis'));

  window.AvescopioCollection={numberOf:scientific=>slotOf(scientific)?.n||null,hasAlbum:()=>!!(album&&album.length),show(){closeDetail();renderCollection();},render:renderCollection,keep,decorateEntry,dayLabel,openDetail,hasCopy:sha=>copies.has(sha),copyFor,knownSpecies:exclude=>new Set(index(records(),exclude).map(e=>e.scientific))};

  refresh();
  (async()=>{
    if(useVault){try{for(const key of await V.audioKeys())copies.add(key);thumbs=await V.thumbs();}catch{}}
    await loadAlbum();refresh(true);renderVault();
  })();
})();
