/* MIT — Avescopio 2.0. Datos de la grabación, modo de varios audios, herramientas de Salidas y atajo de espacio. No guarda nada. */
'use strict';
(function(){
  const $=id=>document.getElementById(id);
  const more=$('more-options'),advanced=$('advanced-options');
  more.addEventListener('click',()=>{const open=advanced.hidden;advanced.hidden=!open;more.setAttribute('aria-expanded',String(open));more.textContent=open?'Menos opciones':'Más opciones';});

  $('brand-home').addEventListener('click',()=>document.querySelector('.tabs .nav[data-view="analysis"]').click());

  // «Datos de la grabación» se abre como hoja desde la etiqueta del sitio.
  const sheet=$('settings-sheet'),backdrop=$('sheet-backdrop'),chip=$('site-chip');
  let opener=null;
  function openSheet(from){opener=from||null;sheet.classList.add('open');backdrop.hidden=false;chip.setAttribute('aria-expanded','true');document.documentElement.classList.add('sheet-open');setTimeout(()=>$('site-name').focus({preventScroll:true}),60);}
  function closeSheet(){if(!sheet.classList.contains('open'))return;sheet.classList.remove('open');backdrop.hidden=true;chip.setAttribute('aria-expanded','false');document.documentElement.classList.remove('sheet-open');try{opener?.focus({preventScroll:true});}catch{}}
  chip.addEventListener('click',()=>sheet.classList.contains('open')?closeSheet():openSheet(chip));
  $('settings-close').addEventListener('click',closeSheet);backdrop.addEventListener('click',closeSheet);
  document.addEventListener('click',event=>{const trigger=event.target.closest&&event.target.closest('[data-open-settings]');if(trigger)openSheet(trigger);});
  sheet.addEventListener('keydown',event=>{if(event.key==='Escape'){event.preventDefault();closeSheet();}});
  function syncChip(){const site=$('site-name').value.trim();$('site-chip-text').textContent=site||'Sin sitio';chip.classList.toggle('empty',!site);}
  $('site-name').addEventListener('input',syncChip);syncChip();

  const workspace=$('workspace');
  function setMode(mode){
    workspace.dataset.mode=mode;
    if(mode==='single'&&typeof ensureVisorSize==='function')ensureVisorSize();
    (mode==='batch'?$('batch-title'):$('capture-title')).scrollIntoView?.({behavior:'smooth',block:'start'});
  }
  $('mode-batch').addEventListener('click',()=>setMode('batch'));$('mode-single').addEventListener('click',()=>setMode('single'));

  const tools=$('nb-tools'),toggle=$('nb-tools-toggle');
  toggle.addEventListener('click',()=>{const open=tools.hidden;tools.hidden=!open;toggle.setAttribute('aria-expanded',String(open));});

  // Space toggles playback while reviewing, unless the focus is on a control that uses the key.
  document.addEventListener('keydown',event=>{
    if(event.code!=='Space'||event.repeat||event.ctrlKey||event.metaKey||event.altKey)return;
    const target=event.target;if(target&&target.closest&&target.closest('input,select,textarea,button,a,audio,label,summary,[contenteditable]'))return;
    if($('analysis-view').hidden||workspace.dataset.mode!=='single'||!$('listen-overlay').hidden)return;
    const player=$('audio-player');if(!player.getAttribute('src'))return;
    event.preventDefault();if(player.paused)player.play().catch(()=>{});else player.pause();
  });
})();
