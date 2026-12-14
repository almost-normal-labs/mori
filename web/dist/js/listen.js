/* MIT — Avescopio 2.0. Pantalla de escucha: graba, identifica y revela cada especie como estampa.
   Todo ocurre en este dispositivo; el sonograma en vivo sólo lee el micrófono mientras se graba. */
'use strict';
(function(){
  const get=id=>document.getElementById(id);
  const overlay=get('listen-overlay'),actions=get('lo-actions'),live=get('lo-live'),reveal=get('lo-reveal');
  const OTHER='Fuera del conjunto';
  const STOPS=[[0,[6,16,12]],[.25,[15,40,29]],[.45,[22,90,64]],[.65,[45,160,112]],[.82,[150,212,92]],[1,[240,252,214]]];
  const LUT=[];for(let i=0;i<256;i++){const v=i/255;let j=1;while(j<STOPS.length-1&&STOPS[j][0]<v)j++;const [a,ca]=STOPS[j-1],[b,cb]=STOPS[j],t=(v-a)/(b-a||1);LUT.push(`rgb(${ca.map((c,k)=>Math.round(c+(cb[k]-c)*t)).join(',')})`);}
  let flow=null,phase=null,meter=null,clock=null,started=0,watch=null,cards=[],step=0,lastFocus=null;

  /* ── Estado de la pantalla principal ─────────────── */
  const panel=document.querySelector('.capture-panel');
  function greeting(){const h=new Date().getHours();return h<5?'Buenas noches':h<12?'Buenos días':h<19?'Buenas tardes':'Buenas noches';}
  // Idle: greeting and the big question. With an audio loaded, the label next to the dot says what happened.
  function homeState(state,text){panel.dataset.state=state;get('capture-title').textContent=text;get('listen-greeting').textContent=state==='idle'?greeting():text;}
  function syncHome(){
    if(get('audio-details').hidden){homeState('idle','¿Qué está cantando?');return;}
    if(typeof report!=='undefined'&&report)homeState('done',report.segments.some(s=>N.labelKind(s.scientific)==='bird')?'Salida guardada':'Sin aves reconocidas');
    else homeState('ready','Audio listo');
  }
  new MutationObserver(syncHome).observe(get('audio-details'),{attributes:true,attributeFilter:['hidden']});

  /* ── Fondo del escenario vacío ───────────────────── */
  function drawIdle(){
    const canvas=get('stage-canvas');if(!canvas||!canvas.clientWidth)return;
    try{
      const dpr=Math.min(2,window.devicePixelRatio||1),w=Math.round(canvas.clientWidth*dpr),h=Math.round(canvas.clientHeight*dpr);canvas.width=w;canvas.height=h;
      const g=canvas.getContext('2d');if(!g||!g.fillRect)return;g.fillStyle=LUT[0];g.fillRect(0,0,w,h);
      let seed=7;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647;};
      for(let i=0;i<w*h/220;i++){const y=h*(1-Math.pow(rnd(),1.8)),x=rnd()*w;g.fillStyle=LUT[24+Math.floor(rnd()*rnd()*70)];g.fillRect(x,y,1.5*dpr,1.5*dpr);}
      g.fillStyle='rgba(181,230,85,.07)';for(const f of [.25,.5,.75])g.fillRect(0,Math.round(h*f),w,1);
    }catch{}
  }

  /* ── Capa de escucha ─────────────────────────────── */
  function button(label,kind,onClick){const b=document.createElement('button');b.type='button';b.className='lo-btn '+kind;b.textContent=label;b.addEventListener('click',onClick);return b;}
  function open(){if(!overlay.hidden)return;lastFocus=document.activeElement;overlay.hidden=false;document.documentElement.classList.add('lo-open');}
  function close(){stopMeter();clearInterval(clock);clock=null;clearInterval(watch);watch=null;overlay.hidden=true;overlay.dataset.phase='';phase=null;flow=null;document.documentElement.classList.remove('lo-open');try{lastFocus?.focus?.({preventScroll:true});}catch{}}
  function setPhase(name,{eyebrow='',title='',text='',buttons=[]}={}){
    phase=name;overlay.dataset.phase=name;get('lo-eyebrow').textContent=eyebrow;get('lo-title').textContent=title;get('lo-text').textContent=text;
    get('lo-clock').hidden=name!=='recording';live.hidden=name!=='recording';get('lo-progress').hidden=name!=='working';get('lo-radar').hidden=name==='reveal'||name==='summary';reveal.hidden=name!=='reveal'&&name!=='summary';
    actions.replaceChildren(...buttons);if(name!=='recording'){stopMeter();clearInterval(clock);clock=null;}
    if(name!=='working'){clearInterval(watch);watch=null;}
    requestAnimationFrame(()=>actions.querySelector('.primary')?.focus({preventScroll:true}));
  }
  function working(text){
    setPhase('working',{title:'Identificando aves…',text,buttons:[button('Cancelar','ghost',cancelWork)]});
    const bar=get('lo-progress').firstElementChild;bar.style.width='0%';
    clearInterval(watch);watch=setInterval(()=>{const value=Number(get('analysis-progress').value)||0,label=get('progress-text').textContent;bar.style.width=`${Math.max(4,value)}%`;if(label&&busy)get('lo-text').textContent=label;},250);
  }
  function failed(message){setPhase('error',{title:'No se pudo terminar',text:message||'Algo falló. Inténtalo de nuevo.',buttons:[button('Cerrar','primary',close)]});}
  function cancelWork(){if(busy&&!get('cancel-btn').hidden)get('cancel-btn').click();close();}

  /* ── Grabación ───────────────────────────────────── */
  function recordingPhase(){
    open();flow='record';started=Date.now();
    setPhase('recording',{title:'Escuchando…',text:'Apunta el teléfono hacia donde cantan. Toca «Terminar» cuando quieras.',buttons:[button('Cancelar','ghost',()=>stopRecording(true)),button('Terminar','primary',()=>stopRecording(false))]});
    clearInterval(clock);const tick=()=>{const s=Math.floor((Date.now()-started)/1000);get('lo-clock').textContent=`${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`;};tick();clock=setInterval(tick,500);
  }
  function startMeter(stream){
    stopMeter();
    try{
      const Ctx=window.AudioContext||window.webkitAudioContext;if(!Ctx||!stream)return;const ctx=new Ctx();if(typeof ctx.createMediaStreamSource!=='function'){ctx.close?.();return;}
      const source=ctx.createMediaStreamSource(stream),analyser=ctx.createAnalyser();analyser.fftSize=1024;analyser.smoothingTimeConstant=0;source.connect(analyser);
      const freq=new Uint8Array(analyser.frequencyBinCount),wave=new Uint8Array(analyser.fftSize),g=live.getContext('2d'),core=document.querySelector('.radar-core');
      const dpr=Math.min(2,window.devicePixelRatio||1);live.width=Math.max(200,Math.round(live.clientWidth*dpr));live.height=Math.max(60,Math.round(live.clientHeight*dpr));
      g.fillStyle=LUT[0];g.fillRect(0,0,live.width,live.height);
      const maxBin=Math.min(freq.length-1,Math.round(12000/(ctx.sampleRate/analyser.fftSize))),col=Math.max(2,Math.round(2*dpr));
      const draw=()=>{
        analyser.getByteFrequencyData(freq);analyser.getByteTimeDomainData(wave);
        const W=live.width,H=live.height;g.drawImage(live,-col,0);
        for(let y=0;y<H;y+=2){const bin=Math.round((1-y/H)*maxBin),v=Math.min(255,Math.round(Math.pow(freq[bin]/255,1.4)*255));g.fillStyle=LUT[v];g.fillRect(W-col,y,col,2);}
        let sum=0;for(const v of wave){const d=(v-128)/128;sum+=d*d;}const level=Math.min(1,Math.sqrt(sum/wave.length)*4);core?.style.setProperty('--level',level.toFixed(3));
        meter.frame=requestAnimationFrame(draw);
      };
      meter={ctx,source,frame:requestAnimationFrame(draw)};
    }catch{meter=null;}
  }
  function stopMeter(){if(!meter)return;cancelAnimationFrame(meter.frame);try{meter.source.disconnect();meter.ctx.close();}catch{}meter=null;document.querySelector('.radar-core')?.style.removeProperty('--level');}
  document.addEventListener('avescopio-recording',({detail})=>{
    if(detail.state==='started'){recordingPhase();startMeter(detail.stream);}
    else if(detail.state==='stopped'){if(flow==='record')working('Preparando el audio…');}
    else if(detail.state==='discarded'){close();}
    else if(detail.state==='error'){if(phase)failed(detail.message);}
  });

  /* ── Audio listo → identificar ───────────────────── */
  document.addEventListener('avescopio-audio',({detail})=>{
    if(!flow)return;
    if(!detail.ok){failed(detail.message);return;}
    working('Cargando el modelo…');
    setTimeout(()=>{get('analyze-btn').click();if(!busy)failed(get('message').textContent||'No se pudo empezar el análisis.');},0);
  });
  document.addEventListener('avescopio-analysis',({detail})=>{
    if(!flow||phase!=='working')return;
    if(detail.state==='done')showReveal();
    else if(detail.state==='cancelled')close();
    else failed(detail.message);
  });
  function quickStart(kind){open();flow=kind;working('Preparando el audio…');}
  get('quick-file').addEventListener('change',async event=>{
    const input=event.target,chosen=input.files&&input.files[0];input.value='';if(!chosen)return;
    if(mediaLocked()){notice('Espera a que termine el análisis actual.',true);return;}
    quickStart('upload');const ok=await loadAudio(chosen);if(ok===false&&phase==='working'&&flow)failed(get('message').textContent);
  });
  get('example-btn').addEventListener('click',()=>{if(!mediaLocked()&&!reportNeedsRescue)quickStart('example');});

  /* ── Revelación de especies ──────────────────────── */
  function hue(text){let h=7;for(const c of String(text))h=(h*31+c.charCodeAt(0))>>>0;return h%360;}
  function speciesOf(result){
    const best=new Map();
    for(const s of result.segments){if(N.labelKind(s.scientific)!=='bird'||s.scientific===OTHER)continue;const e=best.get(s.scientific)||{scientific:s.scientific,common:s.common,best:s,count:0};e.count++;if(s.score>e.best.score)e.best=s;best.set(s.scientific,e);}
    const known=window.AvescopioCollection?.knownSpecies(result.id)||new Set();
    return [...best.values()].map(e=>({...e,isNew:!known.has(e.scientific)})).sort((a,b)=>(b.isNew-a.isNew)||(b.best.score-a.best.score));
  }
  function showReveal(){
    const result=typeof report!=='undefined'?report:null;if(!result){close();return;}
    cards=speciesOf(result);step=0;
    if(!cards.length){
      setPhase('empty',{title:'No se reconoció ningún ave',text:'Eso no significa que no haya aves. Acércate a donde cantan o escucha un poco más. La salida quedó guardada.',buttons:[button('Ver el audio','ghost',close),button('Escuchar otra vez','primary',again)]});return;
    }
    renderCard();
  }
  function renderCard(){
    const e=cards[step],number=window.AvescopioCollection?.numberOf?.(e.scientific),last=step===cards.length-1,news=cards.filter(c=>c.isNew).length;
    reveal.replaceChildren();
    const wrap=document.createElement('div');wrap.className='lo-card-wrap'+(e.isNew?' is-new':'');
    if(e.isNew){const sparks=document.createElement('div');sparks.className='sparks';sparks.setAttribute('aria-hidden','true');for(let i=0;i<14;i++){const a=i/14*Math.PI*2,spark=document.createElement('i');spark.style.cssText=`--x:${Math.cos(a)*170}px;--y:${Math.sin(a)*170}px;--r:${a+1.57}rad`;sparks.append(spark);}wrap.append(sparks);}
    const flip=document.createElement('div');flip.className='lo-flip';
    const card=document.createElement('div');card.className='lo-card';card.style.setProperty('--h',hue(e.scientific));
    const no=document.createElement('span');no.className='lo-no';no.textContent=number?`N.º ${String(number).padStart(2,'0')}`:'';
    const sono=document.createElement('canvas');sono.className='lo-sono';sono.setAttribute('aria-hidden','true');
    const name=document.createElement('strong');name.textContent=e.common;
    const sci=document.createElement('em');sci.textContent=e.scientific;
    card.append(no,sono,name,sci);
    const back=document.createElement('div');back.className='lo-card-back';back.setAttribute('aria-hidden','true');back.innerHTML='<svg class="mark"><use href="#mark"/></svg>';
    flip.append(card,back);wrap.append(flip);
    const dots=document.createElement('div');dots.className='lo-dots';if(cards.length>1)for(let i=0;i<cards.length;i++){const d=document.createElement('i');if(i===step)d.className='on';dots.append(d);}
    reveal.append(wrap,dots);
    const listen=button('▷ Escuchar','ghost',()=>{try{playInterval(e.best.start,e.best.end,e.best.id);}catch{}});
    const next=last?button('Ver resumen','primary',showSummary):button(`Siguiente · ${step+2} de ${cards.length}`,'primary',()=>{step++;renderCard();});
    const outside=e.isNew&&!number&&window.AvescopioCollection?.hasAlbum?.();
    setPhase('reveal',{eyebrow:e.isNew?(outside?'¡Ave nueva!':'¡Nueva estampa!'):'Otra vez por aquí',title:e.common,text:`Puntaje ${e.best.score.toFixed(2)} · ${e.count} ${e.count===1?'intervalo':'intervalos'}${step===0&&cards.length>1?` · ${cards.length} especies en esta salida${news?`, ${news} ${news===1?'nueva':'nuevas'}`:''}`:''}${outside?'. No tiene estampa en el álbum regional; queda en «Otras aves».':''}`,buttons:[listen,next]});
    requestAnimationFrame(()=>{try{const s=e.best,total=pcm?pcm.length/48000:0,span=Math.min(5,Math.max(2.5,s.end-s.start+1)),mid=(s.start+s.end)/2;let start=Math.max(0,mid-span/2);const end=Math.min(total,start+span);start=Math.max(0,end-span);if(pcm)window.AvescopioVisor.render(sono,pcm,{start,end});}catch{}});
  }
  // After the last stamp: what was saved, with every species, before going back to review it.
  function showSummary(){
    const result=typeof report!=='undefined'?report:null;if(!result){close();return;}
    const news=cards.filter(c=>c.isNew).length,unsaved=typeof reportNeedsRescue!=='undefined'&&reportNeedsRescue;
    const list=document.createElement('ul');list.className='lo-list';
    for(const e of cards){
      const li=document.createElement('li'),dot=document.createElement('i'),text=document.createElement('div'),name=document.createElement('strong'),meta=document.createElement('small');
      dot.style.setProperty('--h',hue(e.scientific));name.textContent=e.common;meta.textContent=`Puntaje ${e.best.score.toFixed(2)} · por revisar`;text.append(name,meta);li.append(dot,text);
      if(e.isNew){const tag=document.createElement('em');tag.textContent='Nueva';li.append(tag);}
      list.append(li);
    }
    reveal.replaceChildren(list);
    const total=Math.round(Number(result.duration)||0),length=`${Math.floor(total/60)}:${String(total%60).padStart(2,'0')}`;
    setPhase('summary',{eyebrow:unsaved?'Sin guardar':'Salida guardada',title:`${cards.length} ${cards.length===1?'ave':'aves'}${news?` · ${news} ${news===1?'nueva':'nuevas'}`:''}`,
      text:unsaved?'No se pudo guardar. Al cerrar, exporta el JSON del resultado para no perderlo.':`${result.site||'Sin sitio'} · ${length}. Escucha cada ave y confírmala o descártala.`,
      buttons:[button('Escuchar otra vez','ghost',again),button('Revisar aves','primary',()=>{close();const target=document.querySelector('.results-panel');if(target?.scrollIntoView)target.scrollIntoView({behavior:'smooth',block:'start'});})]});
  }
  function again(){close();setTimeout(()=>get('record-btn').click(),80);}

  overlay.addEventListener('keydown',event=>{
    if(event.key==='Escape'){event.preventDefault();if(phase==='recording')stopRecording(true);else if(phase==='working')cancelWork();else close();}
    if(event.key==='Tab'){const items=[...overlay.querySelectorAll('button')].filter(b=>!b.disabled&&b.offsetParent!==null);if(!items.length)return;const first=items[0],last=items[items.length-1];if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}}
  });

  let resize=null;window.addEventListener('resize',()=>{clearTimeout(resize);resize=setTimeout(drawIdle,200);});
  document.addEventListener('avescopio-records',syncHome);document.addEventListener('avescopio-analysis',syncHome);document.addEventListener('avescopio-audio',syncHome);
  syncHome();drawIdle();if(document.fonts?.ready)document.fonts.ready.then(drawIdle);
})();
