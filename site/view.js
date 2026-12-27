"use strict";
const $ = id => document.getElementById(id);
const repo = 'https://github.com/GirBP/aerial-vehicle-detection/blob/main/';
document.querySelectorAll('[data-doc]').forEach(a => a.href = repo + a.dataset.doc);
const label = {all:'Обидва відео',eval:'Eval',eval2:'Eval 2'};
const format = (n,d=0) => n===null ? '—' : n.toLocaleString('uk-UA',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct = n => n===null ? '—' : format(n*100,1)+' %';
function choose(group, id){
  $(group).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.id===id)));
}
function bind(group, fn){
  $(group).querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{choose(group,b.dataset.id);fn(b.dataset.id)}));
}

let clip='eval2', cursor=1;
const colors={hit:'#b5ff53',fp:'#ffab42',miss:'#f4f6ff',gt:'#73f6fa'};
const words={hit:'Влучання',fp:'Хибні',miss:'Пропуски',gt:'Еталонні рамки'};
function paint(){
  const frames=evidence.frames[clip];
  const still=frames[cursor], f={...still,...still.models[model]}, tall=clip==='eval', truth=$('truth').checked;
  const path='site/frames/'+f.path;
  if($('still').getAttribute('src')!==path)$('still').src=path;
  $('still').alt=(tall?'Міська траса':'Розв’язка')+', '+label[clip]+', кадр '+f.number;
  $('overlay').setAttribute('viewBox',tall?'0 0 1080 1920':'0 0 1920 1080');
  $('frame').textContent=label[clip]+'  /  Кадр '+String(f.number).padStart(2,'0');
  $('count').textContent=(cursor+1)+' / '+frames.length;
  const keys=truth?['gt']:['hit','fp','miss'];
  $('legend').innerHTML=keys.map(k=>'<span><i style="--col:'+colors[k]+'"></i>'+words[k]+' '+(k==='miss'?f.missed:f[k].length)+'</span>').join('')+'<small>0–400 м</small>';
  $('emptyFrame').hidden=truth||f.fp.length+f.hit.length>0;
  const layers=truth?['gt']:['fp','hit'];
  $('overlay').innerHTML=layers.map(k=>'<g stroke="'+colors[k]+'">'+f[k].map(([x,y,r,b])=>'<rect x="'+x+'" y="'+y+'" width="'+(r-x)+'" height="'+(b-y)+'"/>').join('')+'</g>').join('');
  if(!truth)$('legend').querySelector('span:last-of-type i').remove();
}
function move(n){const size=evidence.frames[clip].length;cursor=(cursor+size+n)%size;paint()}
bind('clips',id=>{clip=id;cursor=1;paint()});
$('truth').onchange=paint;
$('back').onclick=()=>move(-1);
$('forward').onclick=()=>move(1);
function zoom(){
  const open=$('viewer').classList.toggle('large');
  $('enlarge').setAttribute('aria-expanded',String(open));
  $('enlarge').setAttribute('aria-label',open?'Згорнути кадр':'Розгорнути кадр');
  $('enlarge').title=$('enlarge').getAttribute('aria-label');
  document.querySelectorAll('header,.intro,.keyfacts,.block,footer').forEach(el=>el.inert=open);
  $('enlarge').focus({preventScroll:true});
}
$('picture').onclick=zoom;
window.addEventListener('keydown',e=>{
  const large=$('viewer').classList.contains('large');
  if(e.key==='Escape'&&large){zoom();return}
  if(e.target instanceof HTMLSelectElement || $('movie').open)return;
  if(!large&&!$('viewer').contains(document.activeElement))return;
  if(e.key==='ArrowLeft')move(-1);
  if(e.key==='ArrowRight')move(1);
});
const video=$('movie').querySelector('video');
let pendingTime=null;
function playback(id, keepTime=false){
  const position=keepTime ? (pendingTime ?? video.currentTime) : 0;
  const play=!keepTime || (!video.paused && !video.ended);
  const rate=video.playbackRate;
  if(clip!==id){
    clip=id;
    choose('clips',id);
    paint();
  }
  choose('videos',id);
  const primary=evidence.models[model].role==='primary';
  const src=primary ? 'results/final/demo/'+id+'.mp4' : 'site/demo/'+model+'_'+id+'.mp4';
  video.setAttribute('aria-label',modelNames[model]+' · '+label[id]);
  $('movieNote').textContent=(model==='g1'?'G1 поза ТЗ · ':'')+(primary?'Оригінальне демо':'Повторний прогноз із зафіксованих ваг')+
    ' · поріг '+format(evidence.models[model].conf,2)+' · перші 12 с. Колір рамки позначає відстань.';
  pendingTime=position;
  video.onloadedmetadata=()=>{
    video.currentTime=Math.min(position,video.duration);
    video.playbackRate=rate;
    pendingTime=null;
  };
  video.onerror=()=>{$('movieNote').textContent='Не вдалося завантажити відео. Спробуйте ще раз.'};
  video.preload='auto';
  video.src=src;
  if(play)video.play().catch(()=>{});
}
$('watch').onclick=()=>{$('movie').showModal();playback(clip)};
$('close').onclick=()=>$('movie').close();
$('movie').onclose=()=>{
  video.pause();
  video.onloadedmetadata=video.onerror=null;
  pendingTime=null;
  video.removeAttribute('src');
  video.load();
};
$('movie').onclick=e=>{if(e.target===$('movie'))$('movie').close()};
bind('videos',id=>{if(id!==clip)playback(id)});

function bar(name,text,v,kind=''){
  return '<div class="value"><span>'+name+'</span><b>'+text+'</b></div><div class="track '+kind+'"><i style="width:'+100*(v||0)+'%"></i></div>';
}
const notes={
  all:'На Eval 2 припадає майже 99 % еталонних рамок у межах 400 м. Частка виявлених машин у далекій смузі в 3,4 раза нижча. З 294 далеких траєкторій модель пропустила 140.',
  eval:'Усі 87 еталонних рамок ближчі за 200 м. Там немає еталонних машин, тож повноту й час визначити неможливо.',
  eval2:'Навіть за порога 0,01 для 4248 із 5546 далеких машин немає прогнозу з IoU ≥ 0,5. Зниження порога саме по собі не усуне більшість пропусків.'
};
const findings={
  all:'Після тесту перевага змінилася. На обох відео разом AP без учителя сягнув 0,152 проти 0,119 з KD. Я зберіг початковий вибір за правилом 1.',
  eval:'На Eval перевага KD невелика. Основна модель знайшла 24 із 87 машин, а G1 — лише дві. Для узагальнення потрібні нові сцени.',
  eval2:'На Eval 2 найкращим серед варіантів A–D став детектор без KD. G1, навчена на зовнішніх даних, досягла тут AP 0,664, але на Eval пропустила 85 із 87 машин.'
};
function render(id){
  const rows=evidence.rows.filter(r=>r.clip===id);
  scope=id;
  const data=bands(id);
  const table=[
   ['Повнота',r=>pct(r.recall)],['Точність',r=>pct(r.precision)],
   ['Хибні тривоги / хв',r=>format(r.fp_per_min,1)],
   ['До першого виявлення, с',r=>format(r.ttfd_mean_s,2)],
   ['Влучання / еталонні рамки',r=>format(r.tp)+' / '+format(r.gt)],
   ['Хибні рамки',r=>format(r.fp)],['Пропуски',r=>format(r.fn)],
   ['Виявлені траєкторії',r=>format(r.detected)+' / '+format(r.tracks)]
  ];
  $('metrics').innerHTML=table.map(([k,fn])=>'<tr><td>'+k+'</td>'+data.map(x=>'<td>'+fn(x)+'</td>').join('')+'</tr>').join('');
  $('metanote').textContent=modelNames[model]+' · '+label[id]+' · '+data[0].frames+' '+(id==='eval'?'кадр':'кадрів')+' · поріг '+format(data[0].conf,2)+' · AP@0.5 '+format(data[0].ap50_both_bands,3)+'. Середній час лише для виявлених траєкторій.';
  $('rangeTitle').textContent='Частка знайдених машин';
  $('rates').innerHTML=data.map((r,i)=>bar(i?'200–400 м':'0–200 м',pct(r.recall),r.recall)).join('');
  const far=data[1];
  $('takeaway').textContent=(model==='kd'||id==='eval')?notes[id]:
    'У смузі 200–400 м '+modelNames[model]+' виявила '+format(far.detected)+' із '+format(far.tracks)+' траєкторій. Пропущено '+format(far.never)+'.';
  $('which').textContent=label[id];
  $('difference').textContent=findings[id];
  const labels={kd:'KD · YOLO26x  /  основна',control:'Без дистиляції',m_then_x:'KD · YOLO26m → YOLO26x',g1:'G1 · зовнішні дані'};
  $('bars').innerHTML=Object.entries(labels).map(([key,name])=>{
    const ap=rows.find(r=>r.model===key).ap50_both_bands;
    return bar(name,format(ap,3),ap,(key===model?'primary ':'')+(key==='g1'?'outside':''));
  }).join('');
}
bind('tests',render);
const modelNames={kd:'Wide · KD x (основна)',control:'Wide · без KD',m_then_x:'Wide · KD m → x',g1:'G1 · зовнішні дані'};
const shortNames={kd:'KD x',control:'Без KD',m_then_x:'KD m→x',g1:'G1'};
const pickers=document.querySelectorAll('select.model');
const primaryLead=document.querySelector('.lead').innerHTML;
const primaryTraining=$('training').innerHTML;
let model='kd', scope='all';
function bands(id){
  return ['0-200m','200-400m'].map(b=>evidence.rows.find(r=>r.model===model&&r.clip===id&&r.band===b));
}
function setModel(id){
  model=id;
  pickers.forEach(p=>p.value=id);
  const spec=evidence.models[id], [near,far]=bands('all');
  $('threshold').textContent='Поріг '+format(spec.conf,2);
  $('weights').href='weights/'+spec.weight;
  $('weights').title='Завантажити ваги · '+modelNames[id];
  $('ap').textContent=format(near.ap50_both_bands,3);
  $('training').innerHTML=id==='g1'?'<strong>5 585</strong><small>фрагментів зовнішніх фото</small>':primaryTraining;
  const intro={
    control:'Для порівняння я навчив Wide без учителя на тих самих чотирьох відео.',
    m_then_x:'На чотирьох відео я навчив Wide спочатку з YOLO26m, потім із YOLO26x.',
    g1:'G1 — окремий експеримент поза ТЗ. Я навчив модель на зовнішніх аерофото без A–D.'
  };
  document.querySelector('.lead').innerHTML=id==='kd'?primaryLead:intro[id]+
    ' На двох відео модель знайшла <b>'+pct(near.recall)+'</b> машин до 200 м і <b>'+pct(far.recall)+'</b> на відстані 200–400 м.';
  paint();
  render(scope);
  if($('movie').open)playback(clip,true);
}
pickers.forEach(p=>{
  const names=p.id==='tableModel'?shortNames:modelNames;
  for(const key of Object.keys(evidence.models))p.add(new Option(names[key],key));
  p.onchange=()=>setModel(p.value);
});
setModel('kd');
$('copy').onclick=async()=>{
 const status=$('copy').querySelector('span');
 try{await navigator.clipboard.writeText($('cmd').textContent);status.textContent='Скопійовано'}
 catch{const r=document.createRange();r.selectNodeContents($('cmd'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);status.textContent='Виділено'}
 setTimeout(()=>status.textContent='Копіювати',2200);
};
