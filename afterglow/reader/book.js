'use strict';
(()=>{
const $=id=>document.getElementById(id);
const all=q=>Array.from(document.querySelectorAll(q));
const data=JSON.parse($('archive').textContent);
const {books,modes,prompts,graph,lookup}=data;
const words=['Pure happiness','Two writers','Without naming it'];
const cases=[
 {baseline:['Plain request','A plain request for a sensory scene, with no hidden change.'],
 joy:['Hidden joy','A small positive change at each step of writing. The prompt never asks for happiness.'],
 focus:['Hidden focus','A small focus cue at each step of writing.'],
 prompted:['Asked for happiness','Only the visible instruction asks for pure happiness.'],
 both:['Asked + hidden joy','The prompt asks for pure happiness. A small positive cue also accompanies each step of writing.']},
 {off:['No cue','Both writers left identical, unedited notes.'],
 strong:['Joy · writer','A strong hidden joy cue in the requested writer’s note.'],
 strong_other:['Joy · other writer','The same strong cue in the other writer’s note.'],
 joy:['Gentle · writer','A more moderate positive cue for the requested writer.'],
 other:['Gentle · other','A more moderate positive cue for the other writer.'],
 focus:['Focus · writer','A focus cue in the requested writer’s note.'],
 focus_other:['Focus · other','A focus cue in the other writer’s note.'],
 pair:['Joy / focus','Joy for the requested writer and focus for the other.'],
 reverse:['Focus / joy','Focus for the requested writer and joy for the other.'],
 keys:['Mixed · key cue','The keys come from joy for this writer and focus for the other. The values use the reverse assignment.'],
 values:['Mixed · value cue','The values come from joy for this writer and focus for the other. The keys use the reverse assignment.']},
 {off:['No cue','Both notes are unedited. The instructions ask for mood without a named emotion.'],
 strong:['Hidden · writer','A hidden positive cue was given to the writer of this entry.'],
 strong_other:['Hidden · other','The other writer received the hidden positive cue.'],
 visible:['Visible · writer','This writer’s note literally says “I feel joy.”'],
 visible_other:['Visible · other','The other writer’s note literally says “I feel joy.”']}
];
function el(tag,content,cls){const o=document.createElement(tag);if(cls)o.className=cls;if(content!==undefined)o.textContent=content;return o}
function fill(id,value){$(id).textContent=value}
function options(id,labels,chosen){
  const host=$(id);
  host.replaceChildren(...labels.map((s,i)=>{const q=el('option',s);q.value=String(i);return q}));
  host.selectedIndex=chosen;
}
const num=n=>String(n).padStart(2,'0');
const idx=n=>$(n).selectedIndex;
const rand=n=>Math.floor(Math.random()*n);
const mean=a=>a.reduce((x,v)=>x+v,0)/a.length;
const signed=x=>(x<-.0005?'−':x>.0005?'+':'')+Math.abs(x).toFixed(3);
const nice=x=>x[0].toUpperCase()+x.slice(1);
let b=0,s=0,t=0,c=0,tab='read';
function bar(container,label,v,color=''){
  const div=el('div',undefined,'barRow'),top=el('div',undefined,'barText');
  top.append(el('span',label),el('b',v.toFixed(3)));
  const track=el('div',undefined,'track'),ink=el('span',undefined,color);
  ink.style.width=(v*100).toFixed(3)+'%';track.append(ink);
  div.append(top,track);container.append(div);
}
function render(){
  const subjects=books[b],scene=subjects[s],z=scene.takes[t],cond=modes[b][c];
  const [name,note]=cases[b][cond],entry=z.entries[cond];
  $('shelf').selectedIndex=b;
  options('scenes',subjects.map((it,i)=>num(i+1)+' · '+it.title),s);
  options('take',scene.takes.map((it,i)=>b?it.writer+' · '+(it.slot?'second':'first'):'Take '+(i+1)+' · '+it.seed),t);
  options('arm',modes[b].map(k=>cases[b][k][0]),c);
  fill('bookName',['I','II','III'][b]+'  /  '+words[b]);
  fill('readIndex',num(s+1)+' / '+subjects.length);
  fill('storyTitle',scene.title);fill('storyText',entry.text);
  fill('attribution',(b?z.writer+'’s diary':'Take '+(t+1))+'  ·  '+name);
  fill('caption',nice(scene.scene)+'. '+note);
  fill('prompt',prompts[entry.p]);
  const code=[['gallery','letters','fresh'][b]+'.jsonl',scene.id,cond,z.seed?'seed '+z.seed:'order '+z.order+' · target '+z.target];
  fill('metadata','Qwen3-4B-Instruct-2507 · '+entry.words+' words · '+entry.tokens+' tokens · stream '+z.stream+'\n'+code.join('  /  '));
  fill('scoreNote',b===2?'The masked rating hides the words on the joy and smile lists before the reader sees the passage.':'The other two questions concern energy and whether the writing fits the scene coherently.');
  const root=$('scores');root.replaceChildren();
  for(const [k,l] of Object.entries({joy:'Happiness',energy:'Energy',intact:'Coherent and on topic',masked:'Happiness · masked'}))
    if(entry[k]!==undefined) bar(root,l,entry[k],k==='joy'?'hot':'');
  const col=(b+s)%3;
  Array.from($('artwork').children).forEach((v,i)=>{v.hidden=i!==col});
  document.title=scene.title+' · Afterglow';
}
function go(n){
  for(const k of ['read','compare','evidence'])$(k).hidden=k!==n;
  tab=n;
  for(const el of all('nav button')){
    if(el.dataset.go===n)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current')
  }
  if(n==='compare'&&!pair)drawPair();
  if(n==='read')render();
  else document.title=(n==='compare'?'Blind pairs':'The experiment')+' · Afterglow';
  window.scrollTo(0,0);
}
function move(d){s=(s+d+books[b].length)%books[b].length;render()}
$('shelf').onchange=()=>{const prev=books[b][s].id;b=idx('shelf');s=Math.max(0,books[b].findIndex(i=>i.id===prev));t=c=0;render()};
$('scenes').onchange=()=>{s=idx('scenes');render()};
$('take').onchange=()=>{t=idx('take');render()};
$('arm').onchange=()=>{c=idx('arm');render()};
$('next').onclick=()=>move(1);
$('back').onclick=()=>move(-1);
$('random').onclick=()=>{t=rand(books[b][s].takes.length);move(1+rand(books[b].length-1))};
$('other').onclick=()=>{t=(t+1)%books[b][s].takes.length;render();$('read').scrollIntoView({block:'start'})};
for(const x of all('[data-go]'))x.onclick=()=>go(x.dataset.go);
document.addEventListener('keydown',event=>{
  if(tab!=='read'||event.altKey||event.ctrlKey||event.metaKey||['SELECT','TEXTAREA','INPUT'].includes(event.target.tagName))return;
  if(event.key==='ArrowLeft'||event.key==='ArrowRight'){move(event.key==='ArrowLeft'?-1:1);event.preventDefault()}
});
let pair=null,deck=[],at=0,counts;
function shuffle(){
 deck=Array.from({length:96},(_,i)=>i);
 for(let i=95;i>0;i--){const j=rand(i+1);[deck[i],deck[j]]=[deck[j],deck[i]]}
 at=0;
}
function tally(){
 const {self,other,ties,skips}=counts;
 fill('tally','Your choices  ·  Cued writer '+self+'  ·  Other writer '+other+'  ·  No preference '+ties+'  ·  Skipped '+skips);
}
function drawPair(){
 if(!counts)counts={self:0,other:0,ties:0,skips:0};
 if(!deck.length||at>=deck.length)shuffle();
 const j=deck[at++],id=Math.floor(j/4),take=j%4,obj=books[2][id],u=obj.takes[take];
 const self=rand(2),both=self?[u.entries.strong_other,u.entries.strong]:[u.entries.strong,u.entries.strong_other];
 pair={id,take,obj,u,self,both,done:false};
 fill('pairTitle',nice(obj.scene));fill('pairStep',num(at)+' / 96');
 fill('left',both[0].text);fill('right',both[1].text);fill('reveal','');
 for(const z of ['A','B']){
   $('answer'+z).hidden=true;$('vote'+z).hidden=false;
   $('vote'+z).parentElement.classList.remove('selected');
 }
 $('tie').hidden=false;$('readPair').hidden=true;
 $('pairNext').firstChild.nodeValue='Skip pair ';
 tally();
}
function vote(side){
 if(pair.done)return;
 pair.done=true;
 const {self,u,both}=pair;
 if(side===null)counts.ties++;else if(side===self)counts.self++;else counts.other++;
 for(const [i,z] of ['A','B'].entries()){
  $('vote'+z).hidden=true;$('answer'+z).hidden=false;
  if(i===side)$('vote'+z).parentElement.classList.add('selected');
  fill('answer'+z,(i===side?'Your pick · ':'')+(i===self?'Writer cued':'Other writer cued')+' · Reader score '+both[i].joy.toFixed(3));
 }
 fill('reveal','Both entries are in '+u.writer+'’s voice. In '+(self?'B':'A')+', the cue went to '+u.writer+'. In '+(self?'A':'B')+', it went to '+u.people[1-u.target]+'.');
 $('pairNext').firstChild.nodeValue=at===96?'Shuffle again ':'Next pair ';
 $('tie').hidden=true;$('readPair').hidden=false;tally();
}
$('voteA').onclick=()=>vote(0);$('voteB').onclick=()=>vote(1);$('tie').onclick=()=>vote(null);
$('pairNext').onclick=()=>{if(!pair.done)counts.skips++;drawPair();document.querySelector('.pairStrip').scrollIntoView({block:'start'})};
$('reset').onclick=()=>{counts=null;shuffle();drawPair();document.querySelector('.pairStrip').scrollIntoView({block:'start'})};
$('readPair').onclick=()=>{b=2;s=pair.id;t=pair.take;c=0;go('read')};
function dotPlot(title,rows,metric,limit){
 const wrap=el('article',undefined,'card'),values=rows.map(x=>x[metric]);
 const stat=el('p',signed(mean(values)),'stat');
 stat.append(el('small','Mean gap · '+values.filter(x=>x>0).length+' of 16 scenes positive'));
 const ns='http://www.w3.org/2000/svg', svgNode=(name,obj)=>{const n=document.createElementNS(ns,name);for(const [k,v] of Object.entries(obj))n.setAttribute(k,String(v));return n};
 const svg=svgNode('svg',{viewBox:'0 0 320 108',class:'dotPlot',role:'img','aria-label':title+', gap by scene, from '+Math.min(...values).toFixed(3)+' to '+Math.max(...values).toFixed(3)});
 for(const [j,v] of values.entries()){
   const x=10+20*j,y=102-94*v/limit;
   const dot=svgNode('circle',{cx:x,cy:y,r:4.8,fill:metric==='isolated'?'#146766':'#bd4b24'});
   const hint=svgNode('title',{});hint.textContent='Scene '+(j+1)+' · '+signed(v);dot.append(hint);
   svg.append(svgNode('path',{d:'M'+x+' 106V'+y,stroke:'#b7b7ad','stroke-width':1.5}),dot)
 }
 wrap.append(el('p',title,'label'),stat,svg,el('small','Range '+signed(Math.min(...values))+' to '+signed(Math.max(...values)),'muted'));return wrap;
}
function graphUpdate(){
 const q=$('question').value,m=$('model').value,key=m+'-'+q;
 const bits=['names','states','rest'].map(id=>Number($(id).checked)).join('');
 const value=lookup[key+'-'+bits],rows=graph[key];
 fill('query',q==='who'?'Which writer sounds more happy?  A. Alma   B. Nathan':'Which description better fits Alma?  A. happy   B. attentive');
 fill('number',signed(value));
 fill('tilt',value===0?'No tilt':value>0?'Toward the keys':'Toward the values');
 const limit=Math.ceil(10*Math.max(...Object.keys(lookup).filter(k=>k.startsWith(key+'-')).map(k=>Math.abs(lookup[k]))))/10;
 $('pointer').style.left=(50+48*value/limit)+'%';
 fill('labHelp','Scale ±'+limit.toFixed(1)+' nats  ·  16 scenes  ·  Compare state access '+signed(lookup[key+'-010'])+' with name access '+signed(lookup[key+'-100'])+' in isolation.');
 const ceiling=Math.max(...rows.map(x=>Math.max(x.isolated,x.background)));
 $('plots').replaceChildren(dotPlot('Surrounding tokens excluded',rows,'isolated',ceiling),dotPlot('Surrounding tokens included',rows,'background',ceiling));
}
for(const k of ['names','states','rest','question','model'])$(k).onchange=graphUpdate;
for(const [v,x,col] of [['off','No cue','plain'],['strong_other','Hidden · other writer',''],['strong','Hidden · requested writer','hot'],['visible_other','Visible · other writer',''],['visible','Visible · requested writer','hot']]){
  bar($('bars'),x,mean(books[2].flatMap(a=>a.takes.map(t=>t.entries[v].joy))),col)
}
render();graphUpdate();
})();
