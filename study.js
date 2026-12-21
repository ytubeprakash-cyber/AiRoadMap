// Reproduce the notebook's seed-14 run. Each step uses the mean of all four squared errors.
const xorInputs = [[0,0,0],[0,1,1],[1,0,1],[1,1,0]];
const seed14 = [-0.7863429245966886,0.40517104797371095,0.30408404062855077,0.8807047791322358,-0.4577695468793537,-0.48844897313392166,0.4681187282893935,0.3169000364801515,-0.39402405222328984];
function xorTrace(relu) {
  let w=seed14.slice();
  return Array.from({length:201}, (_,step)=>{
    const grad=Array(9).fill(0);
    let mse=0;
    const rows=xorInputs.map(([a,b,target])=>{
      const activate=z=>relu?Math.max(0,z):z;
      const h=activate(w[0]*a+w[1]*b+w[2]), k=activate(w[3]*a+w[4]*b+w[5]);
      const score=w[6]*h+w[7]*k+w[8], err=score-target;
      mse+=err**2/4;
      const dh=relu&&h<=0?0:w[6], dk=relu&&k<=0?0:w[7];
      [dh*a,dh*b,dh,dk*a,dk*b,dk,h,k,1].forEach((v,i)=>grad[i]+=v*err/2);
      return {h,k,score,target,correct:Number(score>=.5)===target};
    });
    const snapshot={step,rows,mse,w};
    w=w.map((v,i)=>v-.1*grad[i]);
    return snapshot;
  });
}
const runs=[xorTrace(false),xorTrace(true)];
const lessons=[
 ['xor','Training XOR','Watch a network learn XOR','What changes after the network gets every label right?',3],
 ['backward','Backpropagation','Trace a gradient by hand','Follow the loss back through two operations. Then rebuild backward() yourself.',3],
 ['bigram','Next character','Build a tiny autocomplete','Use the last character to predict the next one, like a very simple keyboard.',4]
];
const readme='https://github.com/ytubeprakash-cyber/AiRoadMap/blob/branchx/README.md';
const labNotebook='https://github.com/ytubeprakash-cyber/AiRoadMap/blob/branchx/notebooks/week03_backprop.ipynb';
let playing=null;
function stopTraining(){
 if(playing!==null){clearInterval(playing);playing=null;}
}
function activeLesson(){
 const focus=focusWeek();
 const fallback=focus.id===3?(taskDone('3-3')?'backward':'xor'):focus.id===4?'bigram':'week';
 const key=location.hash.split('/')[1] || state.study?.last || fallback;
 if(key==='week')return -1;
 const i=lessons.findIndex(l=>l[0]===key);
 return i>=0?i:0;
}
function rememberLesson(){
 const requested=location.hash.split('/')[1];
 if(page==='overview' && lessons.some(l=>l[0]===requested) && state.study?.last!==requested){
   state.study={...state.study,last:requested,week:lessons[activeLesson()][4]};save();
 }
}
function studyNav(i){
 return '<div class="lesson-switch">'+lessons.map(([id,name],j)=>
  `<a href="#overview/${id}" ${i===j?'aria-current="page"':''}><span>0${j+1}</span>${name}</a>`).join('')+'</div>';
}
function focusWeek(){
 return weeks.find(w=>w.id===state.study?.week)||next()||weeks[23];
}
function weekRoom(w){
 const following=weeks[w.id];
 return `<section class="study">${studyNav(-1)}
 <div class="study-head"><div><div class="eyebrow">Week ${w.id} of 24 · ${phases[w.phase].name}</div>
 <h1>${w.title}</h1><p>${w.deliverable}</p></div></div>
 <div class="study-grid"><section class="card"><div class="eyebrow">Practice · ${count(w)}/5</div>
 <h2>${count(w)===5?'Review your work':'Your next steps'}</h2>${tasks(w)}
 <div class="study-links"><a href="${resources[w.resource].url}" target="_blank" rel="noopener">${resources[w.resource].name} ↗</a>
 ${weekLab[w.id]?`<a href="#labs/${weekLab[w.id]}">Interactive lab →</a>`:''}</div></section>
 <section class="card">${recallCard(w.id)}<label class="field">What did you build? Save a link or record a blocker.
 <textarea data-note="${w.id}">${esc(state.notes[w.id])}</textarea></label></section></div>
 <div class="card study-bottom"><div class="study-links"><a href="#journal/${w.id}">Log a session</a><a href="#roadmap/${w.id}">Choose another week</a></div>
 ${following?`<button class="primary" data-focus="${following.id}">Week ${following.id} · ${following.title} →</button>`:'<a href="#projects">Review your portfolio →</a>'}</div></section>`;
}
function overview(){
 if(activeLesson()===-1)return weekRoom(focusWeek());
 const i=activeLesson(),[id,,title,lead,week]=lessons[i];
 const w=weeks[week-1],nextWeek=next();
 const logged=state.sessions.reduce((sum,s)=>sum+s.minutes,0);
 const unfinished=taskOrder(w).find(i=>!taskDone(w.id+'-'+i))??-1;
 const follow=lessons[i+1];
 return `<div class="study">
 ${studyNav(i)}
 <div class="study-head"><div><div class="eyebrow">Week 0${week} &nbsp;/&nbsp; ${count(w)} of 5 complete &nbsp;/&nbsp; ${w.title}</div><h1>${title}</h1><p>${lead}</p></div>
 ${i===0?'<button id="watch">▷ &nbsp; Watch lesson · 1:15</button>':''}</div>
 ${[xorView,backwardView,bigramView][i]()}
 <div class="study-grid"><section class="card"><div class="eyebrow">Your turn &nbsp; / &nbsp; Week 0${week}</div>
 <h2>${['Reproduce the run','Rebuild backward()','Move from counts to a model'][i]}</h2>
 <p>${['Run the Value class in your notebook, then the training loop in the lesson. Change seed 14 to 7. Does the model still get four labels right? Record your result.','From a blank cell, implement multiplication and backward propagation. Check a shared input with c × c. Compare both gradients with PyTorch.','Start with distinct names. Split them before counting pairs. Train on one set, then measure average negative log probability on unseen names. Compare with a uniform baseline.'][i]}</p>
 <div class="study-links">${i<2?`<a href="${labNotebook}" target="_blank" rel="noopener">Open notebook ↗</a><a href="${readme}#${i===0?'4-reproduce-the-experiment':'3-trace-the-error-backward'}" target="_blank" rel="noopener">Read the walkthrough ↗</a>`:'<a href="#labs/sampling">Try sampling →</a><a href="#projects">Character model project →</a>'}</div>
 <label class="field">What happened? Explain it in your own words.<textarea data-note="study-${id}" placeholder="My prediction was… I changed… I observed…">${esc(state.notes['study-'+id])}</textarea></label>
 </section><section class="card"><div class="eyebrow">Check your understanding</div>${checkView(i)}
 <div class="next-lesson"><a class="primary" href="${follow?'#overview/'+follow[0]:'#roadmap/4'}">${follow?'Next · '+follow[1]:'Open the Week 4 project plan'} →</a></div></section></div>
 <div class="card study-bottom"><div><div class="eyebrow">Weekly plan</div><h2>${unfinished<0?'All five tasks checked':esc(w.tasks[unfinished])}</h2>
 <a href="#roadmap/${week}">Week ${week} · ${count(w)}/5 complete →</a></div>
 <div><div class="eyebrow">Your records</div><small>${recordLine()}</small><h2>${total()} of 120 tasks · ${(logged/60).toFixed(1)} hours logged</h2><a href="#journal/${week}">Log a session</a> &nbsp; · &nbsp; <a href="#roadmap/${nextWeek?.id||24}">${nextWeek?'Earliest unfinished week':'Review roadmap'}</a></div></div></div>`;
}
function checkView(i){
 const prompts=['How many parameters are in a fully connected 3 → 4 → 2 → 1 network with a bias per neuron?','If a = 4, b = 3 and loss = (a × b)², what is the gradient for b?','In “banana”, what is the unsmoothed probability of n after a, including the end marker?'];
 return `<h2>${prompts[i]}</h2><form id="knowledge"><label>Enter a number ${i===2?'between 0 and 1 or a fraction':''}<div class="check-line"><input required name="guess" autocomplete="off" placeholder="${i===2?'e.g. 1/4':'Your answer'}"><button>Check</button></div></label><p role="status" id="feedback"></p></form>
 <details class="hint"><summary>Show the reasoning</summary><p>${['12 + 8 + 2 weights and 4 + 2 + 1 biases give 29 parameters. Inputs are data.','The product is 12. The slope of the square is 24. Multiply by a to get 24 × 4 = 96.','Three a characters have followers. Two lead to n and one ends the word, so the probability is 2/3.'][i]}</p></details>`;
}
function checkGuess(i,raw){
 const s=raw.trim(),fraction=s.match(/^(\d+)\s*\/\s*(\d+)$/);
 const value=fraction?Number(fraction[1])/Number(fraction[2]):Number(s);
 if(!s||!Number.isFinite(value))return 'Enter a number or a fraction with a nonzero denominator.';
 if(Math.abs(value-[29,96,2/3][i])<(i===2?.005:1e-8))return ['Correct. 22 connection weights plus 7 neuron biases.','Correct. Both paths through c contribute to its gradient.','Correct. The last a leads to the end marker.'][i];
 return i===0&&value===22?'You counted all the weights. How many neurons need biases?':['Count connections between adjacent layers, then add one bias per non-input neuron.','Multiply 2 × (a × b) by the derivative of a × b with respect to b.','Count every a, even the final one. How many are followed by n?'][i];
}
function xorView(){
 return `<dialog id="film" aria-label="XOR video"><div><strong>Watch the machine learn</strong><button id="close-film">Close ×</button></div><video controls playsinline preload="none" src="watch-xor-learn.mp4"></video><a href="${readme}#watch-the-machine-learn">Text walkthrough ↗</a></dialog>
 <section class="machine"><div class="machine-top"><div class="mode" aria-label="Activation function"><button data-relu="1" aria-pressed="true">With ReLU</button><button data-relu="0" aria-pressed="false">Without ReLU</button></div>
 <div class="micro">STEP &nbsp;<b id="step-num">11</b> / 200</div></div>
 <div class="visual"><div id="nodes"></div><div class="results"><div class="result-row micro"><span>INPUT</span><span>OUTPUT</span><span>TARGET</span></div>
 ${xorInputs.map(([a,b,t],j)=>`<button class="result-row" data-pair="${j}" aria-pressed="${j===2}"><span>${a} ${b}</span><strong id="score${j}"></strong><span>${t}</span></button>`).join('')}
 <div class="measure">Mean squared error <b id="mse"></b></div></div></div>
 <div class="transport"><button id="run">▶ Play</button><div class="rail"><input id="step" type="range" min="0" max="200" value="11" aria-label="Training step"></div>
 <div class="jumps">${[0,11,50,200].map(n=>`<button data-step="${n}">${n}</button>`).join('')}</div></div>
 </section><div id="reading" class="reading"></div>
 <div class="experiment"><b>Try it</b> Choose another input, drag the slider or switch off ReLU. Both runs start with identical weights and biases.</div>`;
}
function networkSVG(snapshot,j,active){
 const {w,rows}=snapshot, {h,k,score}=rows[j], [a,b]=xorInputs[j];
 const colors=['#8ccdff','#ffbf75','#bda4ff','#60ebc5'];
 const edge=(x,y,X,Y,v,amt,c)=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${c}" opacity="${Math.abs(amt)>.0001?.83:.25}" stroke-width="${1+Math.abs(v)*2.6}"/>`;
 const node=(x,y,name,value,c)=>`<g transform="translate(${x} ${y})"><circle r="39" fill="#11263e" stroke="${c}" stroke-width="1.7"/><text y="-8" font-size="13" fill="${c}">${name}</text><text y="15" fill="white" font-weight="bold" font-size="17">${value}</text></g>`;
 const weight=(x,y,val,col)=>`<rect x="${x-29}" y="${y-11}" width="58" height="22" rx="6" fill="#102139"/><text x="${x}" y="${y+5}" fill="${col}" font-size="13">${val.toFixed(2)}</text>`;
 return `<svg viewBox="0 0 540 275" role="img" aria-label="Input ${a} ${b}, hidden values ${h.toFixed(3)} and ${k.toFixed(3)}, score ${score.toFixed(3)}" text-anchor="middle">
 ${['INPUT',active?'HIDDEN · ReLU':'HIDDEN · LINEAR','OUTPUT'].map((n,i)=>`<text x="${[54,270,485][i]}" y="22" font-size="12" letter-spacing="1.7" fill="#adc3dc">${n}</text>`).join('')}
 ${[[54,87,270,87,w[0],a,colors[1]],[54,213,270,87,w[1],b,colors[1]],[54,87,270,213,w[3],a,colors[2]],[54,213,270,213,w[4],b,colors[2]],[270,87,485,150,w[6],h,colors[1]],[270,213,485,150,w[7],k,colors[2]]].map(p=>edge(...p)).join('')}
 ${weight(127,87,w[0],colors[1])}${weight(127,170,w[1],colors[1])}${weight(127,130,w[3],colors[2])}${weight(127,213,w[4],colors[2])}
 ${weight(377,118,w[6],colors[1])}${weight(377,182,w[7],colors[2])}
 ${node(54,87,'A',a,colors[0])}${node(54,213,'B',b,colors[0])}${node(270,87,'H1',h.toFixed(3),colors[1])}${node(270,213,'H2',k.toFixed(3),colors[2])}${node(485,150,'Score',score.toFixed(3),colors[3])}</svg>`;
}
function initXor(){
 const slider=$('#step'),run=$('#run'),film=$('#film');
 let current=state.study?.xor||{};
 let step=Number.isInteger(current.step)&&current.step>=0&&current.step<=200?current.step:11;
 let active=current.active===0?0:1, pair=[0,1,2,3].includes(current.pair)?current.pair:2;
 function draw(){
   const snap=runs[active][step], correct=snap.rows.filter(r=>r.correct).length;
   slider.value=step;$('#step-num').textContent=step;
   $('#nodes').innerHTML=networkSVG(snap,pair,active);
   $('#mse').textContent=snap.mse.toFixed(8);
   snap.rows.forEach((r,j)=>{
     const score=$('#score'+j);
     score.textContent=r.score.toFixed(3)+(r.correct?' ✓':' ×');
     score.style.color=r.correct?'#65ecc7':'#ffbe7e';
     score.parentElement.setAttribute('aria-pressed',j===pair);
   });
   document.querySelectorAll('[data-relu]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.relu)===active));
   document.querySelectorAll('[data-step]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.step)===step));
   const tip=!active?'Without ReLU the layers collapse into one affine function. Watch all four scores approach 0.5.':step<11?'A score of 0.5 or higher predicts 1. Follow input 10 as it approaches that cutoff.':step===11?'Input 10 just crossed 0.5. Its score is only 0.512, so training can still reduce the error.':step<100?'The labels are unchanged, but each prediction is moving closer to its target. Compare the loss at steps 11 and 50.':'Choose 01, then 10. The two hidden neurons now respond to different patterns.';
   $('#reading').innerHTML=`<strong>${correct}/4 correct</strong><span>${tip}</span>`;
   if(playing===null)run.textContent=step===200?'↻ Replay':'▶ Play';
 }
 function persist(){
   state.study={...state.study,xor:{step,active,pair}};save();
 }
 function pause(){stopTraining();draw();persist()}
 slider.oninput=()=>{stopTraining();step=Number(slider.value);draw()};
 slider.onchange=persist;
 document.querySelectorAll('[data-pair],[data-relu],[data-step]').forEach(btn=>btn.onclick=()=>{
   const d=btn.dataset;
   if(d.pair!==undefined)pair=Number(d.pair);
   if(d.relu!==undefined)active=Number(d.relu);
   if(d.step!==undefined)step=Number(d.step);
   pause();
 });
 run.onclick=()=>{
   if(playing!==null)return pause();
   if(step===200)step=0;
   run.textContent='Ⅱ Pause';draw();
   playing=setInterval(()=>{
     step++;
     if(step===200||(step===11&&active))pause();else draw();
   },60);
 };
 $('#watch').onclick=()=>{pause();film.showModal();film.querySelector('video').play().catch(()=>{})};
 $('#close-film').onclick=()=>film.close();
 film.onclose=()=>film.querySelector('video').pause();
 draw();
}
function backwardView(){
 return `<section class="machine derivation">
 <div class="machine-top"><span class="micro">FORWARD PASS</span><label>Choose a &nbsp;<input id="input-a" type="range" min="1" max="6" value="2"></label></div>
 <div id="trace"></div>
 <button id="reverse">Trace backward</button><div id="reverse-result" aria-live="polite"></div></section>
 <div class="reading"><strong>Why add twice?</strong><span>In c × c the same value appears on both sides. Each path contributes c to the derivative. Using += keeps both contributions.</span></div>
 <div class="experiment"><b>Try it</b> Double a. Before tracing backward, predict which gradient doubles and which one quadruples.</div>`;
}
function initBackward(){
 const el=$('#input-a'),out=$('#reverse-result');
 function reset(){
   const v=Number(el.value),c=v*3;
   $('#trace').innerHTML=[['Inputs','a = '+v+', b = 3'],['c = a × b',c],['Loss = c × c',c*c]].map(([n,x])=>`<div><span>${n}</span><strong>${x}</strong></div>`).join('<i>→</i>');
   out.innerHTML='';$('#reverse').textContent='Trace backward';
 }
 el.oninput=reset;
 $('#reverse').onclick=()=>{
   const v=Number(el.value),c=3*v;
   out.innerHTML=`<p>Loss to c &nbsp;·&nbsp; ${c} + ${c} = <b>${2*c}</b></p><p>Gradient for a &nbsp;·&nbsp; ${2*c} × 3 = <b>${6*c}</b></p><p>Gradient for b &nbsp;·&nbsp; ${2*c} × ${v} = <b>${2*c*v}</b></p>`;
   $('#reverse').textContent='Recalculate gradients';
 };reset();
}
// Count transitions separately per word. Start and end have distinct roles.
function pairsFor(raw){
 const words=raw.toLowerCase().match(/[a-z]+/g)||[];
 const counts=new Map(),vocab=new Set();
 for(const word of words){
   let prev='^';
   for(const c of word+'$'){
     vocab.add(c);
     if(!counts.has(prev))counts.set(prev,new Map());
     const row=counts.get(prev);
     row.set(c,(row.get(c)||0)+1);prev=c;
   }
 }
 return {counts,vocab};
}
function followers(model,token,alpha){
 const row=model.counts.get(token);
 if(!row)return [];
 const sum=[...row.values()].reduce((s,x)=>s+x,0)+alpha*model.vocab.size;
 return [...model.vocab].map(c=>({c,n:row.get(c)||0,p:((row.get(c)||0)+alpha)/sum})).sort((a,b)=>b.p-a.p);
}
function bigramView(){
 return `<section class="machine language">
 <div class="corpus"><label for="words">Training words</label><input id="words" maxlength="200" value="banana" spellcheck="false">
 <small>Separate words with spaces. Use letters A–Z.</small>
 <div id="letters"></div>
 <div class="mode"><button id="names">Try names</button><button id="banana">Reset</button></div>
 <label class="smooth"><input type="checkbox" id="smooth"> Add one to every count</label></div>
 <div><div class="micro" id="next-caption"></div><div id="distribution"></div></div></section>
 <div class="reading" id="characters"></div>
 <div class="experiment"><b>Try it</b> Select a letter to see what came next. Add one to every possible count to give unseen pairs a chance. This is called <b>smoothing</b>.</div>
 <details class="card python"><summary>Rebuild the bigram in plain Python</summary>
 <pre>from collections import Counter
from math import log

train = ["banana"]
test = ["ban"]
vocab = set("".join(train) + "$")
counts = {}
for word in train:
    for a, b in zip("^" + word, word + "$"):
        counts.setdefault(a, Counter())[b] += 1

def probability(a, b):
    row = counts.get(a, Counter())
    return (row[b] + 1) / (sum(row.values()) + len(vocab))

losses = []
for word in test:
    assert set(word) &lt;= vocab
    for a, b in zip("^" + word, word + "$"):
        losses.append(-log(probability(a, b)))
print("Bigram", sum(losses) / len(losses))
print("Uniform", log(len(vocab)))</pre>
 <p>Turn smoothing on to match the code. The test word “ban” stays out of training. A smaller average negative log probability means the model assigned more probability to the actual next characters on this test. One word is only a demonstration.</p></details>`;
}
function initCharacters(){
 const words=$('#words'),smooth=$('#smooth');
 let chosen='a';
 function show(){
   const model=pairsFor(words.value);
   if(!model.counts.has(chosen))chosen='^';
   const rs=followers(model,chosen,Number(smooth.checked));
   $('#letters').innerHTML=[...model.counts.keys()].map(c=>`<button aria-pressed="${chosen===c}" data-char="${c}">${c==='^'?'Start':c}</button>`).join('');
   $('#next-caption').textContent=chosen==='^'?'FIRST CHARACTER':'AFTER “'+chosen+'”';
   $('#distribution').innerHTML=rs.filter(r=>r.p).map(r=>`<div><span>${r.c==='$'?'End':r.c}</span><i><i style="width:${r.p*100}%"></i></i><span>${(r.p*100).toFixed(1)}%</span></div>`).join('');
   const sum=rs.reduce((s,r)=>s+r.n,0),best=rs[0],alpha=Number(smooth.checked);
   $('#characters').innerHTML=best?`<strong>${chosen==='^'?'Start':chosen} → ${best.c==='$'?'End':best.c}</strong><span>${best.n} of ${sum} observed transitions.${alpha?' After smoothing, '+(best.n+1)+' / '+(sum+rs.length)+' = ':' '}${(best.p*100).toFixed(1)}% probability. “End” counts as a possible next token.</span>`:'Enter at least one word using letters A–Z.';
 }
 $('#letters').onclick=e=>{if(e.target.dataset.char){chosen=e.target.dataset.char;show();document.querySelector('[data-char="'+chosen+'"]').focus()}};
 $('#names').onclick=()=>{words.value='anna ana ava';chosen='a';show()};
 $('#banana').onclick=()=>{words.value='banana';chosen='a';smooth.checked=false;show()};
 words.oninput=show;smooth.onchange=show;show();
}
function mountStudy(){
 if(page!=='overview')return;
 rememberLesson();
 const i=activeLesson();
 if(i<0)return;
 [initXor,initBackward,initCharacters][i]();
 $('#knowledge').onsubmit=e=>{
   e.preventDefault();e.stopPropagation();
   $('#feedback').textContent=checkGuess(i,e.target.elements.guess.value);
 };
}
