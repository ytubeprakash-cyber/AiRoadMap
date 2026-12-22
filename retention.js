// Browser companion to week02_classifier.ipynb. Same task and split sizes,
// different seeded samples. Only the training split contributes gradients.
function retentionExperiment() {
  let seed = 42;
  const rand = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) + .5) / 4294967296;
  const normal = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());
  const rows = Array.from({length:300}, () => {
    const x = [normal(), normal(), normal(), 1];
    return {x, y:Number(1.5*x[0]+x[1]-.5*x[2]+.3*normal()>0)};
  });
  const train = rows.slice(0,210), val = rows.slice(210,255), test = rows.slice(255);
  const score = (w,x) => w.reduce((sum,v,i) => sum+v*x[i],0);
  const predict = (w,x) => 1/(1+Math.exp(-score(w,x)));
  function loss(data,w) {
    return data.reduce((sum,r)=>sum+Math.log1p(Math.exp((1-2*r.y)*score(w,r.x))),0)/data.length;
  }
  const runs = [.01,.1,1].map(rate=>{
    const w = [0,0,0,0], curve = [loss(val,w)];
    for(let step=0;step<100;step++){
      const g=[0,0,0,0];
      for(const {x,y} of train){
        const err=predict(w,x)-y;
        for(let j=0;j<4;j++) g[j]+=err*x[j];
      }
      for(let j=0;j<4;j++) w[j]-=rate*g[j]/train.length;
      curve.push(loss(val,w));
    }
    return {rate,w,curve};
  });
  const best=runs.reduce((a,b)=>a.curve[100]<b.curve[100]?a:b);
  const majority=Number(train.reduce((s,r)=>s+r.y,0)>=train.length/2);
  const correct=test.filter(r=>Number(predict(best.w,r.x)>=.5)===r.y).length;
  const baseline=test.filter(r=>majority===r.y).length;
  return {runs,best,correct,baseline,n:test.length,probability:x=>predict(best.w,[...x,1])};
}

function retentionView(){
  const {runs,best,correct,baseline,n}=retentionExperiment();
  const colors=['#a34912','#475ec7','#047566'];
  return `<article class="cv-paper cv-demo">
    <div class="cv-tag">Interactive experiment · Synthetic data</div>
    <h1>Will this user return tomorrow?</h1>
    <p>Adjust a simulated session to see how a logistic regression model scores it. Training and prediction run in this browser. The demo collects no activity data.</p>
    <div class="cv-controls">
      <div>${['Time in app','Screens visited','Taps'].map((name,i)=>`<label>${name} <output id="cv-v${i}"></output><input type="range" min="-2" max="2" value="${[.5,.2,0][i]}" step=".1" data-feature="${i}"></label>`).join('')}</div>
      <div class="cv-prob" aria-live="polite">Model estimate<strong id="cv-estimate"></strong><span id="cv-label"></span></div>
    </div>
    <p>Each slider measures standard deviations from the average. Zero means typical usage. The simulated rule gives taps a negative weight, so adding taps can lower the score even when time stays fixed.</p>
    <h2>How the model was selected</h2>
    <p>Three models started at zero and trained on the same 210 sessions. The lowest loss on 45 validation sessions determined which model to test.</p>
    <figure><figcaption>Validation loss over 100 epochs · lower is better</figcaption>
    <svg viewBox="0 0 520 195" role="img" aria-label="Validation loss decreases fastest at learning rate ${best.rate}">
    ${[0,.2,.4,.6].map(v=>`<path d="M40 ${166-v*216}H502" stroke="#dce5f1"/><text x="3" y="${171-v*216}">${v.toFixed(1)}</text>`).join('')}
    ${[0,25,50,75,100].map(v=>`<text x="${40+v*4.62}" y="189" text-anchor="middle">${v}</text>`).join('')}
    ${runs.map((r,i)=>`<polyline fill="none" stroke="${colors[i]}" stroke-width="3" points="${r.curve.map((v,j)=>[40+j*4.62,166-v*216].join(',')).join(' ')}"/>`).join('')}</svg>
    <div class="cv-legend">${runs.map((r,i)=>`<b style="color:${colors[i]}">Rate ${r.rate} → ${r.curve[100].toFixed(3)}</b>`).join('')}</div></figure>
    <h2>Held-out results</h2>
    <p>The selected model (rate ${best.rate}) classified <b>${correct} of ${n}</b> unseen sessions correctly. Always predicting the training set’s most common label got <b>${baseline} of ${n}</b> right.</p>
    <p>The labels follow a linear rule with added noise. These scores describe this simulation only. The <a href="${cvRepo}/blob/branchx/notebooks/week02_classifier.ipynb">PyTorch notebook</a> uses a different random generator and initialization. <a href="${cvRepo}/blob/main/retention.js">Read the browser code ↗</a></p>
  </article>`;
}
function mountRetention(){
  const model=retentionExperiment(), sliders=[...document.querySelectorAll('[data-feature]')];
  function update(){
    const x=sliders.map((el,i)=>{
      const v=Number(el.value);
      document.querySelector('#cv-v'+i).textContent=(v>0?'+':'')+v.toFixed(1);
      return v;
    });
    const p=model.probability(x);
    document.querySelector('#cv-estimate').textContent=(100*p).toFixed(1)+'%';
    document.querySelector('#cv-label').textContent=p>=.5?'Likely to return':'Unlikely to return';
  }
  sliders.forEach(el=>el.oninput=update);
  update();
}
