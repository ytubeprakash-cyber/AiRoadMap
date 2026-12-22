import vm from 'node:vm';import{readFileSync}from'node:fs';import assert from'node:assert/strict';
const elements=new Map();const storage=new Map();
const document={querySelectorAll:()=>[],querySelector:s=>{if(!elements.has(s))elements.set(s,{innerHTML:'',textContent:'',value:s==='#input-a'?'2':s==='#words'?'banana':'',checked:false,style:{},parentElement:{setAttribute(){}},classList:{add(){},remove(){}}});return elements.get(s)},addEventListener(){}};
const context=vm.createContext({document,location:{hash:''},window:{addEventListener(){}},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},console,Date,JSON,setTimeout,Number,Math,Object,String,Array,confirm:()=>true});
vm.runInContext(readFileSync('curriculum.js','utf8')+'\n'+readFileSync('labs.js','utf8')+'\n'+readFileSync('recall.js','utf8')+'\n'+readFileSync('study.js','utf8')+'\n'+readFileSync('progress.js','utf8')+'\n'+readFileSync('retention.js','utf8')+'\n'+readFileSync('resume.js','utf8')+'\n'+readFileSync('app.js','utf8'),context);
vm.runInContext(`
if(weeks.length!==24||weeks.reduce((n,w)=>n+w.tasks.length,0)!==120)throw Error('Invalid curriculum');
for(const p of navigation){location.hash='#'+p[0];filter='All';render();if(!$('#content').innerHTML.length)throw Error('Empty view '+p[0])}
for(const l of labs){location.hash='#labs/'+l.id;render();if(!$('#content').innerHTML.includes(l.name))throw Error('Lab view '+l.id)}
if(!weeks.every(w=>w.concepts.length>=3))throw Error('Missing concepts');
for(const id of Object.values(weekLab))if(!labs.some(l=>l.id===id))throw Error('Bad week lab '+id);
for(const w of weeks)if(!resources[w.resource])throw Error('Missing resource '+w.resource);
{let w=0,b=0;for(let i=0;i<300;i++)({w,b}=gdStep(w,b,0.05));if(Math.abs(w-2.5)>0.4||gdLoss(w,b)>0.2)throw Error('GD did not converge '+w);let d=0,e=0;for(let i=0;i<60;i++)({w:d,b:e}=gdStep(d,e,0.6));if(Number.isFinite(gdLoss(d,e))&&gdLoss(d,e)<1e4)throw Error('GD should diverge at lr 0.6')}
{const t='the lowest the newest the widest',m=bpeTrain(t,30),enc=bpeEncode(t,m);if(enc.join('').replace(/·/g,' ')!==t)throw Error('BPE roundtrip');if(enc.length>=[...t].length)throw Error('BPE did not compress');if(bpeEncode('xyz',m).join('')!=='xyz')throw Error('BPE unknown word')}
{const L=samplingTokens.map(t=>t[1]);const g=sampleDist(L,0,10,1).final;if(g[0]!==1||g.filter(Boolean).length!==1)throw Error('Greedy');const k=sampleDist(L,1,3,1).final;if(k.filter(Boolean).length!==3||Math.abs(k.reduce((a,b)=>a+b)-1)>1e-9)throw Error('top-k');const p=sampleDist(L,1,10,0.5).final;if(p.filter(Boolean).length>=10)throw Error('top-p')}
{if(retrieve('android main thread blocked')[0].title!=='Android ANR')throw Error('Retrieval rank');if(retrieve('memory during generation')[0].title!=='KV cache')throw Error('Retrieval KV')}
if(agentSteps.length!==4||agentSteps.at(-1).stop!=='end_turn')throw Error('Agent steps');
if(recall.length!==weeks.length)throw Error('Recall coverage');
for(const w of weeks){
 if(!recallCard(w.id).includes(recall[w.id-1][1])||!weekRoom(w).includes(w.title))throw Error('Week room');
}
for(const l of lessons){
 location.hash='#overview/'+l[0];render();
 if(!$('#content').innerHTML.includes(l[2]))throw Error('Lesson missing');
}
if(!$('#distribution').innerHTML.includes('66.7%'))throw Error('Bigram display');
const bm=pairsFor('banana'), dist=followers(bm,'a',0);
if(dist[0].c!=='n'||dist[0].p!==2/3||dist[1].c!=='$')throw Error('End token');
if(followers(bm,'a',1)[0].p!==3/7||pairsFor('ana bob').counts.get('a').has('b'))throw Error('Boundaries');
if(![29,96,'2/3'].every((s,i)=>checkGuess(i,String(s)).startsWith('Correct')))throw Error('Feedback');
const [linear,relu]=runs;
if(relu.findIndex(r=>r.rows.every(v=>v.correct))!==11||Math.abs(relu[200].mse-8.353601672757345e-7)>1e-12||Math.abs(linear[200].mse-0.2500056906275651)>1e-10)throw Error('Seed 14 parity');
location.hash='#overview/xor';render();
$('#step').value='200';$('#step').oninput();$('#step').onchange();
if($('#mse').textContent!=='0.00000084'||state.study.xor.step!==200)throw Error('Slider');
location.hash='#overview/backward';render();$('#input-a').value=4;$('#input-a').oninput();$('#reverse').onclick();
if(!$('#reverse-result').innerHTML.includes('96'))throw Error('Reverse pass');
if(!tasks(weeks[3]).startsWith('<label')||tasks(weeks[3]).indexOf('4-1')>tasks(weeks[3]).indexOf('4-0'))throw Error('Split before training');
state.notes['recall-3']='<hello>';if(!recallCard(3).includes('&lt;hello&gt;'))throw Error('Unsafe recall text');
const allKeys=weeks.flatMap(w=>w.tasks.map((_,i)=>w.id+'-'+i));
const cvTest=retentionExperiment();
if(cvTest.correct!==43||cvTest.baseline!==21||cvTest.n!==45||cvTest.best.rate!==1)throw Error('Check CV results against the browser model');
if(cvTest.probability([-1,0,0])>=cvTest.probability([1,0,0]))throw Error('Unexpected feature effect');
location.hash='#resume';state.projects[0]={status:'Complete',evidence:'secret-draft'};
if(!resumeView().includes('Saurav Prakash')||resumeView().includes('secret-draft')||cvPlans.some(p=>resumeView().includes(p.name)))throw Error('Public resume scope');
location.hash='#resume/next';
if(!cvPlans.every(p=>resumeView().includes(p.name))||resumeView().includes('secret-draft'))throw Error('Planned builds');
location.hash='#resume/demo';
if(!resumeView().includes('43 of 45'))throw Error('Demo evaluation');
const publishedCount=publishedTaskIds.length;
if(new Set(publishedTaskIds).size!==publishedCount||!publishedTaskIds.every(key=>allKeys.includes(key)))throw Error('Invalid published IDs');
if(total()!==publishedCount)throw Error('Clean device baseline');
const publishedKey=publishedTaskIds[0], openKey=allKeys.find(k=>!publishedTasks.has(k));
const oldBackup=blank();
oldBackup.done[publishedKey]=false;
oldBackup.notes.example='my note';
oldBackup.settings.hours=9;
if(openKey)oldBackup.done[openKey]=true;
state=migrate(JSON.parse(JSON.stringify(oldBackup)));
if(!taskDone(publishedKey)||total()!==publishedCount+Number(!!openKey)||state.notes.example!=='my note'||state.settings.hours!==9)throw Error('Legacy merge');
if(!tasks(weeks[0]).includes('checked disabled')||tasks(weeks[0],2).includes('1-0'))throw Error('Published task display');
state.done[publishedKey]=true;
if(total()!==publishedCount+Number(!!openKey))throw Error('Duplicate');
state=blank();save();
if(total()!==publishedCount)throw Error('Fresh backup');

if(!validImport(JSON.parse(JSON.stringify(state))))throw Error('Roundtrip validation');
if(validImport({version:1}))throw Error('Invalid backup accepted');
state.sessions.push({date:'2026-11-17',week:'<script>',minutes:1,text:'bad'});if(validImport(state))throw Error('Invalid session accepted');
`,context);
assert.ok(storage.size===1);console.log('PASS: ten views, five labs (GD, BPE, sampling, retrieval, agent logic), 24 weeks / 120 tasks with concepts, progress, backup roundtrip and invalid-import rejection.');
