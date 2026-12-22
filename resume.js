// Keep the public résumé independent of local study records, drafts and self-reported ticks.
const cvRepo='https://github.com/ytubeprakash-cyber/AiRoadMap';
const cvSite='https://airoadmap-taupe.vercel.app/';
function cvJob(company,role,date,items){
  return `<section class="cv-job"><div class="cv-line"><h3>${company} <span>· ${role}</span></h3><span>${date}</span></div>
    <ul>${items.map(x=>`<li>${x}</li>`).join('')}</ul></section>`;
}
function currentCV(){
  return `<article class="cv-paper cv-current">
    <div class="cv-tag">Bengaluru, India</div>
    <h1>Saurav Prakash</h1>
    <div class="cv-role">Senior Mobile Engineer · Android, Flutter &amp; Applied AI</div>
    <div class="cv-contact"><a href="https://www.linkedin.com/in/saurav-p-43682b52/">LinkedIn</a>
    <a href="https://github.com/prakashsrv">GitHub</a><a href="${cvRepo}/tree/branchx">ML notebooks</a>
    <a href="${cvSite}#resume">airoadmap-taupe.vercel.app/#resume</a></div>
    <p>Mobile engineer with nine years of experience shipping Android and iOS apps. Built a cross-platform virtual try-on SDK and designed offline sync for ships with intermittent connectivity. Now building and evaluating small models in Python and PyTorch.</p>
    <h2>Experience</h2>
    ${cvJob('Routeware','Mobile Software Engineer','Aug 2026 – Present',[
      'Develop mobile features and API integrations for ReCollect so residents can check collection schedules and report missed pickups.',
      'Support releases across customer apps and develop sign-in and password reset flows.',
      '<b>Upcoming work</b> · Applied AI at Routeware.'
    ])}
    ${cvJob('GeoServes · Scorpio Shipping Group','Lead Mobile Engineer','Sep 2024 – Apr 2026',[
      'Led GeoOne from concept to Android and iOS release in under six months. Teams across 20+ ports in at least seven countries used the app to manage port calls and fuel approvals.',
      'Designed a Flutter sync queue with background retries and conflict handling for intermittent satellite connections. Mentored two developers.'
    ])}
    ${cvJob('Atlas','Lead Mobile Engineer, contract','Feb 2024 – Aug 2024',[
      'Shipped a Flutter travel marketplace on Android and iOS in under five months. Integrated Mapbox and Google Places so travellers could explore itineraries before booking.'
    ])}
    ${cvJob('Lenskart','Software Development Engineer II','Jun 2021 – Feb 2024',[
      'Built a virtual try-on SDK in Kotlin and Swift using MediaPipe and OpenGL to render eyewear over a live camera view.',
      'Led the launch of Aqualens, which passed 100,000 downloads in six months. Worked on crash and responsiveness issues in the main Lenskart Android app.'
    ])}
    ${cvJob('Oye Loans','Software Engineer II','Mar 2020 – Oct 2020',[
      'Built a Kotlin collections app with offline storage in Room and automated the release pipeline.'
    ])}
    ${cvJob('HighApe','Android Developer','Jun 2017 – Oct 2019',[
      'Built the ticketing app and QR entry scanner as the sole mobile engineer. The app handled 50,000+ orders in its first 18 months.'
    ])}
    <h2>Selected machine learning projects</h2>
    <div class="cv-work"><h3>Next-day app return classifier <a class="cv-live" href="#resume/demo">Try demo ↗</a></h3>
    <p>Compared three learning rates on 300 simulated sessions in <a href="${cvRepo}/blob/branchx/notebooks/week02_classifier.ipynb">PyTorch</a>. A separate <a href="${cvSite}#resume/demo">browser implementation</a> classified 43 of 45 held-out synthetic sessions correctly, versus 21 for the majority baseline.</p></div>
    <div class="cv-work"><h3>Automatic differentiation engine <a class="cv-live" href="#overview/xor">See training ↗</a></h3>
    <p>Implemented reverse-mode differentiation in <a href="${cvRepo}/blob/branchx/notebooks/week03_backprop.ipynb">Python</a> and checked gradients against finite differences and PyTorch. Trained a <a href="${cvRepo}/tree/branchx#watch-the-machine-learn">nine-parameter XOR network</a> to classify all four inputs correctly in 200 updates.</p></div>
    <h2>Skills &amp; education</h2>
    <p><b>Mobile</b> · Kotlin, Java, Jetpack Compose, Flutter, Dart, Swift, Room, Firebase, CI/CD<br>
    <b>ML &amp; graphics</b> · Python, NumPy, PyTorch, MediaPipe, OpenGL<br>
    <b>B.Tech</b> · Electronics &amp; Communication, Sikkim Manipal University · 2016</p>
  </article>`;
}

const cvPlans=[
  {name:'Tiny GPT from scratch',week:4,period:'Weeks 4–8',tech:'Python · PyTorch',
   line:'Trained a small decoder-only transformer from random weights and compared it with a character bigram on the same held-out text.',
   steps:['Start with a character bigram and a public-domain corpus. Split by document before training.','Train a 1–10M parameter GPT. Compare validation loss using the same character vocabulary.','Publish the config, checkpoint, loss curves and samples. Explain one failure and reproduce it from a clean checkout.'],
   proof:'Record the parameter count, held-out loss for both models, training time and hardware.'},
  {name:'Offline Android assistant',week:16,period:'Weeks 16 & 19',tech:'Kotlin · Compose · On-device inference',
   line:'Built an Android assistant that runs without a network connection and measured the trade-off between model size, response time and answer quality.',
   steps:['Choose a small model licensed for device use. Build a Compose screen that summarises sample notes locally.','Benchmark two quantized variants on the same phone with 30 fixed prompts. Test in airplane mode.','Share a screen recording, benchmark script and examples where compression changed the meaning.'],
   proof:'Report device model, peak memory, first-token latency, tokens per second and the quality rubric.'},
  {name:'Waste collection assistant',week:17,period:'Weeks 17–20',tech:'Flutter · FastAPI · Retrieval-augmented generation',
   line:'Built a mobile assistant that answers collection questions with source citations and asks for clarification when the published rules are insufficient.',
   steps:['Use public municipal guidance or synthetic schedules. Keep employer and resident data out of the project.','Serve search and answers through FastAPI. Show source passages, dates and a fallback on Flutter.','Compare retrieval with a prompt-only baseline on 50 unseen questions. Include ambiguous requests and missing information.'],
   proof:'Publish the questions, citation accuracy, correct abstentions, p95 latency and cost per answer.'}
];
function futureCV(){
  return `<article class="cv-paper cv-future">
    <div class="cv-tag">Target résumé · Planned work</div>
    <h1>Saurav Prakash</h1>
    <div class="cv-role">Applied AI Engineer · Mobile &amp; On-Device ML</div>
    <p>Target profile for roles that combine model training, backend services and mobile deployment. The three project descriptions below are drafts to use only after completing and verifying each build.</p>
    <section class="cv-plan"><div class="cv-tag">Routeware · Upcoming responsibility</div>
      <h2>Applied AI at Routeware</h2><p>My next area of work at Routeware is applied AI. The projects below are independent portfolio plans.</p>
      <details><summary>How to document the first work project</summary>
        <p>Once the scope is agreed, record the user problem, your contribution and the existing baseline. Compare quality, latency and error rates on a fixed evaluation set. Distinguish a prototype from a production release.</p>
        <p>For the public résumé, use only approved descriptions and results. Keep customer data, internal code and unpublished metrics private.</p>
      </details></section>
    ${cvPlans.map((p,i)=>`<section class="cv-plan">
      <div class="cv-tag">0${i+1} &nbsp; / &nbsp; Planned · ${p.period}</div><h2>${p.name}</h2>
      <b>${p.tech}</b><p class="cv-quote"><strong>Draft after completion</strong>${p.line}</p>
      <details ${i===0?'open':''}><summary>Build steps and evidence</summary>
      <ol>${p.steps.map(s=>`<li>${s}</li>`).join('')}</ol><p>${p.proof}</p></details>
      <a href="#roadmap/${p.week}">Open week ${p.week} →</a></section>`).join('')}
  </article>`;
}
function resumeView(){
  const mode=location.hash.split('/')[1], next=mode==='next', demo=mode==='demo';
  return `<div class="cv">
   <div class="cv-top"><div class="cv-tabs">${[['','Résumé'],['demo','Live demo'],['next','Target résumé']].map(([id,name])=>`<a href="#resume${id?'/'+id:''}" ${(id===(next||demo?mode:''))?'aria-current="page"':''}>${name}</a>`).join('')}</div>
   <a class="cv-download" download href="Saurav-Prakash-Resume.pdf">↓ &nbsp; Download current PDF</a></div>
   <div class="cv-grid">${next?futureCV():demo?retentionView():currentCV()}
    <div class="cv-side">
     ${next?`<h2>Before adding a project</h2><p>Link the code, include a reproducible result and describe one limitation. Save drafts in Project studio. Private notes stay off the public résumé.</p><a href="#projects">Project studio →</a><a href="#resume">Current résumé →</a>`:
       demo?`<h2>Reproduce the experiment</h2><p>Change one input at a time. What happens if you visit more screens but keep time and taps fixed?</p><a href="${cvRepo}/blob/main/retention.js">View source ↗</a><a href="#roadmap/2">Study week 2 →</a><a href="#resume">Back to résumé →</a>`:
       `<h2>Project walkthroughs</h2><p>Explore the models behind the résumé.</p><a href="#resume/demo">Try the classifier →</a><a href="#overview/xor">Watch XOR learn →</a><a href="${cvRepo}/tree/branchx/notebooks">Read the notebooks ↗</a>
       <h2>What comes next</h2><p>Three planned projects connect mobile engineering to applied AI. They’re separate from the current PDF.</p><a href="#resume/next">Preview target résumé →</a>`}
    </div>
   </div></div>`;
}
