import {mkdirSync,copyFileSync} from 'node:fs';
mkdirSync('dist',{recursive:true});
for(const file of ['index.html','resume.css','resume.js','retention.js','Saurav-Prakash-Resume.pdf','style.css','curriculum.js','labs.js','app.js','progress.js','study.css','study.js','recall.js','watch-xor-learn.mp4'])copyFileSync(file,`dist/${file}`);
console.log('Static production build ready in dist/');
