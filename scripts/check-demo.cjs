// Manual local smoke test against scripts.demo on loopback. Only uses the public FLEURS clip.
const {PDFDocument}=require('pdf-lib');
const {chromium}=require('../kaggle/dist/browser-test/node_modules/playwright-core'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
(async()=>{
 const output=path.resolve('kaggle/dist/browser-test');
 const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:['--disable-background-networking']});
 try{
 const page=await browser.newPage({viewport:{width:1400,height:1050},acceptDownloads:true});page.setDefaultTimeout(14000);
 const errors=[],calls=[]; page.on('pageerror',e=>errors.push(e.message));page.on('request',req=>{if(req.url().includes('/api/v1'))calls.push(req.method()+' '+req.url().split('api/v1')[1])});
 const url=require("./demo-url.cjs");
 async function shot(name){
  await page.evaluate(()=>document.fonts.ready); await page.waitForTimeout(240);
  const size=await page.evaluate(()=>[document.documentElement.scrollWidth,innerWidth]);
  assert(size[0]<=size[1],name+' overflow '+size);
  await page.screenshot({path:output+'/'+name+'.png',fullPage:true});
 }
 const click=name=>page.getByRole('button',{name,exact:true}).first().click();
 async function pdf(name){
 const waiting=page.waitForEvent('download',{timeout:20000});
 await click('Download PDF');const file=await waiting;await file.saveAs(output+'/'+name+'.pdf');
 const data=fs.readFileSync(output+'/'+name+'.pdf');
 assert.equal(data.toString('ascii',0,4),'%PDF'); const doc=await PDFDocument.load(data);
  assert(doc.getPageCount()>=(name==='long'?2:1));
  assert.equal(doc.getTitle(),'SADA Shield | Analysis report');
  console.log('Downloaded',name,data.length,'bytes',doc.getPageCount(),'pages');
 }
 await page.goto(url);await shot('desktop');
 await page.getByRole('link',{name:'Analyze text',exact:true}).click();
 await page.getByRole('textbox').fill('موعد الطبيب غدا الساعة الثالثة بعد الظهر');
 await click('Analyze transcript');await page.getByText('Model result',{exact:true}).waitFor();
 const camel=(await (await page.request.get(url+'/api/v1/live/status')).json()).camel?.available;
 await click('Compare CAMeLBERT-DA');
 if(camel) await page.locator('.comparison').getByText(/(Live inference|Cached local inference) · CAMeLBERT-DA/).waitFor({timeout:90000});
 else await page.getByRole('alert').waitFor();
 await shot('text'); await pdf('text');
 await page.goto(url+'/audio');await page.locator('input[type=file]').setInputFiles(path.resolve('apps/api/data/phase-2a/samples/human-0.wav'));
 await page.waitForFunction(()=>document.querySelector('audio')?.duration>0);
 await page.locator('audio').evaluate(async a=>{await a.play();a.pause()});
 await click('Analyze recording');
 await page.getByText('3 of 3 stages finished',{exact:true}).waitFor({timeout:150000});
 const body=await page.locator('main').innerText();assert(body.includes('faster-whisper-tiny')&&body.includes('AASIST-L'));
 assert((await page.getByRole('textbox').inputValue()).length>1);
 await page.getByRole('textbox').fill('موعد الطبيب غدا الساعة الثالثة بعد الظهر');
 await click('Reanalyze fraud');await page.getByText(/Revision 2 · Analyst correction/).waitFor();
 await page.getByText('3 of 3 stages finished',{exact:true}).waitFor();
 assert.equal(calls.filter(x=>x.split('?')[0]==='POST /audio/analyses').length,1);assert.equal(calls.filter(x=>x.startsWith('PUT ')).length,1);
 await shot('audio');await pdf('audio');
 await page.setViewportSize({width:375,height:824});await shot('audio-mobile');
 await page.goto(url+'/history');await page.locator('details').first().waitFor();assert.equal(await page.locator('details').count(),3);
 await page.locator('summary').first().click();await shot('history-mobile');await pdf('history');
 await click('Clear history');await click('Confirm clear');await page.getByText('No analyses yet').waitFor();
 await page.goto(url);await shot('mobile');await click('Toggle navigation');await page.getByRole('link',{name:'Models',exact:true}).click();await shot('models-mobile');
 for(const route of ['audio','text','health','modules','modules/fraud-nlp','history']){await page.goto(url+'/'+route);await shot(route.replaceAll('/','-')+'-small');}
 await page.setViewportSize({width:360,height:820});
 await page.goto(url+'/text');
 await page.getByRole('textbox').fill('موعد الطبيب غدا الساعة الثالثة بعد الظهر '.repeat(170).slice(0,7950));
 await click('Analyze transcript');await pdf('long');
 if(process.env.SADA_DEMO_MP3){
  await page.goto(url+'/audio');
  await page.locator('input[type=file]').setInputFiles(path.resolve(process.env.SADA_DEMO_MP3));
  await click('Analyze recording');
  await page.getByText('3 of 3 stages finished',{exact:true}).waitFor({timeout:150000});
  const result=await page.locator('main').innerText();
  for(const model of ['faster-whisper-tiny','NAVER/AASIST-L','aslc448-v5-tfidf-lr-v1'])assert(result.includes(model),model);
  console.log('PASS MP3 upload and inference');
 }else console.log('SKIP MP3 check: set SADA_DEMO_MP3 to the authorized FLEURS transcode.');
 for(const width of [320,360,768,851,1024,1440]){
  await page.setViewportSize({width,height:900});
  for(const route of ['','audio','text','history','models','health','modules']){
   await page.goto(url+'/'+route);
   await page.evaluate(()=>document.fonts.ready);
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),route+' '+width);
  }
 }
 console.log('PASS 42 responsive checks');
 assert.deepEqual(errors,[]);console.log('PASS browser desktop/mobile, playback, analysis, correction, experimental status, PDF, clear history',calls.length);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});