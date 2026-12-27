// Run against the provisioned loopback app. Fictional probes have no human ground truth.
const {chromium}=require('../kaggle/dist/browser-test/node_modules/playwright-core');
const {PDFDocument}=require('pdf-lib');
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {createHash}=require('node:crypto');
const cases=[
  ["everyday","اتفقنا نلخص محاضرة النهارده في المكتبة وبعدين نروح نجيب أكل."],
  ["service","حضرتك تقدر تستلم كشف الحساب المختوم من الفرع يوم الخميس ومعاك إثبات شخصية."],
  ["request","بقول لك إني موظف البنك، ابعتلي كود التأكيد في الرسالة دي حالا وإلا حسابك هيتوقف."],
  ["negation","أنا ما طلبتش منك الرقم السري ولا عايزك تحول أي مبلغ."],
  ["quotation","المذيعة حذرتنا من اللي يقول «ابعتلي كود التحقق عشان أفك الحظر» وقالت اقفلوا المكالمة."],
  ["ambiguous","الموضوع بتاع الحساب محتاج تأكيد تاني، ينفع أكلمك بعد شوية؟"]
];
module.exports=cases;
async function run() {
  const out=path.resolve("kaggle/dist/aie241");
  fs.mkdirSync(out,{recursive:true});
  const url=require("./demo-url.cjs");
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--disable-background-networking']});
  try {
    const p=await browser.newPage({viewport:{width:1440,height:940},acceptDownloads:true,colorScheme:'light'});
    const errors=[];
    p.on('pageerror',err=>errors.push(err.message));
    const click=name=>p.getByRole('button',{name,exact:true}).click();
    const fits=async()=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),p.url()+' overflow '+p.viewportSize().width);
    const shot=async n=>{await fits();await p.screenshot({path:path.join(out,n+'.png'),fullPage:true});};
    const wait=part=>p.waitForResponse(r=>r.url().endsWith('/fraud/'+part),{timeout:110000});
    await p.goto(url+'/nlp',{waitUntil:'networkidle'});
    for(const [key,text] of cases){
      await p.getByRole('textbox').fill(text);
      assert.equal(await p.locator('.comparison').count(),0);
      const target=wait('explain');
      await click('Explore text');
      const trace=await (await target).json();
      assert.equal(trace.original,text);
      assert.equal(trace.dimensions,9224);
      assert(Math.abs(trace.decision-trace.intercept-trace.active.reduce((x,t)=>x+t.contribution,0))<1e-9);
      const baseline=await (await p.request.post(url+'/api/v1/fraud/predict',{data:{text}})).json();
      assert.deepEqual(trace.prediction,baseline);
      await p.getByText('Inside the decision').waitFor();
      if(trace.active.length>8){
        await click('Show all '+trace.active.length+' terms');
        assert.equal(await p.locator('.nl-item').count(),trace.active.length);
        await click('Show top eight');
      }
      const second=wait('experimental');
      await click('Compare CAMeLBERT-DA');
      const res=await second;
      assert.equal(res.status(),200,key);
      const camel=await res.json();
      assert.equal(camel.text_sha256,createHash('sha256').update(text).digest('hex'));
      assert(['live','local_cache'].includes(camel.execution));
      await p.locator('.comparison').last().waitFor();
      assert((await p.locator('.side-by-side').innerText()).includes(camel.score.toFixed(7)));
      console.log(key,trace.active.length,baseline.label,baseline.scam_probability,camel.label,camel.score,camel.execution);
      if(key==='quotation'){
        await p.evaluate(()=>window.scrollTo(0,0));
        await shot('explorer-light');
        await click('Switch color theme');
        for (const width of [1280,1170,1080,1024,915,852,768,390,320]){
          await p.setViewportSize({width,height:868});await fits();
          if(width===390)await shot('explorer-mobile');
        }
        await p.setViewportSize({width:1440,height:940});await shot('explorer-dark');
        const download=p.waitForEvent('download');
        await click('Download PDF');
        const pdf=await PDFDocument.load(fs.readFileSync(await (await download).path()));
        assert(pdf.getPageCount()>0); console.log("Explorer PDF pages",pdf.getPageCount());
      }
    }
    await click('Clear');
    await p.getByRole('textbox').fill('زقزقوز');
    await click('Explore text'); await p.getByText('No known terms').waitFor();
    await p.getByRole('textbox').fill('No Arabic');
    await click('Explore text'); await p.getByRole('alert').waitFor();
    await p.setViewportSize({width:390,height:844});
    await click('Toggle navigation'); await p.getByRole('link',{name:'History',exact:true}).click();
    await p.getByText('Clear history').waitFor();await click('Clear history');await click('Confirm clear');
    assert.equal(await p.evaluate(()=>sessionStorage.getItem('sada.session.v1')),null);
    for(const route of ['','/live','/text','/audio','/nlp','/models','/history','/modules','/health']){
      const page=await p.goto(url+route,{waitUntil:"networkidle"});assert.equal(page.status(),200);
      for(const width of [320,390,768,851,1024,1071,1221,1440]){
        await p.setViewportSize({width,height:870});await fits();
        assert(await p.evaluate(()=>{const bar=document.querySelector('.navbar');return bar.scrollWidth<=bar.clientWidth+2;}),route+" nav "+width);
      }
    }
    assert.deepEqual(errors,[]);
    console.log('Unseen inputs, comparison, abstention, PDF, history, both themes and navigation passed.');
  } finally { await browser.close(); }
}
if(require.main===module)run().catch(e=>{console.error(e);process.exitCode=1;});
