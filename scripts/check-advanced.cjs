// Private verification on loopback. No test doubles, downloads, or remote workers.
const {chromium} = require("../kaggle/dist/browser-test/node_modules/playwright-core");
const {PDFDocument} = require("pdf-lib");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");

const base = require("./demo-url.cjs");
const output = path.resolve("kaggle/dist/browser-test");
const hash = data => createHash("sha256").update(data).digest("hex");
const identity = "40d979a6239fc08951f387c671fb5fc46fffdc5df823ed1dbdb809bc75e26620";
const textID = "366f84fddd72fc11c5aaaacd36b312c0b6d03444c80db045e54e0dda1e697f81";
const wav = fs.readFileSync("apps/api/data/phase-2a/samples/human-0.wav");
assert.equal(hash(wav),identity);
function evidence(model,id,expected) {
  const raw = fs.readFileSync("apps/api/data/sada-"+model+"-"+id+".json");
  assert.equal(hash(raw),expected);
  const data = JSON.parse(raw);
  assert.equal(data.input_sha256,id);
  assert.equal(data.source,"466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12");
  return {...data.result,execution:"kaggle_batch"};
}
const small = evidence("small",identity,"0b9c07c352a0212758875ae3f290a2a543426f8539bdc48e874222adb438546f");
const detector = evidence("aradf",identity,"81e046cd40534f1ab82908aa222e9b637ada484a7d1ba8d23ea2eb0950079276");
const comparison = evidence("camel",textID,"ceef2f0ac7c692586e748529885f4d7492e0f44011ae8209be41a2916610c8f6");
assert.equal(hash(small.text),textID);
(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    headless:true, args:["--disable-background-networking"]});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:980},colorScheme:"light",acceptDownloads:true});
    const errors=[], jobs=[], uploads=[];
    page.on("pageerror",error=>errors.push(error.message));
    page.on("request",req=>{
      if(req.method()==="POST" && req.url().includes("/audio/analyses")) uploads.push(req.url());
    });
    page.on("response",async res=>{
      if(res.ok() && res.request().method()==="GET" && res.url().includes("/audio/analyses/")) jobs.push(await res.json());
    });
    page.setDefaultTimeout(20000);
    const click = name => page.getByRole("button",{name,exact:true}).first().click();
    async function snap(name,width) {
      await page.setViewportSize({width,height:width>800?980:844});
      await page.evaluate(()=>document.fonts.ready);
      await page.waitForTimeout(160);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),name+" overflow");
      await page.screenshot({path:path.join(output,name+".png"),fullPage:true});
    }
    async function pdf(name) {
      const wait = page.waitForEvent("download");
      await click("Download PDF");
      const target=path.join(output,name+".pdf");
      await (await wait).saveAs(target);
      const doc=await PDFDocument.load(fs.readFileSync(target));
      assert.equal(doc.getTitle(),"SADA Shield | Analysis report");
      console.log(name,doc.getPageCount(),"page(s)");
    }
    await page.goto(base+"/audio");
    await click("Advanced Demo");
    await click("Load demo sample");
    await page.getByRole("img",{name:"Decoded audio waveform"}).waitFor();
    await click("Play recording");await click("Pause recording");
    await click("Analyze recording");
    await page.getByText("3 of 3 stages finished",{exact:true}).waitFor();
    await page.getByText("CAMeLBERT-DA",{exact:true}).waitFor();
    const job=jobs.at(-1);
    assert.equal(uploads.length,1);
    assert.equal(job.audio_sha256,identity);
    assert.equal(job.profile,"advanced_demo");
    assert.deepEqual(job.asr.result,small);
    assert.deepEqual(job.authenticity.result,detector);
    assert.deepEqual(job.comparison,comparison);
    assert.equal(job.fraud.result.model_id,"aslc448-v5-tfidf-lr-v1");
    assert.equal(await page.getByRole("textbox").inputValue(),small.text);
    console.log("PASS exact saved results + live TF-IDF",job.fraud.result.label,job.fraud.result.scam_probability);
    const content = await page.locator("main").innerText();
    for(const word of ["Saved Kaggle inference",small.model,detector.model,"0.922 s","1.206 s","8.148 s","4.0375","2.1339","-2.2596",
      "Classified as bona fide","0.9593603","0.9995236","Non-scam language"]) assert(content.includes(word),word+" absent");
    await snap("advanced-desktop",1440);
    await pdf("advanced");
    await click("Switch color theme");
    await snap("advanced-dark",1440);
    await snap("advanced-mobile-dark",390);
    for(const width of [320,360,375,768,851,1024]) {
      await page.setViewportSize({width,height:850});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"advanced overflow "+width);
    }
    await click("Switch color theme");await snap("advanced-mobile",390);
    await page.getByRole("textbox").fill("موعد الطبيب غدا الساعة الثالثة بعد الظهر");
    assert.equal(await page.locator(".side-by-side").count(),0);
    assert.equal(await page.getByText("Download PDF").count(),0);
    await click("Reanalyze fraud");
    await page.getByText(/CAMeLBERT-DA unavailable for this revision/).waitFor();
    const edit=jobs.at(-1);
    assert.equal(edit.transcript_revision,2);
    assert.equal(edit.fraud.result.transcript_revision,2);
    assert.equal(edit.comparison,null);
    assert.deepEqual(edit.authenticity,job.authenticity);
    assert.deepEqual(edit.asr,job.asr);
    assert.equal(uploads.length,1);
    console.log("PASS revision 2",edit.fraud.result.label,edit.fraud.result.scam_probability);
    await pdf("advanced-edit");
    const changed=Buffer.from(wav);
    changed[changed.length-8]^=1;
    await page.locator("input[type=file]").setInputFiles({name:"changed.wav",mimeType:"audio/wav",buffer:changed});
    await click("Analyze recording");
    await page.getByText(/Advanced Demo only accepts/).waitFor();
    assert.equal(uploads.length,2);
    assert.notEqual(hash(changed),identity);
    assert.equal(await page.getByRole("textbox").count(),0);
    assert.equal(await page.locator(".side-by-side").count(),0);
    console.log("PASS valid WAV with one byte changed refused");
    await page.goto(base+"/history");
    await page.locator("details").first().waitFor();
    assert.equal(await page.locator("details").count(),2);
    assert.equal(await page.locator("details").first().locator(".comparison").count(),0);
    assert.equal(await page.locator("details").last().locator(".comparison").count(),1);
    const localCamel=(await (await page.request.get(base+"/api/v1/live/status")).json()).camel?.available;
    await page.goto(base+"/text");
    await page.getByRole("textbox").fill(small.text);
    await click("Analyze transcript"); await click("Compare CAMeLBERT-DA");
    await page.getByText("Classifiers disagree.",{exact:true}).waitFor();
    assert((await page.locator(".comparison").last().innerText()).includes(localCamel?"Live inference":"Saved Kaggle inference"));
    await page.getByRole("textbox").fill(small.text+" ");
    assert.equal(await page.locator(".side-by-side").count(),0);
    await click("Analyze transcript"); await click("Compare CAMeLBERT-DA");
    if(localCamel){
      await page.locator(".comparison").getByText(/Live inference · CAMeLBERT-DA/).waitFor();
      console.log("PASS edited text received a new local result");
    }else{
      await page.getByRole("alert").waitFor();
      assert.equal(await page.locator(".side-by-side").count(),0);
      console.log("PASS text-only exact comparison and trailing-space mismatch");
    }
    await click("Switch color theme");
    await page.reload();
    assert.equal(await page.locator("html").getAttribute("data-theme"),"dark");
    for(const route of ["","audio","text","models","history","health","modules"]){
      await page.goto(base+"/"+route);
      if(route==="audio") await page.getByText("Live Local",{exact:true}).waitFor();
      for (const width of [320,390,768,851,1024,1440]){
        await page.setViewportSize({width,height:900});
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),route+" overflow "+width);
      }
    }
    await page.goto(base+"/");await snap("home-dark",1440);
    assert.deepEqual(errors,[]);
    console.log("PASS history isolation, theme persistence, playback, 42 dark layout checks");
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1});
