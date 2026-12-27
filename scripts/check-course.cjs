// Local provisioned browser only. Exercise the real endpoints and native UI without fixtures.
const { chromium } = require("../kaggle/dist/browser-test/node_modules/playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");

const base = require("./demo-url.cjs");
const out = path.resolve("kaggle/dist/aie241");
const request = "ابعتلي كود التحقق دلوقتي";
const warning = "لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة";

async function run() {
  fs.mkdirSync(out,{recursive:true});
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking"]});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:980},colorScheme:"light"});
    const errors = [];
    page.on("pageerror",e=>errors.push(e.message));
    const click = name=>page.getByRole("button",{name,exact:true}).click();
    const textbox = page.getByRole("textbox");
    async function analyze(name, route) {
      const text = await textbox.inputValue();
      const pending = page.waitForResponse(r=>r.url().endsWith("/fraud/"+route));
      await click(name);
      const response = await pending;
      assert.equal(response.request().postDataJSON().text,text);
      assert.equal(response.status(),200);
      const value = await response.json();
      const prediction = value.prediction || value;
      assert.equal(prediction.model_id,"aslc448-v5-tfidf-lr-v1");
      await page.getByText("Keep result and compare").waitFor();
      return value;
    }
    const fits = async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),page.url());
    for (const [route,width] of [["/text",1440],["/modules/fraud-nlp",390]]) {
      await page.setViewportSize({width,height:980});
      await page.goto(base+route,{waitUntil:"networkidle"});
      if(width<500)await click("Switch color theme");
      await click("Direct request");
      assert.equal(await textbox.inputValue(),request);
      const a=await analyze("Analyze transcript","predict");
      await click("Keep result and compare");
      assert.equal(await textbox.inputValue(),"");
      await click("Quoted warning");
      assert.equal(await textbox.inputValue(),warning);
      const b=await analyze("Analyze transcript","predict");
      const delta=((b.scam_probability-a.scam_probability)*100).toFixed(1);
      const label=a.label===b.label?"Same label":"Label changed";
      await page.getByText(label,{exact:true}).waitFor();
      assert((await page.locator(".score-change").innerText()).includes(delta+" percentage points"));
      assert((await page.getByLabel("First result").innerText()).includes(request));
      await fits();
      await page.screenshot({path:path.join(out,"two-texts-"+width+".png"),fullPage:true});
      await click("Routine message");
      assert.equal(await page.locator(".score-change").count(),0);
      await analyze("Analyze transcript","predict");
      await click("Clear all");
      assert.equal(await page.locator(".held-result,.score-change").count(),0);
      assert.equal(await textbox.inputValue(),"");
      console.log(route,width,label,delta,a.scam_probability,b.scam_probability);
    }
    await page.goto(base+"/nlp",{waitUntil:"networkidle"});
    await click("Request");
    const first=await analyze("Explore text","explain");
    await click("Keep result and compare");
    await click("Quoted warning");
    const second=await analyze("Explore text","explain");
    const dot=first.active.reduce((sum,x)=>sum+x.tfidf*(second.active.find(t=>t.index===x.index)?.tfidf||0),0);
    await page.getByText(dot.toFixed(6),{exact:true}).waitFor();
    await page.locator(".nl-lessons summary").click();
    const lesson=await page.locator(".nl-lessons").innerText();
    assert(lesson.includes("0.503490") && lesson.includes("0.751745") && lesson.includes("Skip-gram"));
    assert.equal(await page.locator(".lecture-weight,.lesson-weight").count(),9);
    for(const width of [320,390,768,1024,1440]){
      await page.setViewportSize({width,height:970});
      await fits();
      if(width===390||width===1440)await page.screenshot({path:path.join(out,"lectures-"+width+".png"),fullPage:true});
    }
    await click("Remove comparison");
    assert.equal(await page.locator(".score-change,.held-result").count(),0);
    assert.equal(await textbox.inputValue(),warning);
    console.log("Actual saved-model cosine",dot,"fixed lecture matrix and responsive layouts passed");
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
