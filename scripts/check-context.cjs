// Real loopback inference. This check never accesses a microphone.
const {chromium} = require("../kaggle/dist/browser-test/node_modules/playwright-core");
const {PDFDocument} = require("pdf-lib");
const {createHash} = require("node:crypto");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const cases = [
  ["direct","ابعتلي كود التحقق دلوقتي"],
  ["warning","لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة"],
  ["everyday","هنتقابل زمايلنا في مكتبة الجامعة بعد المحاضرة"],
  ["new-negated","لا ترسل كلمة المرور لأي جهة مجهولة حتى لو كلموك أكثر من مرة"],
  ["new-mixed","مش هطلب منك فلوس لكن اديني رمز التفعيل اللي ظهر على الشاشة"],
  ["new-quote","حكالي صاحبي إن واحد قال له «ابعتلي الرقم السري» فأنهى المكالمة"],
  ["new-unknown","زغبغبوز نخنخوش"]
];

(async()=>{
  const out=path.resolve(process.env.SADA_CONTEXT_OUT || "kaggle/dist/context-browser");
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||
    "C:/Program Files/Google/Chrome/Application/chrome.exe",headless:true,args:["--disable-background-networking"]});
  try {
    const p=await browser.newPage({viewport:{width:1366,height:960},acceptDownloads:true});
    const origin=require("./demo-url.cjs");
    const errors=[];
    p.on("pageerror",e=>errors.push(e.message));
    const click=name=>p.getByRole("button",{name,exact:true}).click();
    const cx=p.locator(".cx").first();
    async function shot(name,width){
      await p.setViewportSize({width,height:940});
      await p.evaluate(()=>document.fonts.ready);
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),name);
      await cx.screenshot({path:path.join(out,name+".png"),animations:"disabled"});
    }
    const rows=[];
    for (const [i,[key,text]] of cases.entries()){
      const explorer=i%2===1;
      await p.goto(origin+(explorer?"/nlp":"/text"),{waitUntil:"networkidle"});
      await p.getByRole("textbox").fill(text);
      const initial=p.waitForResponse(r=>r.url().endsWith(explorer?"/explain":"/predict"));
      await click(explorer?"Explore text":"Analyze transcript");
      const response=await initial;
      await cx.waitFor();
      assert.equal(await cx.locator("blockquote").textContent(),text);
      const check=await (await p.request.post(origin+"/api/v1/fraud/explain",{data:{text}})).json();
      if(!check.prediction){
        assert.equal(response.status(),explorer?200:400);
        assert.equal(await cx.locator("h2").innerText(),"Review Required");
        console.log(key,"baseline abstention");
        continue;
      }
      const first=await response.json();
      assert.equal((first.prediction??first).scam_probability,check.prediction.scam_probability);
      assert((await p.locator("main").innerText()).includes(explorer?check.prediction.scam_probability.toFixed(6):
        (check.prediction.scam_probability*100).toFixed(1)+"%"));
      const next=p.waitForResponse(r=>r.url().endsWith("/experimental"),{timeout:110000});
      await click("Compare CAMeLBERT-DA");
      const second=await next;
      assert.equal(second.status(),200);
      const result=await second.json();
      assert.equal(result.text_sha256,createHash("sha256").update(text).digest("hex"));
      assert.equal(result.advisory.lexical.label,check.prediction.label);
      assert.equal(result.advisory.agreement,result.label===check.prediction.label?"agree":"disagree");
      const models=p.locator(".side-by-side");
      await models.waitFor();
      assert((await models.innerText()).includes(result.score.toFixed(7)));
      assert((await models.innerText()).includes(check.prediction.scam_probability.toFixed(7)));
      assert.equal(await cx.locator("h2").innerText(),result.advisory.status);
      for(const s of result.advisory.reading.spans){
        assert.equal(Array.from(text).slice(s.start,s.end).join(""),s.text);
      }
      console.log(key,check.prediction.scam_probability,result.score,result.advisory.status,result.advisory.reading.category);
      rows.push({key,text,baseline:check.prediction,active:check.active,intercept:check.intercept,
        decision:check.decision,experiment:result});
      if(i===0){
        await shot("direct-light",1366);
        await p.locator(".tools").screenshot({path:path.join(out,"comparison.png")});
      }
      if(i===1){
        await click("Switch color theme");
        await shot("warning-mobile",390);
        await shot("warning-dark",1280);
        const pending=p.waitForEvent("download");
        await click("Download PDF");
        const pdf=await PDFDocument.load(fs.readFileSync(await (await pending).path()));
        assert.equal(pdf.getTitle(),"SADA Shield | Analysis report");
        assert(pdf.getPageCount()>0);
        console.log("context PDF",pdf.getPageCount(),"pages");
        await p.goto(origin+"/history",{waitUntil:"networkidle"});
        await p.locator(".record-list summary").first().click();
        assert.equal(await cx.locator("h2").innerText(),result.advisory.status);
        await click("Switch color theme");
      }
      if(i===2)await shot("routine-light",1366);
      if(i!==1){
        await p.getByRole("textbox").fill("تم تعديل الكلام");
        assert.equal(await p.locator(".cx,.side-by-side").count(),0);
      }
    }
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,"examples.json"),JSON.stringify(rows,null,2)+"\n");
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
