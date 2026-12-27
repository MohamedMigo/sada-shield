// Offline browser test. Chrome reads only the licensed FLEURS test WAV via a virtual device.
const {chromium}=require("../kaggle/dist/browser-test/node_modules/playwright-core");
const {PDFDocument}=require("pdf-lib");
const assert=require("node:assert/strict");
const fs=require("node:fs"), path=require("node:path");
const out=path.resolve("kaggle/dist/browser-test");
const wav=path.join(out,"voice5.wav");
const sha=p=>require("node:crypto").createHash("sha256").update(fs.readFileSync(p)).digest("hex");
assert.equal(sha("apps/api/data/phase-2a/samples/human-1.wav"),"318e95704f15e5050d5f3703172415c5e9d7f83495c3589590e8c4ca8b2628f6");
if(!fs.existsSync(wav)){
  require("node:child_process").execFileSync(path.resolve(".venv/Scripts/python.exe"),["-c",
    "from sada.modules.audio_common import decode_audio; from pathlib import Path; import wave; "+
    "a=decode_audio(Path('data/phase-2a/samples/human-1.wav')); "+
    "o=wave.open('../../kaggle/dist/browser-test/voice5.wav','wb'); "+
    "o.setparams((1,2,16000,0,'NONE','NONE')); o.writeframes((a*32767).round().astype('<i2').tobytes()); o.close()"
  ],{cwd:"apps/api"});
}
assert.equal(sha(wav),"ec599919e32effff36721e380bbe8c9143600b6e2e48b1b5ed80e9167acae40c");
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--use-file-for-fake-audio-capture="+wav]});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];
    // Observe native utterance lifecycle without substituting the voice or answers.
    await page.addInitScript(()=>{
      const synth=window.speechSynthesis;
      localStorage.setItem("sada.mic.warm","0");
      window.ttsTrace=[];
      if(!synth)return;
      const speak=synth.speak.bind(synth);
      synth.speak=utterance=>{
        for(const event of ["start","end","error"])utterance.addEventListener(event,()=>window.ttsTrace.push({
          event,language:utterance.lang,local:utterance.voice?.localService
        }));
        return speak(utterance);
      };
    });
    page.on("pageerror",e=>errors.push(e.message));
    page.on("response",r=>{if(r.status()>=400) console.log(r.status(),new URL(r.url()).pathname.split("/").at(-1))});
    const button=name=>page.getByRole("button",{name,exact:true});
    const end=(suffix,method="POST")=>page.waitForResponse(r=>r.request().method()===method&&r.url().endsWith(suffix),{timeout:90000});
    const fits=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await page.goto(require("./demo-url.cjs")+"/live",{waitUntil:"networkidle"});
    await fits();
    const phase7=!!process.env.SADA_REQUIRE_PHASE7;
    if(phase7){
      await page.locator(".lv-settings summary").click();
      const ready=end("/warm?model=camel");
      await button("Warm up live models").click();
      const status=await (await ready).json();
      assert(status.asr.ready&&status.camel.ready&&status.voice.ready&&status.assistant.available);
      assert.equal(status.asr.device,"cuda");
      console.log("Warm live models",status.asr.device,status.asr.device_used_bytes);
    }
    await button("Start microphone").click();
    await button("Pause").waitFor();
    assert(await button("سؤال صوتي").isDisabled());
    const first=await page.locator("[data-preview]").waitFor({timeout:9000});
    await page.locator("[data-latency]").waitFor();
    console.log("First screen ms",await page.locator("[data-latency]").getAttribute("data-latency"));
    await page.waitForTimeout(8400);
    assert(await page.locator(".lv-wave i").evaluateAll(bars=>bars.some(b=>parseFloat(b.style.height)>5)));
    await page.screenshot({path:path.join(out,(phase7?"phase8-":process.env.SADA_REQUIRE_SMALL?"phase6-":"live-")+ "capture.png"),fullPage:true});
    await button("Pause").click();
    await button("Resume").waitFor({timeout:90000});
    const q=end("/question");
    await button("سؤال صوتي").click();
    await button("إنهاء وإرسال").waitFor();
    assert(await button("Resume").isDisabled());
    await page.waitForTimeout(3500);
    await button("إنهاء وإرسال").click();
    const question=await q;
    assert(question.ok());
    assert((await question.json()).text.trim().length);
    await button("سؤال صوتي").waitFor();
    await button("Resume").click({timeout:75000});
    await button("Pause").waitFor();
    await page.waitForTimeout(4700);
    const done=end("/finish");
    await button("Stop").click();
    const session=await (await done).json();
    assert(session.final&&session.windows.length>=4&&session.transcript);
    const windows=session.windows, turns=session.utterances;
    assert(turns.length>0&&windows.every(w=>!w.asr));
    assert.equal(session.transcript,turns.map(w=>w.asr?.text.trim()).filter(Boolean).join(" "));
    assert(windows.filter(w=>w.voice?.execution==="live").length>=2);
    assert(turns.some(w=>w.fraud&&w.asr?.execution==="live"));
    if(process.env.SADA_REQUIRE_SMALL){
      assert(turns.filter(w=>w.asr).every(w=>w.asr.revision==="536b0662742c02347bc0e980a01041f333bce120"));
      assert.equal((await question.json()).revision,"536b0662742c02347bc0e980a01041f333bce120");
    }
    await page.locator(".lv-log li").nth(windows.length-1).waitFor();
    assert(windows.every((w,i)=>w.index===i&&(!i||w.start_s===windows[i-1].end_s)));
    await page.locator(".lv-tag").getByText("Final").or(page.getByText("Final",{exact:true})).first().waitFor();
    assert.equal(await page.locator(".lv-script").textContent(),session.transcript);
    await page.getByLabel("سؤالك").fill("ما نتيجة التحليل؟");
    await button("إرسال").click();
    await page.getByText("ما نتيجة التحليل؟",{exact:true}).last().waitFor();
    if(await button("إيقاف الصوت").isVisible())await button("إيقاف الصوت").click();
    if(await button("كتم الصوت").isEnabled())await button("كتم الصوت").click();
    if(turns.filter(t=>t.asr).at(-1).notes?.some(n=>n.startsWith("Fraud abstained")))
      assert(await page.getByText(/امتنع النظام عن إصدار حكم/).count());
    const trace=await page.evaluate(()=>window.ttsTrace);
    // A subsequent explicit Stop may cancel the next reply. The first must complete.
    if(await page.getByText(/لا يوجد صوت عربي محلي/).count()===0){
      assert(trace.some(x=>x.event==="start"));
      assert(trace.some(x=>x.event==="end"));
    }
    assert(trace.every(e=>e.local&&e.language.startsWith("ar")));
    console.log("Native TTS events",trace,"ASR",turns.find(w=>w.asr).asr.model);
    if(phase7){
      assert(turns.some(w=>w.comparison?.execution==="live"&&w.comparison.threshold===0.9995236396789551));
      assert(await page.getByText(/Experimental CAMeLBERT/).count());
      await page.getByRole("checkbox",{name:/Qwen/}).check();
      const follow=async (query,n)=>{
        await page.getByLabel("سؤالك").fill(query);
        const stream=end("/assistant");
        await button("إرسال").click();
        const response=await stream;
        assert(response.ok());
        assert(response.headers()["content-type"].includes("application/x-ndjson"));
        const pieces=(await response.text()).trim().split("\n").map(x=>JSON.parse(x));
        assert(pieces.length>2&&pieces.at(-1).done&&pieces.at(-1).tokens>0);
        const words=pieces.slice(0,-1).map(x=>x.delta).join("");
        await page.locator(".sa-follow").nth(n).getByText(/tok\/s/).waitFor();
        assert.equal(await page.locator(".sa-follow p").nth(n).textContent(),words);
        assert(words.endsWith("؟")&&!/[0-9٠-٩]/.test(words));
        if(n) assert(response.request().postDataJSON().history.at(-1).followup);
        console.log("Qwen",words,pieces.at(-1));
      };
      await follow("هو الصوت ده حقيقي؟",0);
      await follow("طب لو طلب مني كود أعمل إيه؟",1);
      await page.getByLabel("سؤالك").fill("إزاي أتأكد؟");
      await button("إرسال").click();
      await button("إلغاء").click();
      assert.equal(await page.locator(".sa-follow").count(),2);
    }
    const download=page.waitForEvent("download");
    await button("Session PDF").click();
    const file=await (await download).path();
    const pdf=await PDFDocument.load(fs.readFileSync(file));
    assert(pdf.getPageCount()>=1);
    await page.screenshot({path:path.join(out,(phase7?"phase8-":process.env.SADA_REQUIRE_SMALL?"phase6-":"live-")+ "desktop.png"),fullPage:true});
    await button("Switch color theme").click();
    for(const width of [1080,910,768,390,320]){
      await page.setViewportSize({width,height:880});await fits();
      if(width===390)await page.screenshot({path:path.join(out,(phase7?"phase8-":process.env.SADA_REQUIRE_SMALL?"phase6-":"live-")+ "mobile.png"),fullPage:true});
    }
    await page.setViewportSize({width:390,height:844});
    await button("Toggle navigation").click();
    await page.getByRole("link",{name:"Live",exact:true}).click();
    // Browser permission failure only. The backend and all model decisions remain genuine.
    await page.evaluate(()=>Object.defineProperty(navigator.mediaDevices,"getUserMedia",{
      value:()=>Promise.reject(new DOMException("Microphone denied","NotAllowedError"))
    }));
    await button("Start microphone").click();
    await page.getByRole("alert").filter({hasText:/Microphone (permission )?denied/}).waitFor();
    assert(await button("Session PDF").isDisabled());
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({seconds:session.samples/16000,windows:windows.map(w=>[w.activity,w.voice?.label,w.fraud?.label,w.processing_s]),
      question:question.status(),pdf:pdf.getPageCount(),noLocalArabicVoice:await page.getByText(/لا يوجد صوت عربي محلي/).count(),errors}));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
