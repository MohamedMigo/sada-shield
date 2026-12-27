// Use the locally synthesized Microsoft Hoda question. Never open a physical mic.
const {chromium}=require("../kaggle/dist/browser-test/node_modules/playwright-core");
const assert=require("node:assert/strict");
const path=require("node:path"), fs=require("node:fs");
const file=path.resolve("kaggle/dist/browser-test/synthetic-question.wav");
assert(fs.existsSync(file),"Run scripts/prepare-question.ps1 once.");
(async()=>{
 const browser=await chromium.launch({
   headless:true,executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",
   args:["--disable-background-networking","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream",
     "--use-file-for-fake-audio-capture="+file+"%noloop"]});
 try{
   const p=await browser.newPage();
   p.on("pageerror",error=>console.error(error.message));
   const b=name=>p.getByRole("button",{name,exact:true});
   await p.goto(require("./demo-url.cjs")+"/live",{waitUntil:"networkidle"});
   await p.evaluate(()=>{
     window.voiceEvents=[];
     const synth=window.speechSynthesis, speak=synth.speak.bind(synth);
     synth.speak=u=>{
       for(const e of ["start","end","error"])u.addEventListener(e,event=>window.voiceEvents.push(
         {event:e,voice:u.voice?.name,local:u.voice?.localService,elapsed:event.elapsedTime,error:event.error}));
       return speak(u);
     };
   });
   if(process.env.SADA_REQUIRE_PHASE7)await p.getByRole("checkbox",{name:/Qwen/}).check();
   const result=p.waitForResponse(r=>r.url().endsWith("/question"),{timeout:95000});
   await b("سؤال صوتي").click();
   await b("إنهاء وإرسال").waitFor();
   await p.waitForTimeout(4000);
   await b("إنهاء وإرسال").click();
   const reply=await result;
   assert(reply.ok(),"Speech request HTTP "+reply.status());
   const q=await reply.json();
   console.log("Synthetic input recognized",q.text,q.model,q.processing_s);
   assert.equal(q.revision,"536b0662742c02347bc0e980a01041f333bce120");
   await p.locator(".sa-thread").getByText(/لا تشارك رمز التحقق/).waitFor({timeout:5000});
   assert(await b("Start microphone").isDisabled());
   await p.waitForFunction(()=>window.voiceEvents.some(x=>x.event==="end"||x.event==="error"),null,{timeout:58000})
     .catch(()=>console.log("No native completion"));
   if(process.env.SADA_REQUIRE_PHASE7)await p.locator(".sa-follow").getByText(/tok\/s/).waitFor();
   const events=await p.evaluate(()=>window.voiceEvents);
   console.log(events);
   assert(events.length&&events.every(x=>x.local===true));
   assert.deepEqual(events.map(x=>x.event),["start","end"]);
   assert(await b("Start microphone").isEnabled());
   console.log("PASS synthetic ar-EG question, local ASR, grounded guidance, native Arabic TTS start and end");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
