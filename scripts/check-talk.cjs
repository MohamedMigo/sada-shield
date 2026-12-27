// File-backed synthetic ar-EG input only. Observe real output without substituting any prediction.
const {chromium}=require("../kaggle/dist/browser-test/node_modules/playwright-core");
const assert=require("node:assert/strict"),path=require("node:path");
const out=path.resolve("kaggle/dist/browser-test");
assert.equal(require("node:crypto").createHash("sha256").update(
  require("node:fs").readFileSync(path.join(out,"synthetic-question.wav"))).digest("hex"),
  "38992ca71635084bc0ae13ea1c0222aa4b13c43161824dc10a38e737c259a66c");
const twoTurns=process.env.SADA_TALK_TWO_TURNS==="1";
(async()=>{
 const browser=await chromium.launch({headless:true,
  executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",
  args:["--disable-background-networking","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream",
        "--use-file-for-fake-audio-capture="+path.join(out,"synthetic-question.wav")+"%noloop"]});
 try{
  const page=await browser.newPage();
  const errors=[],historySizes=[];
  page.on("request",req=>{
    if(req.url().endsWith("/live/assistant"))historySizes.push(req.postDataJSON().history.length);
  });
  page.on("pageerror",e=>errors.push(e.message));
  await page.addInitScript(()=>{
   window.audit={tracks:[],events:[],questions:[]};
   const fetch=window.fetch.bind(window);
   window.fetch=(url,...args)=>{
     if(String(url).endsWith("/live/question"))window.audit.questions.push(performance.now());
     return fetch(url,...args);
   };
   const mic=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
   navigator.mediaDevices.getUserMedia=async o=>{
     const stream=await mic(o);
     window.audit.tracks.push(stream.getAudioTracks()[0]);
     return stream;
   };
   const speak=speechSynthesis.speak.bind(speechSynthesis);
   speechSynthesis.speak=u=>{
    for(const event of ["start","end","error"])u.addEventListener(event,()=>window.audit.events.push({
      event,turn:window.audit.questions.length,t:performance.now(),local:u.voice?.localService,live:window.audit.tracks.some(t=>t.readyState==="live")}));
    return speak(u);
   };
  });
  const b=name=>page.getByRole("button",{name,exact:true});
  await page.goto(require("./demo-url.cjs")+"/live");
  await page.getByText(/Warm-up finished/).waitFor({state:"attached",timeout:140000});
  await b("Talk to SADA").click();
  await b("العربية").click();
  await page.getByText("ابدأ المحادثة",{exact:true}).waitFor();
  await b("English").click();
  const question=page.waitForResponse(r=>r.url().endsWith("/question"),{timeout:28000});
  await b("Start conversation").click();
  const speech=await (await question).json();
  assert(speech.text);
  await page.waitForFunction(()=>window.audit.events.some(x=>x.event==="start"),null,{timeout:45000});
  await page.locator(".talk-generated").waitFor();
  const timing=await page.getByText(/Endpoint to reply/).innerText();
  await page.screenshot({path:path.join(out,"phase8-talk.png"),fullPage:true});
  if(twoTurns){
    await page.waitForFunction(()=>window.audit.events.some(x=>x.event==="start"&&x.turn===2),null,{timeout:60000});
    await page.locator(".talk-generated").nth(1).waitFor();
    await page.getByText(/Endpoint to reply/).waitFor();
    assert.deepEqual(historySizes,[0,1]);
    assert.equal(await page.locator(".talk-generated").count(),2);
  }
  await b("Interrupt").click();
  await page.locator('[data-talk="listening"]').waitFor();
  await page.waitForFunction(n=>window.audit.tracks.length>=n,twoTurns?3:2);
  await b("Stop conversation").click();
  const audit=await page.evaluate(()=>({questions:window.audit.questions,events:window.audit.events,states:window.audit.tracks.map(t=>t.readyState)}));
  assert(audit.events.every(e=>e.local&&!e.live));
  if(twoTurns)assert.equal(audit.events.filter(x=>x.turn===1&&x.event==="end").length,2);
  const times=audit.questions.map((q,i)=>Math.round(audit.events.find(x=>x.event==="start"&&x.turn===i+1).t-q));
  assert(times.every(t=>t>0));
  console.log("Question submission to TTS start ms",times,"previous turns",historySizes);
  assert(audit.states.every(x=>x==="ended"));
  assert.deepEqual(errors,[]);
  console.log("Hands-free",speech.text,speech.processing_s,timing,JSON.stringify(audit));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
