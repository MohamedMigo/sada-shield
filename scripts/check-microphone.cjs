// Offline browser diagnostics with file-backed audio. No physical microphone.
const {chromium}=require("../kaggle/dist/browser-test/node_modules/playwright-core");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {execFileSync}=require("node:child_process");
const out=path.resolve("kaggle/dist/browser-test");
const input=path.join(out,"microphone-public.wav"), muted=path.join(out,"microphone-zero.wav");
const origin=require("./demo-url.cjs");
execFileSync(path.resolve(".venv/Scripts/python.exe"),["-c",`
from pathlib import Path
from hashlib import sha256
from scripts.signal_checks import PINS
from sada.modules.audio_common import decode_audio
import wave
p=Path("data/phase-2a/samples/human-1.wav")
assert sha256(p.read_bytes()).hexdigest()==PINS[1]
x=(decode_audio(p)*32767).round().astype("<i2").tobytes()
for suffix,pcm in [("public",x),("zero",bytes(len(x)))]:
 with wave.open("../../kaggle/dist/browser-test/microphone-"+suffix+".wav","wb") as w:
  w.setparams((1,2,16000,0,"NONE","NONE"))
  w.writeframes(pcm)
`],{cwd:"apps/api"});

async function run(file){
 const silence=file===muted;
 const browser=await chromium.launch({headless:true,
   executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",
   args:["--disable-background-networking","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream",
         "--use-file-for-fake-audio-capture="+file]});
 try{
  const p=await browser.newPage({viewport:{width:1280,height:900}});
  const errors=[],posts=[],warm=[];
  const button=name=>p.getByRole("button",{name,exact:true});
  p.on("pageerror",e=>errors.push(e.message));
  p.on("request",req=>{if(req.method()==="POST")posts.push(req.url());});
  p.on("response",r=>{if(r.url().includes("/warm?model"))warm.push(r.url().split("=").at(-1));});
  await p.addInitScript(()=>{if(localStorage.getItem("sada.mic.warm")==null)localStorage.setItem("sada.mic.warm","0");});
  await p.goto(origin+"/live",{waitUntil:"networkidle"});
  await button("Test microphone").click();
  await button("Stop test").waitFor();
  if(!silence)await p.waitForFunction(()=>document.querySelector("meter").value>10);
  const player=p.locator(".mic-tools audio");
  await player.waitFor({timeout:12000});
  await p.waitForFunction(()=>document.querySelector(".mic-tools audio")?.duration>0);
  const duration=await player.evaluate(async a=>{await a.play();await new Promise(r=>setTimeout(r,300));a.pause();return [a.duration,a.currentTime];});
  assert(duration[0]>=5.8&&duration[0]<=6.001&&duration[1]>0);
  assert.deepEqual(posts,[],"local test must not upload any audio");
  const devices=p.getByLabel("Input device");
  const id=await devices.locator("option").evaluateAll(os=>os.find(x=>x.value&&x.value!=="default"&&x.value!=="communications")?.value);
  assert(id,"No enumerated audio input");
  await devices.selectOption(id);
  assert.equal(await player.count(),0);
  if(!silence){
   await p.locator(".lv-settings summary").click();
   await p.getByLabel(/Warm automatically/).check();
   await p.getByText(/Warm-up finished/).waitFor({timeout:125000,state:"attached"});
   assert.deepEqual(warm,["asr","voice","camel"]);
   await p.reload({waitUntil:"networkidle"});
   await p.getByText(/Warm-up finished/).waitFor({timeout:42000,state:"attached"});
   await p.locator(".lv-settings summary").click();
   assert.equal(warm.length,6);
   await p.getByLabel(/Warm automatically/).uncheck();
   await devices.selectOption(id);
  }
  await button("Start microphone").click();
  await button("Pause").waitFor();
  await p.waitForTimeout(silence?5350:3050);
  assert(await button("Pause").isVisible(),"must not silently stop");
  if(silence){
    await p.getByText(/Digital silence received/).first().waitFor();
    assert(await button("Pause").isVisible());
  }
  const done=p.waitForResponse(r=>r.url().endsWith("/finish"),{timeout:90000});
  await button("Stop").click();
  const final=await (await done).json();
  await p.getByText("Session complete",{exact:true}).waitFor();
  if(silence){
   assert.equal(final.transcript,"");
   assert(final.windows.every(w=>w.input_levels.nonzero===0&&!w.fraud&&!w.asr&&!w.voice));
  }else{
   assert.equal(final.windows.length,1);
   assert(final.samples>=40000&&final.samples<64600);
   assert(final.transcript.trim()&&final.utterances[0].asr.execution==="live");
   assert(!final.windows[0].voice);
   assert(await p.locator(".lv-wave i").evaluateAll(bars=>bars.some(b=>parseFloat(b.style.height)>5)));
  }
  await p.locator(".mic-tools summary").click();
  const download=p.waitForEvent("download");
  await button("Download diagnostics").click();
  const raw=fs.readFileSync(await (await download).path(),"utf8");
  const report=JSON.parse(raw);
  assert.equal(report.levels.samples,final.samples);
  assert.equal(report.receivedSamples,final.samples);
  assert.equal(report.selected,"explicit");
  assert.equal(report.reason,"user-stop");
  assert(!raw.includes(id)&&!raw.includes('"token"')&&!raw.includes('"label"'));
  if(!silence)assert(!raw.includes(final.transcript));
  console.log(JSON.stringify({mode:silence?"digital silence":"public speech",playback:duration,
    rates:report.input,received:final.samples,signal:report.windows.map(w=>w.received),
    activity:report.windows.map(w=>w.activity),words:final.transcript.split(" ").filter(Boolean).length,warm}));
  for(const width of [1280,390,320]){
   await p.setViewportSize({width,height:880});
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
   if(!silence&&width!==320)await p.screenshot({path:path.join(out,"phase8-mic-"+width+".png"),fullPage:true});
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close();}
}
(async()=>{await run(input);await run(muted);})().catch(e=>{console.error(e);process.exitCode=1;});
