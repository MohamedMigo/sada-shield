// Wall-clock first caption test, using a pinned virtual FLEURS input only.
const {chromium}=require("../kaggle/dist/browser-test/node_modules/playwright-core");
const assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path");
const wav=path.resolve("kaggle/dist/browser-test/voice5.wav");
assert.equal(require("node:crypto").createHash("sha256").update(fs.readFileSync(wav)).digest("hex"),
  "ec599919e32effff36721e380bbe8c9143600b6e2e48b1b5ed80e9167acae40c");
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||"C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream","--use-file-for-fake-audio-capture="+wav]});
  try{
    const trials=[];
    for(const width of [1360,390,1360,390,1360]){
      const page=await browser.newPage({viewport:{width,height:900}});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      // Observe the original worklet messages without changing the signal.
      // This public clip begins with low-level background noise. Log BOTH the
      // UI's first energy clock and a fixed first loud sample clock.
      await page.addInitScript(()=>{
        window.AudioWorkletNode=class extends AudioWorkletNode {
          constructor(ctx,...args){
            super(ctx,...args);
            this.port.addEventListener("message",({data})=>{
              if(!data||window.loudAt!==undefined)return;
              const now=performance.now();
              window.firstAt??=now-data.length*1000/ctx.sampleRate;
              const ix=data.findIndex(v=>Math.abs(v)>=.02);
              if(ix>=0)window.loudAt=now-(data.length-ix)*1000/ctx.sampleRate;
            });
          }
        };
        const changes=new MutationObserver(()=>{
          if(!document.querySelector("[data-preview]"))return;
          changes.disconnect();
          requestAnimationFrame(()=>requestAnimationFrame(()=>{window.painted=performance.now();}));
        });
        changes.observe(document,{subtree:true,childList:true,characterData:true});
      });
      await page.goto(require("./demo-url.cjs")+"/live");
      await page.getByText(/Warm-up finished/).waitFor({state:"attached",timeout:140000});
      const button=name=>page.getByRole("button",{name,exact:true});
      if(width===390)await button("العربية").click();
      const start=button(width===390?"بدء الميكروفون":"Start microphone");
      await start.evaluate(el=>el.addEventListener("click",()=>{window.clickStart=performance.now();},{once:true}));
      await start.click();
      await page.locator("[data-latency]").waitFor({timeout:15000});
      await page.waitForFunction(()=>Number.isFinite(window.painted)&&Number.isFinite(window.loudAt));
      const trial=await page.evaluate(()=>({
        firstPacketToDisplayMs:Math.round(window.painted-window.firstAt),
        firstLoudToDisplayMs:Math.round(window.painted-window.loudAt),
        width:window.innerWidth,energyToDisplayMs:Number(document.querySelector("[data-latency]").dataset.latency),
        clickToIndicatorMs:Math.round(performance.now()-window.clickStart),
        partial:!!document.querySelector("[data-preview]"),overflow:document.documentElement.scrollWidth>window.innerWidth
      }));
      assert(!trial.overflow&&trial.partial&&trial.firstLoudToDisplayMs>0);
      const done=page.waitForResponse(r=>r.url().endsWith("/finish"));
      await button(width===390?"إنهاء":"Stop").click();
      const state=await (await done).json();
      assert(state.final && state.utterances.length && state.samples>0);
      assert.deepEqual(errors,[]);
      await page.close();
      trials.push(trial);
    }
    console.log(JSON.stringify(trials));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
