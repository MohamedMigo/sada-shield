"use client";

import { useEffect, useRef, useState } from "react";
import { Activity, AudioLines, Cpu, Download, Languages, Mic, Pause, Play, RefreshCw, ShieldCheck, Square, Timer } from "lucide-react";
import { Framer, local, sendWindow, stamp, summary, type Snapshot, type Readiness, type Speech, type Token } from "@/lib/live";
import { SpeechLane, type Turn } from "@/lib/adaptive";
import { Assessment } from "./assessment";
import { TalkMode } from "./talk-mode";
import { localArabicVoice } from "@/lib/assistant";
import { Recorder } from "@/lib/microphone";
import { useMicrophone, MicrophonePanel } from "./microphone";
import { SadaAssistant } from "./sada-assistant";

type Phase = "idle" | "connecting" | "recording" | "draining" | "paused" | "final" | "interrupted";
type Capture = {
  lane?:SpeechLane; auth?:Token; recorder?:Recorder; frame?:Framer; tail:Promise<void>; pending:number;
  index:number; stopped:boolean; closing:boolean; samples:number;
};
const blank = () => Array<number>(80).fill(0);
const discard = (key:Token) => local("sessions/"+key.id,"DELETE",key.token).catch(()=>undefined);
const message = (error:unknown) => error instanceof Error ? error.message : "Local session unavailable.";
const activity = {speech:"Speech detected", no_speech:"No speech", unknown:"Unverified audio", insufficient:"Short tail"};
const ms = (value:number) => (value*1000).toFixed(1)+" ms";

export function LiveConsole(){
  const [phase,setPhase]=useState<Phase>("idle");
  const [status,setStatus]=useState<Readiness>();
  const [error,setError]=useState("");
  const mic=useMicrophone();
  const [reason,setReason]=useState("");
  const [warming,setWarming]=useState("");
  const [autoWarm,setAutoWarm]=useState(false);
  const warmLock=useRef(false);
  const [warmMessage,setWarmMessage]=useState("");
  const [assistantBusy,setAssistantBusy]=useState(false);
  const [wave,setWave]=useState(blank);
  const [time,setTime]=useState(0);
  const [queue,setQueue]=useState(0);
  const [received,setSnapshot]=useState<Snapshot>();
  const [talk,setTalk]=useState(false);
  const [arabic,setArabic]=useState(false);
  const t=(en:string,ar:string)=>arabic?ar:en;
  const [preview,setPreview]=useState("");
  const [turns,setTurns]=useState<Turn[]>([]);
  const [latency,setLatency]=useState<number>();
  const onset=useRef<number|undefined>(undefined);
  const [speaking,setSpeaking]=useState(false);
  const alerts=useRef(false);
  const [alertVoice,setAlertVoice]=useState(false);
  const [alertError,setAlertError]=useState("");
  const text=turns.map(v=>v.asr?.text).filter(Boolean).join(" ");
  const snapshot=received?{...received,utterances:turns,transcript:text}:undefined;
  const context=turns.filter(v=>v.context?.alert);
  const [autoListening,setAutoListening]=useState(false);
  const [exporting,setExporting]=useState(false);
  const active=useRef<Capture|null>(null);
  const scroll=useRef<HTMLDivElement>(null);
  const recording=phase==="recording", paused=phase==="paused", waiting=phase==="connecting"||phase==="draining";
  const {spoof,bonaFide,scored}=summary(snapshot);
  const latest=turns.findLast(v=>v.asr);
  const rule=latest?.context;
  const evidenceNames={
    request:t("Suspicious request","طلب مريب"),warning:t("Warning or advice","تحذير أو نصيحة"),
    discussion:t("Reported or quoted speech","نقل كلام أو وصف واقعة"),service:t("Service context","سياق خدمة"),
    uncertain:t("Insufficient context","السياق غير كافٍ")
  };
  const windows=snapshot?.windows||[], last=windows.at(-1);
  const fraud=latest?.fraud, comparison=latest?.comparison;

  async function warm(){
    if(warmLock.current)return;
    warmLock.current=true;setWarmMessage("");
    try{
      setWarming("Checking local models…");
      let current=await local<Readiness>("status");
      const targets=(["asr","voice","camel"] as const).filter(k=>current[k]!=null);
      const failed:string[]=[];
      for(const [i,key] of targets.entries()){
        const label={asr:"Whisper",voice:"AASIST-L",camel:"CAMeLBERT"}[key];
        setWarming("Loading "+label+" · "+(i+1)+"/"+targets.length);
        current=await local<Readiness>("warm?model="+key,"POST");
        setStatus(current);
        if(!current[key]?.ready)failed.push(label);
      }
      setWarmMessage(failed.length?"Check local files for "+failed.join(", ")+". For CUDA errors restart with SADA_LIVE_ASR_DEVICE=cpu.":"Warm-up finished. Idle workers unload automatically.");
    }catch(err){setWarmMessage(message(err)+" Check the demo terminal, then retry warm-up.");}
    finally{setWarming("");warmLock.current=false;}
  }
  async function refresh(){
    try{setStatus(await local<Readiness>("status"));}
    catch{setStatus(undefined);}
  }
  useEffect(()=>{
    void refresh();
    try{
      if(localStorage.getItem("sada.mic.warm")!=="0"){setAutoWarm(true);void warm();}
    }catch{/* Optional preference only. */}
    const resetOnRestore=(event:PageTransitionEvent)=>{
      if(event.persisted) {setPhase("idle");setWave(blank());setQueue(0);setTime(0);setSnapshot(undefined);setPreview("");setTurns([]);setError("");}
    };
    window.addEventListener("pageshow",resetOnRestore);
    const cleanup=()=>{
      const c=active.current;
      if(c){
        active.current=null;
        c.stopped=true;
        c.lane?.close();c.recorder?.dispose();
        if(c.auth)void discard(c.auth);
      }
    };
    window.addEventListener("pagehide",cleanup);
    return ()=>{cleanup();window.removeEventListener("pagehide",cleanup);window.removeEventListener("pageshow",resetOnRestore);};
  },[]);
  useEffect(()=>{
    if(scroll.current)scroll.current.scrollTop=scroll.current.scrollHeight;
  },[received,turns,preview]);
  useEffect(()=>{if(received)void refresh();},[received]);
  useEffect(()=>{
    if(!(preview||text)||onset.current==null||latency!=null)return;
    const start=onset.current;
    const id=requestAnimationFrame(()=>requestAnimationFrame(()=>setLatency(Math.round(performance.now()-start))));
    return ()=>cancelAnimationFrame(id);
  },[preview,text,latency]);
  useEffect(()=>()=>{if(alerts.current)window.speechSynthesis?.cancel();},[]);
  const wasBusy=useRef(false);
  useEffect(()=>{
    if(wasBusy.current && !assistantBusy) void refresh();
    wasBusy.current=assistantBusy;
  },[assistantBusy]);

  function fail(c:Capture,err:unknown){
    if(active.current!==c)return;
    active.current=null;
    c.stopped=true;
    c.lane?.close();c.recorder?.dispose();
    if(c.auth)void discard(c.auth);
    setError(message(err)+" Capture stopped. Any displayed analysis is partial.");
    setPreview("");setQueue(0);setReason("interrupted");setPhase("interrupted");
    void refresh();
  }

  function speakAlert(c:Capture){
    if(!alerts.current||c.stopped||c.closing||active.current!==c)return;
    const synth=window.speechSynthesis;
    const voice=synth&&localArabicVoice(synth.getVoices());
    if(!voice){setAlertError("No local Arabic voice. Text alerts only.");return;}
    // Pause and flush capture first so a detector never receives the warning.
    void stop(false,"spoken-alert").then(()=>{
      if(!alerts.current||c.stopped||active.current!==c)return;
      const u=new SpeechSynthesisUtterance("خلي بالك من الطلب. ما تشاركش أي بيانات سرية واتأكد من الجهة بنفسك.");
      u.voice=voice;u.lang=voice.lang;
      u.onend=u.onerror=()=>setSpeaking(false);
      setSpeaking(true);synth.speak(u);
    });
  }

  async function stop(finish:boolean, cause=finish?"user-stop":"user-pause"){
    const c=active.current;
    if(!c || c.closing || !c.auth)return;
    c.closing=true;
    setReason(cause);setPhase("draining");
    try{
      await c.recorder?.stop();
      c.recorder=undefined;
      c.frame?.flush();
      c.frame=undefined;
      await Promise.all([c.tail,c.lane?.flush()]);
      if(c.stopped)return;
      if(finish || c.index>=(status?.max_steps??75)){
        const auth=c.auth;
        const s=await local<Snapshot>("sessions/"+auth.id+"/finish","POST",auth.token);
        if(c.stopped)return;
        setSnapshot(s);setTurns(s.utterances??[]);setPhase("final");c.lane?.close();
        c.stopped=true;
        active.current=null;
        void discard(auth);
      }else{
        c.closing=false;
        setPhase("paused");
      }
    }catch(err){fail(c,err);}
  }

  function cancelStart(){
    const c=active.current;
    if(!c || phase!=="connecting")return;
    c.stopped=true;
    c.lane?.close();c.recorder?.dispose();
    active.current=null;
    if(c.auth)void discard(c.auth);
    setPhase("interrupted");setError("Capture canceled. Dismiss any pending microphone prompt.");
  }

  async function start(){
    if(!status || waiting || assistantBusy || recording || mic.testing || warming || active.current?.recorder)return;
    const c:Capture=active.current??{tail:Promise.resolve(),pending:0,index:0,stopped:false,closing:false,samples:0};
    active.current=c;
    setPhase("connecting");setError("");setReason("");mic.begin("live");
    if(!c.auth){setTime(0);setSnapshot(undefined);setWave(blank());setPreview("");setTurns([]);setLatency(undefined);onset.current=undefined;}
    try{
      if(!c.auth)c.auth=await local<Token>("sessions","POST");
      const auth=c.auth;
      if(c.stopped){void discard(auth);return;}
      c.lane??=new SpeechLane(auth,(value,at)=>{
        onset.current??=at;setPreview(value);
      },(turn,at)=>{
        if(turn.asr)onset.current??=at;
        setPreview("");setTurns(xs=>[...xs,turn]);
      },turn=>{
        setTurns(xs=>xs.map(w=>w.index===turn.index?turn:w));
        if(turn.context?.alert)speakAlert(c);
      },err=>fail(c,err),()=>{
        if(!c.closing){setError("Speech queue full. Resume after processing.");void stop(false,"speech-backlog");}
      });
      const recorder=c.recorder=new Recorder();
      let remaining=(status.max_steps-c.index)*status.window_samples;
      const frame=c.frame=new Framer(status.window_samples,part=>{
        if(c.stopped || c.index>=status.max_steps)return;
        const index=c.index++;
        setQueue(++c.pending);
        c.tail=c.tail.then(async()=>{
          if(c.stopped)return;
          const next=await sendWindow(auth,index,part,()=>!c.stopped);
          if(c.stopped)return;
          setSnapshot(next);setQueue(--c.pending);
        }).catch(err=>fail(c,err));
        if(!c.closing && (c.index===status.max_steps||c.pending>=5)){
          const limit=c.index===status.max_steps;
          if(!limit)setError("Capture paused while the local models catch up. Resume when ready.");
          else setError("Session reached its window limit. Start a new session to continue.");
          void stop(limit,limit?"window-limit":"queue-pause");
        }
      });
      await recorder.start(values=>{
        if(c.stopped || c.index>=status.max_steps)return;
        const peak=mic.report(values);
        setWave(old=>[...old.slice(1),peak]);
        const useful=values.subarray(0,remaining);
        remaining-=useful.length;
        c.lane?.add(useful);
        c.samples+=useful.length;
        setTime(c.samples/16000);
        frame.add(useful);
      },err=>fail(c,err),{deviceId:mic.deviceId,processing:mic.processing},mic.opened);
      if(!c.stopped && !c.closing)setPhase("recording");
    }catch(err){fail(c,err);}
  }

  async function report(){
    if(!snapshot?.final)return;
    setExporting(true);
    try{
      const {createPdf}=await import("@/lib/report");
      const file=await createPdf({id:snapshot.id,date:new Date().toISOString(),text:snapshot.transcript},snapshot);
      const a=document.createElement("a");
      a.href=URL.createObjectURL(file);a.download="SADA-live-"+snapshot.id.slice(0,8)+".pdf";a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),15000);
    }catch{setError("PDF creation failed. Your session summary is still available.");}
    finally{setExporting(false);}
  }

  const assistantEvidence={advisory:latest?.advisory,findingRef:latest?.finding_ref,transcript:text,terms:fraud?.supporting_terms??[],fraud:fraud?.label,
    comparison:comparison?.label,spoof,bonaFide,abstained:!!latest?.notes?.some(n=>n.startsWith("Fraud abstained"))};
  return <div className="live" lang={arabic?"ar":"en"} dir={arabic?"rtl":"ltr"}>
    <header className="lv-title">
      <div><span className="lv-kicker"><Activity size={15}/> SADA SHIELD X / LOCAL ANALYSIS</span>
      <h1>{t("Live voice intelligence","تحليل المكالمات الصوتية")}</h1></div>
      <button className="secondary" onClick={()=>setArabic(!arabic)}>{t("العربية","English")}</button>
      <button className="secondary" onClick={report} disabled={!snapshot?.final||exporting}><Download size={17}/>{t("Session PDF","تقرير الجلسة")}</button>
    </header>
    <div className="lv-modes">
      <button type="button" aria-pressed={!talk} disabled={autoListening||mic.testing} onClick={()=>setTalk(false)}>{t("Live Protection","حماية مباشرة")}</button>
      <button type="button" aria-pressed={talk} disabled={recording||waiting||assistantBusy||speaking||mic.testing} onClick={()=>setTalk(true)}>{t("Talk to SADA","اتكلم مع صدى")}</button>
    </div>
    <div className="lv-grid">
      <div className="lv-stack">
        {talk?<TalkMode arabic={arabic} choice={{deviceId:mic.deviceId,processing:mic.processing}}
          evidence={assistantEvidence} disabled={!!warming||mic.testing||!status?.asr.available} busy={setAutoListening}
          canGenerate={!!status?.assistant?.available} onSamples={mic.report}/>:<>
        <section className="lv-deck" aria-label="Microphone controls">
          <div className="lv-between"><span className="lv-mode" data-on={recording}>{phase==="idle"?t("Microphone off","الميكروفون مغلق"):phase==="final"?t("Session complete","اكتملت الجلسة"):recording?t("Listening","أستمع"):paused?t("Paused","متوقف مؤقتًا"):waiting?t("Processing","جارٍ التحليل"):t("Interrupted","انقطع التسجيل")}</span>
          <span className="lv-clock">{stamp(time)}</span></div>
          <div className="lv-wave" role="img" aria-label="Recent microphone amplitude">
            {wave.map((p,i)=><i key={i} style={{height:Math.max(3,Math.min(100,132*Math.sqrt(p)))+"%",opacity:p?1:.48}}/>)}
          </div>
          <div className="lv-between lv-data"><span>{preview?t("Partial speech","نص مؤقت"):recording?t("Listening","أستمع"):text?t("Speech detected","تم رصد كلام"):last?activity[last.activity]:t("Arabic input","مدخل عربي")}</span>
            <span>{queue?queue+t(" processing"," قيد المعالجة"):"16 kHz · Mono"} · {windows.length} {t("windows","نافذة")}</span></div>
          <div className="lv-controls">
            {recording?<button onClick={()=>stop(false)}><Pause/>{t("Pause","إيقاف مؤقت")}</button>:
              <button disabled={speaking||!!warming || mic.testing || waiting || assistantBusy || !status?.asr.available} onClick={start}>
                {paused?<Play/>:<Mic/>}{waiting?(phase==="draining"?t("Processing…","جارٍ التحليل…"):t("Connecting…","جارٍ الاتصال…")):paused?t("Resume","استئناف"):t("Start microphone","بدء الميكروفون")}</button>}
            <button disabled={!paused&&!recording&&phase!=="connecting"} onClick={()=>phase==="connecting"?cancelStart():stop(true)}><Square/>{t("Stop","إنهاء")}</button>
          </div>
          <small>{t("Only record with permission. Provisional text can change. Voice checks require 4.0375 s.","سجّل بموافقة الجميع فقط. النص المؤقت قابل للتغيير. فحص الصوت يحتاج ٤ ثوانٍ كاملة تقريبًا.")}</small>
          <label className="mic-auto"><input type="checkbox" checked={alertVoice} onChange={e=>{
            alerts.current=e.target.checked;setAlertVoice(alerts.current);
            if(!alerts.current&&speaking){window.speechSynthesis.cancel();setSpeaking(false);}
          }}/> {t("Spoken Arabic alerts · pauses capture until Resume","تنبيه صوتي يوقف التسجيل لحين الاستئناف")}</label>
          {alertError&&<small>{alertError}</small>}
        </section>
        {last && (last.activity==="no_speech" || last.activity==="unknown") && last.notes?.[0] &&
          <p className="lv-alert" role="status">Last window · {last.notes[0]}</p>}
        {status && !status.asr.available && <p className="lv-alert">Whisper files missing. Check the demo terminal and configured model directory. Local microphone testing remains available.</p>}
        {error && <p className="lv-alert" role="alert">{error}</p>}
        <section className="lv-card">
          <div className="lv-between"><h2><Languages/> {t("Arabic transcript","النص العربي")}</h2><b className="lv-tag">{snapshot?.final?t("Final","نهائي"):phase==="idle"?t("Idle","جاهز"):t("Partial","مؤقت")}</b></div>
          <div ref={scroll} className="lv-script" lang="ar" dir="rtl" aria-live="polite">
            {text}{preview&&<span data-preview="true"> {preview}</span>}{!preview&&!text&&<span>لا يوجد نص حتى الآن</span>}
          </div>
          <small>{latency!=null&&<b data-latency={latency}>{t("First text","أول نص")} · {latency} ms · </b>}
            {t("Only finalized text is scored. Check recognition errors.","التحليل للنص النهائي فقط. راجع أخطاء التفريغ.")}</small>
          {rule&&<p className={rule.alert?"lv-warn":""} role="status">
            {t("Context rule","قاعدة سياقية")} · {evidenceNames[rule.category]} · <bdi>{rule.cues.join(" · ")}</bdi>
            {rule.sensitive&&t(" · Sensitive credentials"," · بيانات حساسة")}
            {rule.alert&&<strong dir="rtl">لا تشارك بيانات سرية. تحقّق من الجهة بنفسك.</strong>}
          </p>}
          {comparison&&fraud&&comparison.label!==fraud.label&&<p className="lv-warn">{t("Classifiers disagree. Review the transcript and request.","النموذجان مختلفان. راجع النص والطلب.")}</p>}
        </section>
        {latest?.advisory && <Assessment value={latest.advisory} text={text}/>}
        <div className="lv-results">
          <section className="lv-card"><h2><ShieldCheck/> {t("Fraud risk","مؤشر الاحتيال")}</h2>
            <strong className={fraud?.label==="scam"?"lv-warn":""}>{!fraud?t("No decision","لا قرار"):fraud.label==="scam"?t("Scam signal","إشارة احتيال"):t("Non-scam label","تصنيف غير احتيالي")}</strong>
            {fraud && <p>TF-IDF · {fraud.scam_probability.toFixed(7)} score (cutoff 0.5) · {ms(fraud.processing_s)}</p>}
            {!!fraud?.supporting_terms.length && <p dir="rtl" lang="ar">{fraud.supporting_terms.join(" · ")}</p>}
            {comparison && <p>{t("Experimental CAMeLBERT","CAMeLBERT تجريبي")} · {comparison.execution==="local_cache"?"cached local · ":""}{comparison.label} · {comparison.score.toFixed(7)} (cutoff {comparison.threshold.toFixed(7)}) · {ms(comparison.processing_s)}</p>}
            <small>{t("Accumulated text only. Ordinary words and fraud warnings can trigger false alarms. Scores are uncalibrated. A non-scam label cannot establish safety.","تحليل النص المتراكم. حتى الكلمات العادية والتحذيرات ممكن تسبّب إنذارات خاطئة. الدرجات غير معايرة والتصنيف غير الاحتيالي لا يضمن الأمان.")}</small>
          </section>
          <section className="lv-card"><h2><AudioLines/> {t("Voice authenticity","فحص الصوت")}</h2>
            <strong>{scored<2?t("Insufficient evidence","أدلة غير كافية"):t("Uncertain · abstained","غير مؤكد · لا حكم")}</strong>
            <small>{scored<2?t("At least two full speech windows needed","مطلوب نافذتان كاملتان على الأقل"):spoof && bonaFide?t("Conflicting window labels","نتائج متعارضة"):t("Consistent window labels · identity unverified","نتائج متسقة · الهوية غير مؤكدة")}</small>
            {scored>0 && <p>{bonaFide} bona fide · {spoof} spoof</p>}
            <small>{t("AASIST-L scores complete speech windows separately. It can flag human speech as spoof and cannot verify identity.","بيفحص AASIST-L كل نافذة صوت كاملة لوحدها. ممكن يعتبر الصوت البشري مزيف، وما يقدرش يثبت الهوية.")}</small>
          </section>
        </div>
        <section className="lv-card">
          <h2><Timer/> {snapshot?.final?t("Session summary","ملخص الجلسة"):t("Evidence timeline","تسلسل الأدلة")}</h2>
          {turns.length>0&&<p>{turns.length} {t("speech segments","مقطع صوتي")} · {context.length} {t("context alerts","تنبيه سياقي")}</p>}
          {turns.length>0&&<ol className="lv-log">{[...turns].reverse().map(w=><li key={w.index}>
            <b>{stamp(w.start_s)} – {stamp(w.end_s)}</b>
            <div><p dir="rtl">{w.asr?.text}</p>{w.notes?.map(n=><small key={n}>{n}</small>)}
            {w.fraud&&<small>TF-IDF · {w.fraud.label} {w.comparison&&" · CAMeLBERT · "+w.comparison.label}</small>}
            {w.context&&<small className={w.context.alert?"lv-warn":""}>{evidenceNames[w.context.category]} · {w.context.cues.join(" · ")}</small>}</div>
          </li>)}</ol>}
          {!windows.length?<p>{t("Each processed window will appear here with its capture time and processing latency.","كل نافذة صوت هتظهر هنا مع وقت التسجيل ومدة المعالجة.")}</p>:
            <><p>{stamp((snapshot?.samples??0)/16000)} analyzed · {windows.length-scored} without a voice decision</p>
            <ol className="lv-log">{[...windows].reverse().map(w=><li key={w.index}>
              <div><b>{stamp(w.start_s)} – {stamp(w.end_s)}</b><small>{ms(w.processing_s)}</small></div>
              <div><b>{activity[w.activity]}</b>{w.speech_s!=null && " · "+w.speech_s.toFixed(2)+" s"}
                {w.asr?.text && <p dir="rtl" lang="ar">{w.asr.text}</p>}
                {w.fraud && <p className={w.fraud.label==="scam"?"lv-warn":""}>Context · {w.fraud.label}</p>}
                {w.comparison && <p>CAMeLBERT · {w.comparison.label} · {ms(w.comparison.processing_s)}</p>}
                {w.voice && <p className={w.voice.label==="spoof"?"lv-warn":""}>Voice · {w.voice.label}</p>}
                {w.notes?.map(n=><small key={n}>{n}</small>)}
              </div>
            </li>)}</ol></>}
        </section>
        </>}
      </div>
      <aside className="lv-stack">
        <MicrophonePanel mic={mic} arabic={arabic} locked={recording||waiting||assistantBusy||autoListening||speaking}
          running={recording||autoListening} status={status} snapshot={snapshot} phase={phase} reason={reason} queue={queue}/>
        <details className="lv-card lv-settings" open={!!warming}>
          <summary>{t("Models & advanced diagnostics","النماذج والتشخيص المتقدم")}</summary>
        <section className="lv-card">
          <div className="lv-between"><h2><Cpu/> {t("Local engine","التشغيل المحلي")}</h2>
          <button title="Refresh model status" aria-label="Refresh model status" onClick={refresh}><RefreshCw size={16}/></button></div>
          {!status?<p>Checking local API. If unavailable, check the launcher terminal and refresh when the API is ready.</p>:<>
            <button className="secondary" disabled={!!warming||waiting||recording||assistantBusy||mic.testing||autoListening} onClick={warm}>
              {warming||t("Warm up live models","تجهيز النماذج")}
            </button>
            <label className="mic-auto"><input type="checkbox" checked={autoWarm} disabled={!!warming||waiting||recording||assistantBusy||mic.testing||autoListening}
              onChange={e=>{
                const enable=e.target.checked;
                setAutoWarm(enable);
                try{localStorage.setItem("sada.mic.warm",enable?"1":"0");}catch{/* Preference stays in this tab. */}
                if(enable)void warm();
              }}/> {t("Warm automatically when Live opens","تجهيز النماذج تلقائيًا عند الفتح")}</label>
            <small role="status">{warming||warmMessage}</small>
            {[status.asr,status.voice,status.camel,status.assistant].map(m=>m && <div key={m.model} className="lv-engine">
              <div className="lv-between"><b title={m.revision}>{m.model.includes("CAMeLBERT")?"CAMeLBERT · Experimental":m.model.split("/").at(-1)}</b>
                <span>{m.error?"Failed":m.ready?"Warm":m.available?"On disk":"Missing"}</span></div>
              <small>{m.device.toUpperCase()} · {m.revision.slice(0,9)}
              {m.last_s!=null && " · "+ms(m.last_s)}{m.rss_bytes!=null && " · "+Math.round(m.rss_bytes/2**20)+" MiB"}</small>
              {m.device_used_bytes!=null && m.device_free_bytes!=null && <small>GPU total in use {Math.round(m.device_used_bytes/2**20)} MiB · {Math.round(m.device_free_bytes/2**20)} MiB free at last call</small>}
              {m.fallback && <small>{m.fallback}</small>}
              {m.error && <small>{m.error}</small>}
            </div>)}
            <div className="lv-engine"><div className="lv-between"><b>TF-IDF + logistic</b><span>{status.fraud?"Default":"Missing"}</span></div>
            <small>{status.fraud??"Text assessment unavailable"}</small></div>
            <small>Warm-up prepares speech, voice and optional CAMeLBERT. Qwen loads on request. First use verifies and warms each worker. Timings reflect the last model call. {status.max_steps} windows per session.</small>
          </>}
        </section>
        </details>
        {!talk&&<SadaAssistant key={active.current?.auth?.id??snapshot?.id??"idle"} blocked={recording||waiting||!!warming||mic.testing||speaking} input={{deviceId:mic.deviceId,processing:mic.processing}} generative={status?.assistant?.available}
          onBusy={setAssistantBusy} askVoice={async audio=>(await local<Speech>("question","POST",undefined,audio)).text}
          evidence={{advisory:latest?.advisory,findingRef:latest?.finding_ref,transcript:snapshot?.transcript??"",terms:fraud?.supporting_terms??[],fraud:fraud?.label,comparison:comparison?.label,
            spoof,bonaFide,abstained:!!latest?.notes?.some(n=>n.startsWith("Fraud abstained"))}}/>}
      </aside>
    </div>
  </div>;
}
