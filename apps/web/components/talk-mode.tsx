"use client";

import { useEffect, useRef, useState } from "react";
import { Endpoint } from "@/lib/adaptive";
import { assistantReply, localArabicVoice, type AssistantEvidence, type AssistantReply } from "@/lib/assistant";
import { generate } from "@/lib/generation";
import { local, pcmWav, type Speech } from "@/lib/live";
import { Recorder, type MicChoice } from "@/lib/microphone";

type State="idle"|"listening"|"processing"|"thinking"|"speaking"|"waiting";
type Turn={question:string; reply:AssistantReply; followup:string; generated?:boolean};
const labels:Record<State,[string,string]>={
  idle:["Ready","جاهز"], listening:["Listening","بسمعك"], processing:["Transcribing","بفرّغ كلامك"],
  thinking:["Thinking","بفكّر"], speaking:["Speaking","بتكلم"], waiting:["Resuming","راجع أسمعك"],
};

export function TalkMode({arabic,choice,evidence,disabled,canGenerate,busy,onSamples}:{
  arabic:boolean; choice:MicChoice; evidence:AssistantEvidence; disabled:boolean;canGenerate:boolean;
  busy:(on:boolean)=>void; onSamples:(x:Float32Array)=>void;
}){
  const t=(en:string,ar:string)=>arabic?ar:en;
  const [state,setState]=useState<State>("idle");
  const [turns,setTurns]=useState<Turn[]>([]);
  const [notice,setNotice]=useState("");
  const [muted,setMuted]=useState(false);
  const [timing,setTiming]=useState("");
  const history=useRef<Turn[]>([]);
  const epoch=useRef(0);
  const rec=useRef<Recorder|null>(null);
  const abort=useRef<AbortController|null>(null);
  const quiet=useRef(false);
  const timer=useRef<number|undefined>(undefined);
  const speaker=useRef<SpeechSynthesisUtterance|null>(null);
  const settleSpeech=useRef<(()=>void)|null>(null);
  const active=state!=="idle";

  function stop(){
    epoch.current++;
    window.clearTimeout(timer.current);
    abort.current?.abort();abort.current=null;
    rec.current?.dispose();rec.current=null;
    if(speaker.current){
      window.speechSynthesis.cancel();speaker.current=null;
      settleSpeech.current?.();settleSpeech.current=null;
    }
    setTurns([...history.current]);setState("idle");busy(false);
  }
  useEffect(()=>{
    const hide=()=>{if(document.hidden)stop();};
    document.addEventListener("visibilitychange",hide);
    return ()=>{document.removeEventListener("visibilitychange",hide);stop();};
  },[]);
  function rearm(id:number){
    if(epoch.current!==id)return;
    setState("waiting");
    timer.current=window.setTimeout(()=>{if(epoch.current===id)void listen();},450);
  }
  async function listen(){
    const id=++epoch.current;
    setState("listening");busy(true);
    const input=rec.current=new Recorder();
    const end=new Endpoint(p=>{
      if(!p.final||id!==epoch.current||!rec.current)return;
      // Stop the media track before any recognition request or speech output.
      input.dispose();rec.current=null;
      void respond(p.pcm,id);
    },0,true);
    const fail=(e:Error)=>{if(epoch.current===id){stop();setNotice(e.message);}};
    try{
      await input.start(samples=>{
        if(epoch.current===id){onSamples(samples);end.add(samples);}
      },fail,choice,()=>{});
    }catch(e){fail(e as Error);}
  }
  function say(text:string,voice:SpeechSynthesisVoice,id:number){
    const speech=speaker.current=new SpeechSynthesisUtterance(text);
    speech.voice=voice;speech.lang=voice.lang;
    const ended=new Promise<void>(resolve=>{
      settleSpeech.current=resolve;
      speech.onend=()=>{
        if(id===epoch.current){speaker.current=null;settleSpeech.current=null;}
        resolve();
      };
      speech.onerror=()=>{
        if(id===epoch.current){
          speaker.current=null;settleSpeech.current=null;
          stop();setNotice(t("Speech interrupted. Start again.","الصوت اتوقف. ابدأ تاني."));
        }
        resolve();
      };
    });
    setState("speaking");
    window.speechSynthesis.speak(speech);
    return ended;
  }
  async function respond(pcm:Float32Array,id:number){
    const start=performance.now();
    try{
      setState("processing");setNotice("");setTiming("");
      const result=await local<Speech>("question","POST",undefined,pcmWav(pcm));
      if(epoch.current!==id)return;
      const question=result.text;
      const reply=assistantReply(question,evidence,history.current.at(-1)?.reply.topic);
      // Short spoken guidance keeps the security advice deterministic.
      if(reply.topic==="code")reply.text="ما تشاركش أي كود أو رقم سري مع حد. اتصل بالجهة من رقم رسمي عندك.";
      if(reply.topic==="safety")reply.text="خد وقتك. اقفل المكالمة واتحقق بنفسك من قناة رسمية قبل أي تحويل.";
      if(reply.topic==="help")reply.text="أقدر أشرح فحص الصوت والكلام، أو أساعدك تتحقق من المتصل.";
      const turn:Turn={question,reply,followup:""};
      const display=()=>setTurns([...history.current.slice(-5),{...turn}]);
      display();
      // Local, grounded guidance is ready now. Only speak the generated
      // follow-up after its complete, constrained stream has been validated.
      const synth=window.speechSynthesis;
      const voice=synth&&localArabicVoice(synth.getVoices());
      const spoken=quiet.current?undefined:voice;
      setState("thinking");
      const guidance=spoken?say(reply.text,spoken,id):Promise.resolve();
      if(canGenerate){
        const controller=abort.current=new AbortController();
        timer.current=window.setTimeout(()=>controller.abort(),30000);
        try{
          const output=await generate({question:question.slice(0,500),topic:reply.topic,
            finding_ref:evidence.findingRef ?? undefined,
            observed:reply.topic==="voice"?!!(evidence.spoof+evidence.bonaFide):!!evidence.transcript,
            history:history.current.slice(-3).map(h=>({question:h.question.slice(0,500),followup:h.followup}))},
            controller.signal,text=>{if(id===epoch.current){turn.followup=text;display();}});
          if(epoch.current!==id)return;
          turn.generated=true;turn.followup=output.text;
        }catch{
          if(epoch.current!==id)return;
          turn.followup="";setNotice(t("Local generation unavailable. Guidance only.","المتابعة مش متاحة. الإرشادات بس."));
        }finally{if(epoch.current===id)window.clearTimeout(timer.current);}
      }
      history.current=[...history.current.slice(-5),turn];setTurns(history.current);
      setTiming(Math.round(performance.now()-start)+" ms");
      await guidance;
      if(epoch.current!==id)return;
      if(!voice)setNotice(t("No local Arabic voice. Showing text.","مفيش صوت عربي محلي. الرد مكتوب."));
      if(spoken&&!quiet.current&&turn.generated)await say(turn.followup,spoken,id);
      rearm(id);
    }catch(e){
      if(epoch.current===id){
        const message=(e as Error).message;
        if(/No sustained speech|Record a spoken/.test(message)){setNotice(t("Try a clearer phrase.","جرّب تتكلم بوضوح."));rearm(id);}
        else {stop();setNotice(message);}
      }
    }
  }
  function interrupt(){stop();setNotice("");busy(true);rearm(epoch.current);}
  return <section className="lv-card talk-mode">
    <div className="lv-between"><h2>{t("Talk to SADA","اتكلم مع صدى")}</h2>
      <b className="lv-tag" data-talk={state}>{labels[state][arabic?1:0]}</b></div>
    <p>{t("Speak Arabic and pause after your question. The microphone stops while I reply. Keep private information out.","اتكلم بالمصري وسيب سكتة قصيرة بعد سؤالك. بوقف الميكروفون وأنا برد. من فضلك ما تقولش بيانات سرية.")}</p>
    <small>{canGenerate?t("Evidence rules + constrained Qwen follow-up","قواعد للأدلة ومتابعة مقيّدة من Qwen"):t("Rule-based guidance only","إرشادات بالقواعد فقط")}</small>
    <div className="mic-row">
      {!active?<button className="secondary" disabled={disabled} onClick={()=>{setNotice("");void listen();}}>{t("Start conversation","ابدأ المحادثة")}</button>:
      <button className="secondary" onClick={stop}>{t("Stop conversation","إنهاء المحادثة")}</button>}
      {active&&state!=="listening"&&<button className="secondary" onClick={interrupt}>{t("Interrupt","قاطع الرد")}</button>}
      <button className="secondary" onClick={()=>{quiet.current=!muted;setMuted(!muted);if(speaker.current)interrupt();}}>
        {muted?t("Unmute","تشغيل الصوت"):t("Mute","كتم الصوت")}</button>
      {!active&&turns.length>0&&<button className="secondary" onClick={()=>{history.current=[];setTurns([]);setTiming("");}}>{t("Clear conversation","امسح المحادثة")}</button>}
    </div>
    {notice&&<p role="status">{notice}</p>}
    {timing&&<small>{t("Endpoint to reply text","من نهاية السؤال لاكتمال النص")} · {timing}</small>}
    <div dir="rtl" lang="ar" role="log">{[...turns].reverse().map((turn,i)=><article key={i}>
      <b>{turn.question}</b><p>{turn.reply.text}</p>
      {turn.followup&&<p className="talk-generated"><bdi>Qwen</bdi> · {turn.followup}</p>}
    </article>)}</div>
  </section>;
}
