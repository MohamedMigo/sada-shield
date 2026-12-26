"use client";

import { useEffect, useRef, useState } from "react";
import { Recorder, measure, decibels, type InputInfo } from "@/lib/microphone";
import type { components } from "@contracts/api";
import { local, pcmWav, type Snapshot, type Readiness } from "@/lib/live";

const zero={peak:0,rms:0,highest:0,samples:0};
type Permission = PermissionState | "unknown" | "unsupported";

export function useMicrophone() {
  const [endpoint,setEndpoint]=useState<components["schemas"]["DefaultInput"]>();
  const [inputs,setInputs]=useState<MediaDeviceInfo[]>([]);
  const [permission,setPermission]=useState<Permission>("unknown");
  const [deviceId,setId]=useState("");
  const [processing,setProcessing]=useState(false);
  const [info,setInfo]=useState<InputInfo>();
  const [level,setLevel]=useState(zero);
  const [devicesError,setDevicesError]=useState("");
  const [testing,setTesting]=useState(false);
  const [url,setUrl]=useState("");
  const test=useRef<Recorder|null>(null);
  const player=useRef<HTMLAudioElement>(null);
  const [testError,setTestError]=useState("");
  const stopTest=useRef<()=>void>(()=>{});
  const timer=useRef<number|undefined>(undefined);
  const latest=useRef(zero);
  const [source,setSource]=useState<"test"|"live">();

  async function refresh(){
    void local<components["schemas"]["DefaultInput"]>("default-input").then(setEndpoint).catch(()=>setEndpoint(undefined));
    try{
      const devices=await navigator.mediaDevices.enumerateDevices();
      setInputs(devices.filter(d=>d.kind==="audioinput" && d.deviceId));
      setDevicesError("");
    }catch{setDevicesError("Cannot list inputs. Open localhost in Chrome or Edge and check permissions.");}
  }

  useEffect(()=>{
    const devices=navigator.mediaDevices;
    let subscription:PermissionStatus|undefined,disposed=false;
    void refresh();
    devices?.addEventListener?.("devicechange",refresh);
    async function watch(){
      try{
        const s=await navigator.permissions.query({name:"microphone" as PermissionName});
        if(disposed)return;
        subscription=s;
        s.onchange=()=>{setPermission(s.state);void refresh();};
        setPermission(s.state);
      }catch{if(!disposed)setPermission("unsupported");}
    }
    void watch();
    const cleanup=()=>{
      test.current?.dispose(); test.current=null;
      window.clearTimeout(timer.current);
      player.current?.pause();
      setTesting(false); setUrl("");
    };
    window.addEventListener("pagehide",cleanup);
    return ()=>{
      disposed=true;
      if(subscription)subscription.onchange=null;
      devices?.removeEventListener?.("devicechange",refresh);
      window.removeEventListener("pagehide",cleanup);
      cleanup();
    };
  },[]);
  useEffect(()=>()=>{if(url)URL.revokeObjectURL(url);},[url]);

  function clear(){
    setInfo(undefined);setLevel(zero);latest.current=zero;
    player.current?.pause();setUrl("");setTestError("");setSource(undefined);
  }
  function begin(kind:"test"|"live"){
    clear();setSource(kind);
  }
  function report(values:Float32Array){
    const {peak,rms}=measure(values);
    const now=latest.current;
    latest.current={peak,rms,highest:Math.max(peak,now.highest),samples:now.samples+values.length};
    setLevel(latest.current);
    return peak;
  }
  function opened(details:InputInfo){
    setInfo(details);
    if(!info)void refresh();
  }
  async function testInput(){
    if(test.current)return;
    begin("test");
    const rec=test.current=new Recorder();
    setTesting(true);
    const buffer=new Float32Array(6*16000);
    let used=0,finishing=false;
    const fail=(reason:Error)=>{
      if(test.current!==rec)return;
      window.clearTimeout(timer.current);
      rec.dispose(); test.current=null;setTesting(false);setTestError(reason.message);
    };
    const finish=async()=>{
      if(finishing||test.current!==rec)return;
      finishing=true;
      window.clearTimeout(timer.current);
      try{
        await rec.stop();
        if(test.current!==rec)return;
        if(used===0)throw new Error("No samples captured. Check access and try another microphone.");
        setUrl(URL.createObjectURL(pcmWav(buffer.slice(0,used))));
        test.current=null;setTesting(false);
      }catch(e){fail(e as Error);}
    };
    stopTest.current=()=>{void finish();};
    try{
      await rec.start(values=>{
        if(rec!==test.current)return;
        const take=values.subarray(0,buffer.length-used);
        if(!take.length)return;
        buffer.set(take,used);used+=take.length;report(take);
        if(used===buffer.length)void finish();
      },fail,{deviceId,processing},opened);
      if(test.current===rec && !finishing)timer.current=window.setTimeout(()=>void finish(),7000);
    }catch(e){fail(e as Error);}
  }
  return {endpoint,inputs,permission,deviceId,processing,info,level,devicesError,testing,url,player,testError,
    refresh,begin,report,opened,testInput,source,clear,stopTest:()=>stopTest.current(),
    choose:(id:string)=>{clear();setId(id);},toggle:()=>{clear();setProcessing(!processing);}};
}

type Mic=ReturnType<typeof useMicrophone>;

export function MicrophonePanel({mic,arabic,locked,running,status,snapshot,phase,queue,reason}:{
  mic:Mic;arabic?:boolean;locked:boolean;running:boolean;status?:Readiness;snapshot?:Snapshot;phase:string;queue:number;reason:string;
}){
  const {info,level,testing,source}=mic;
  const latest=snapshot?.windows.at(-1);
  const received=latest?.input_levels;
  const current=running||testing;
  const signal=level.samples>0;
  const scale=level.rms===0?0:Math.max(0,Math.min(100,(80+20*Math.log10(level.rms))*1.25));
  const message=info?.muted ? "Input muted by the browser or device. Check the physical mute key." :
    info && info.state!=="running" && current ? "Audio context "+info.state+". Bring the tab to the foreground." :
    level.samples>=16000 && level.highest===0 ? "Digital silence. Check the hardware mute key, input device and Windows input volume." :
    level.samples>=16000 && level.highest<0.003 ? "Very low input. Move closer or increase Windows input volume." :
    level.peak>=1 ? "Clipping. Reduce the input level." : "";
  const save=()=>{
    // Do not export device names, IDs, tokens, audio, transcript or predictions.
    const diagnostic={
      version:1,windowsDefault:mic.endpoint,permission:mic.permission,secure:window.isSecureContext,selected:mic.deviceId?"explicit":"default",
      processingRequested:mic.processing,source,phase,reason,queue,
      input:info?{...info,label:undefined}:null,levels:level,outputHz:16000,transport:"HTTP PCM16 WAV",
      models:[status?.asr,status?.voice,status?.camel].filter(Boolean).map(m=>({
        model:m?.model,device:m?.device,ready:m?.ready,available:m?.available,error:m?.error,fallback:m?.fallback
      })),
      speech:snapshot?.utterances?.map(turn=>({start:turn.start_s,end:turn.end_s,activity:turn.activity,
        transcriptPresent:!!turn.asr?.text,latencySeconds:turn.processing_s})),
      receivedSamples:snapshot?.samples,windows:snapshot?.windows.map(w=>({
        index:w.index,activity:w.activity,received:w.input_levels,vadSeconds:w.speech_s,
        transcriptPresent:!!w.asr?.text,notes:w.notes,latencySeconds:w.processing_s
      })),
    };
    const file=URL.createObjectURL(new Blob([JSON.stringify(diagnostic,null,2)],{type:"application/json"}));
    const link=document.createElement("a");link.href=file;link.download="sada-microphone-diagnostics.json";
    link.click();window.setTimeout(()=>URL.revokeObjectURL(file),3000);
  };
  return <section className="lv-card mic-tools" aria-label="Microphone setup">
    <div className="lv-between"><h2>{arabic?"الميكروفون":"Microphone input"}</h2><small>Permission · {mic.permission}</small></div>
    <div className="mic-row">
      <select aria-label="Input device" disabled={locked||testing} value={mic.deviceId} onChange={e=>mic.choose(e.target.value)}>
        <option value="">System default</option>
        {mic.deviceId&&!mic.inputs.some(d=>d.deviceId===mic.deviceId)&&<option value={mic.deviceId}>Disconnected input</option>}
        {mic.inputs.map((d,i)=><option key={d.deviceId} value={d.deviceId}>{d.label||"Input "+(i+1)}</option>)}
      </select>
      <button className="secondary" type="button" disabled={locked&&!testing} onClick={testing?mic.stopTest:mic.testInput}>
        {testing?(arabic?"أوقف الاختبار":"Stop test"):(arabic?"اختبر الميكروفون":"Test microphone")}</button>
    </div>
    <div className="mic-meter">
      <meter aria-label="Microphone level" min={0} max={100} value={current?scale:0}/>
      <span>{current?"RMS "+decibels(level.rms):signal?"Peak "+decibels(level.highest):"Idle"}</span>
    </div>
    <small>{testing?"Testing locally · "+(level.samples/16000).toFixed(1)+" / 6 s":
      "Test records up to 6 s for playback in this tab only. Allow access to reveal device names."}</small>
    {mic.endpoint?.muted && <div className="mic-warning" role="status">
      Windows default microphone is muted (volume {mic.endpoint.volume_percent}%). If using that input, unmute with the laptop mic key or Windows Sound → Input.
      <button type="button" onClick={mic.refresh}>Check again</button>
    </div>}
    {mic.permission==="denied"&&<p role="alert">Allow the microphone in site settings, then reload this page.</p>}
    {(mic.devicesError||mic.testError||message)&&<p role="status" className="lv-warn">{mic.testError||mic.devicesError||message}</p>}
    {mic.url&&<div className="mic-row"><audio ref={mic.player} aria-label="Local microphone playback" controls controlsList="nodownload" src={mic.url}/>
      <button className="secondary" type="button" onClick={mic.clear}>Discard test</button></div>}
    <details><summary>{arabic?"إعدادات الإدخال والتشخيص":"Input settings & diagnostics"}</summary>
      <label><input type="checkbox" disabled={locked||testing} checked={mic.processing} onChange={mic.toggle}/> Browser noise suppression, echo cancellation and gain control</label>
      {info&&<small>{info.label||"Active input"} · {info.channels??"?"} channel(s) · {info.trackRate??"Unknown"} Hz track → {info.contextRate} Hz context → 16000 Hz PCM16
        <br/>Last context {info.state} · Noise suppression {String(info.noise??"unknown")} · Auto gain {String(info.gain??"unknown")} · Echo cancellation {String(info.echo??"unknown")}
        <br/>{source==="live"?"Last capture":"Test"} · {level.samples} samples · Peak {decibels(level.highest)}</small>}
      {mic.endpoint?.muted!=null && <small>Windows default · {mic.endpoint.muted?"Muted":"Unmuted"} · Volume {mic.endpoint.volume_percent}% · May differ from browser selection</small>}
      <small>Live HTTP WAV · {snapshot?.samples??0} samples received · {queue} queued
        {received&&<> · Last window {received.nonzero}/{received.samples} nonzero · RMS {decibels(received.rms)}</>}</small>
      <div className="mic-row"><button type="button" className="secondary" onClick={mic.refresh}>Refresh inputs</button>
        <button type="button" className="secondary" onClick={save}>Download diagnostics</button></div>
      <small>Diagnostics exclude names, audio, transcript, scores and session credentials.</small>
    </details>
  </section>;
}
