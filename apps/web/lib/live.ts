import type { components } from "@contracts/api";

export type Snapshot = components["schemas"]["Snapshot"];
export type Readiness = components["schemas"]["Readiness"];
export type Token = components["schemas"]["Started"];
export type Speech = components["schemas"]["SpeechResult"];

export async function local<T>(path: string, method="GET", token?: string, body?: Blob): Promise<T> {
  const response = await fetch("/api/v1/live/"+path,{method,body,cache:"no-store",signal:AbortSignal.timeout(108000),
    headers:{...(token ? {Authorization:"Bearer "+token} : {}), ...(body ? {"Content-Type":"audio/wav"}:{})}});
  if (response.status === 204) return undefined as T;
  const data = await response.json().catch(()=>null);
  if (!response.ok || !data) throw new LiveError(response.status,typeof data?.detail==="string" ? data.detail : "Local service unavailable. Check the API launcher.");
  return data;
}

export const stamp = (seconds:number) => String(Math.floor(seconds/60)).padStart(2,"0")+":"+String(Math.floor(seconds%60)).padStart(2,"0");

export function summary(s?:Snapshot) {
  const windows=s?.windows || [];
  const counted=windows.filter(w=>w.voice);
  const spoof=counted.filter(w=>w.voice?.label==="spoof").length;
  const latest=(s?.utterances?.length?s.utterances:windows).findLast(w=>w.asr?.text.trim());
  return {bonaFide:counted.length-spoof,spoof,latest,scored:counted.length};
}

export function pcmWav(samples:Float32Array) {
  const raw=new ArrayBuffer(44+2*samples.length), d=new DataView(raw);
  const tag=(at:number,str:string)=>Array.from(str).forEach((ch,i)=>d.setUint8(at+i,ch.charCodeAt(0)));
  tag(0,"RIFF"); d.setUint32(4,raw.byteLength-8,true);tag(8,"WAVEfmt ");d.setUint32(16,16,true);
  d.setUint16(20,1,true);d.setUint16(22,1,true);d.setUint32(24,16000,true);d.setUint32(28,32000,true);
  d.setUint16(32,2,true);d.setUint16(34,16,true);tag(36,"data");d.setUint32(40,raw.byteLength-44,true);
  samples.forEach((x,i)=>d.setInt16(44+i*2,Math.round(32767*Math.max(-1,Math.min(1,x))),true));
  return new Blob([raw],{type:"audio/wav"});
}

// Monotonic disjoint frames. Flushing on pause prevents audio spanning two turns.
export class Framer {
  private used=0;
  private current:Float32Array;
  constructor(size:number,private send:(frame:Float32Array)=>void){
    if (!Number.isInteger(size)||size<1) throw new Error("Invalid frame size.");
    this.current=new Float32Array(size);
  }
  add(input:Float32Array){
    let at=0;
    while(at<input.length){
      const n=Math.min(this.current.length-this.used,input.length-at);
      this.current.set(input.subarray(at,at+n),this.used);
      at+=n;this.used+=n;
      if(this.used===this.current.length)this.flush();
    }
  }
  flush(){
    const n=this.used;
    this.used=0;
    if(n)this.send(this.current.slice(0,n));
  }
}

class LiveError extends Error {
  constructor(public status:number, message:string){super(message);}
}

// The server treats a repeated index with the same WAV digest as idempotent.
export async function sendWindow(auth:Token,index:number,part:Float32Array,active:()=>boolean){
  const payload=pcmWav(part);
  for(let attempt=0;;attempt++){
    try{
      const response=await local<Snapshot>("sessions/"+auth.id+"/chunks?voice_only=true&index="+index,"POST",auth.token,payload);
      const samples=response.windows[index]?.input_levels?.samples;
      if(samples!==part.length)throw new Error("Audio acknowledgement mismatch. Restart both demo services and refresh this tab.");
      return response;
    }catch(e){
      if(attempt>=3 || !(e instanceof LiveError && (e.status===429 || e.status===409 && e.message.includes("still being processed")) || e instanceof TypeError))throw e;
      await new Promise(resolve=>setTimeout(resolve,400*(2**attempt)));
      if(!active())throw new Error("Session ended");
    }
  }
}
