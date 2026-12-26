export const RATE = 16000;

export type MicChoice = {deviceId:string; processing:boolean};
export type InputInfo = {
  label:string; trackRate?:number; contextRate:number; channels?:number;
  echo?:boolean; noise?:boolean; gain?:boolean; muted:boolean; state:string;
};

export function constraints({deviceId,processing}:MicChoice):MediaTrackConstraints {
  return {
    ...(deviceId ? {deviceId:{exact:deviceId}} : {}),
    channelCount:{ideal:1}, echoCancellation:processing,
    noiseSuppression:processing, autoGainControl:processing,
  };
}

export function micError(e:unknown) {
  const name = e instanceof Error ? e.name : "";
  const messages: Record<string,string> = {
    NotAllowedError:"Microphone permission denied. Allow this site in the address bar and enable Windows microphone access for desktop apps.",
    NotFoundError:"No microphone found. Connect or enable an input in Windows Sound settings.",
    NotReadableError:"Microphone busy or unavailable. Close other audio apps and check Windows input settings.",
    OverconstrainedError:"That input is no longer available. Refresh inputs or choose System default.",
    SecurityError:"Microphone blocked. Open SADA on localhost or HTTPS and check site permissions.",
    AbortError:"The browser interrupted this input. Reconnect it and try again.",
  };
  return messages[name] ?? (e instanceof Error ? e.message : "Cannot open microphone.");
}

export function measure(input:Float32Array) {
  let energy=0, peak=0;
  for(const v of input) {
    if(!Number.isFinite(v))throw new Error("Invalid PCM from the microphone. Reconnect the input.");
    energy+=v*v;
    peak=Math.max(peak,Math.abs(v));
  }
  return {peak,rms:Math.sqrt(energy/Math.max(1,input.length))};
}

export const decibels=(value:number)=>value>0 ? (20*Math.log10(value)).toFixed(1)+" dBFS" : "silent";

// Windowed-sinc low-pass with a continuous fractional sample position across
// callbacks. Buffer one filter radius, then drain only real input duration.
export class To16k {
  private tail:Float32Array=new Float32Array(0);
  private seen=0;
  private made=0;
  private kernels=new Map<number,Float64Array>();
  private half:number;

  constructor(private rate:number) {
    if(!Number.isInteger(rate)||rate<8000||rate>192000)throw new Error("Unsupported audio context rate.");
    this.half=Math.ceil(10*Math.max(1,rate/RATE));
  }

  private kernel(phase:number) {
    const cached=this.kernels.get(phase);
    if(cached)return cached;
    const k=new Float64Array(2*this.half);
    const cutoff=0.90*Math.min(1,RATE/this.rate);
    for(let i=0;i<k.length;i++){
      const x=i-this.half+1-phase/RATE;
      const sinc=x===0?cutoff:Math.sin(Math.PI*x*cutoff)/(Math.PI*x);
      k[i]=sinc*(.5+.5*Math.cos(Math.PI*x/this.half));
    }
    this.kernels.set(phase,k);
    return k;
  }

  push(input:Float32Array,final=false):Float32Array {
    if(this.rate===RATE)return input;
    const base=this.seen-this.tail.length;
    const data=new Float32Array(this.tail.length+input.length);
    data.set(this.tail);data.set(input,this.tail.length);
    this.seen+=input.length;
    const end=Math.floor(Math.max(0,this.seen-(final?0:this.half))*RATE/this.rate);
    const out=new Float32Array(Math.max(0,end-this.made));
    for(let j=0;j<out.length;j++,this.made++){
      const pos=this.made*this.rate;
      const left=Math.floor(pos/RATE)-this.half+1-base;
      const k=this.kernel(pos%RATE);
      let value=0, weight=0;
      for(let i=Math.max(0,-left);i<Math.min(k.length,data.length-left);i++){
        value+=data[left+i]*k[i]; weight+=k[i];
      }
      out[j]=value/weight;
    }
    const retain=Math.max(0,Math.floor(this.made*this.rate/RATE)-this.half-base);
    this.tail=data.slice(retain);
    return out;
  }

  flush(){return this.push(new Float32Array(0),true);}
}

export class Recorder {
  private node?:AudioWorkletNode;
  private source?:MediaStreamAudioSourceNode;
  private context?:AudioContext;
  private stream?:MediaStream;
  private ended=false;
  private drain?:()=>void;
  private monitor?:number;
  private timer?:number;

  async start(consume:(samples:Float32Array)=>void, lost:(reason:Error)=>void,
              choice:MicChoice, onInfo:(info:InputInfo)=>void) {
    if(!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode || !window.AudioContext)
      throw new Error("Use current Chrome or Edge on localhost or HTTPS for microphone access.");
    const ctx=this.context=new AudioContext({latencyHint:"interactive"});
    try {
      const convert=new To16k(ctx.sampleRate);
      await Promise.race([ctx.resume(),new Promise<never>((_,reject)=>{
        this.timer=window.setTimeout(()=>reject(new Error("Audio context suspended. Click Retry or reload this tab.")),4000);
      })]);
      window.clearTimeout(this.timer);
      if(this.ended)return;
      try{await ctx.audioWorklet.addModule("/live-pcm.js?v=2");}
      catch{throw new Error("Cannot load the audio worklet. Hard refresh this page or rebuild the demo.");}
      if(this.ended)return;
      const stream=await navigator.mediaDevices.getUserMedia({audio:constraints(choice),video:false});
      if(this.ended){stream.getTracks().forEach(t=>t.stop());return;}
      this.stream=stream;
      const track=stream.getAudioTracks()[0];
      if(!track || track.readyState!=="live")throw new Error("No live microphone track. Choose an active input.");
      const info=()=>{
        const s=track.getSettings();
        if(!this.ended) onInfo({label:track.label, trackRate:s.sampleRate, channels:s.channelCount,
          contextRate:ctx.sampleRate,echo:s.echoCancellation,noise:s.noiseSuppression,gain:s.autoGainControl,
          state:ctx.state,muted:track.muted});
      };
      track.onmute=track.onunmute=ctx.onstatechange=info;
      track.onended=()=>lost(new Error("Microphone disconnected. Select a working input and retry."));
      const node=this.node=new AudioWorkletNode(ctx,"sada-pcm",{channelCount:1,channelCountMode:"explicit"});
      let last=performance.now();
      node.port.onmessage=({data})=>{
        if(this.ended)return;
        try {
          if(data===null){
            const tail=convert.flush();
            if(tail.length)consume(tail);
            this.drain?.();
          }else{
            last=performance.now();
            const output=convert.push(data);
            if(output.length)consume(output);
          }
        }catch(e){lost(new Error(micError(e)));}
      };
      node.onprocessorerror=()=>lost(new Error("Audio worklet failed. Reload the tab and try another input."));
      this.source=ctx.createMediaStreamSource(stream);
      this.source.connect(node);
      const muted=ctx.createGain(); muted.gain.value=0;
      node.connect(muted).connect(ctx.destination);
      info();
      this.monitor=window.setInterval(()=>{
        if(!this.ended && !this.drain && performance.now()-last>5000)
          lost(new Error("No microphone packets for five seconds ("+ctx.state+"). Check device mute, bring this tab forward and retry."));
      },1000);
    }catch(e){this.dispose();throw new Error(micError(e));}
  }

  async stop(){
    try{
      if(this.node && !this.ended){
        const node=this.node;
        await new Promise<void>((resolve,reject)=>{
          this.drain=resolve;
          this.timer=window.setTimeout(()=>reject(new Error("Microphone flush timed out. The final audio is incomplete.")),2000);
          node.port.postMessage("flush");
        });
      }
    }finally{this.dispose();}
  }

  dispose(){
    if(this.ended)return;
    this.ended=true;
    window.clearInterval(this.monitor);
    window.clearTimeout(this.timer);
    this.stream?.getTracks().forEach(t=>{t.onended=t.onmute=t.onunmute=null;t.stop();});
    this.source?.disconnect();
    this.node?.disconnect();
    this.node?.port.close();
    if(this.context && this.context.state!=="closed"){
      this.context.onstatechange=null;
      void this.context.close();
    }
    this.drain?.();
  }
}
