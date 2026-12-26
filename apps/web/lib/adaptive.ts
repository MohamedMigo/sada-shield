import type { components } from "@contracts/api";
import { local,pcmWav,type Token } from "./live";
import { measure,RATE } from "./microphone";

export type Turn=components["schemas"]["LiveWindow"];
export type Caption=components["schemas"]["Caption"];
type Packet={pcm:Float32Array; start:number; cutoff:number; final:boolean; onset:number};

// The browser gates transport. Silero in the inference worker decides whether
// the actual speech portion qualifies. The voice lane receives untouched PCM.
export class Endpoint {
  private data=new Float32Array(9*RATE);
  private used=0;
  private voiced=0;
  private quiet=0;
  private next=10400;
  private cut=0;
  private onset=0;
  private noise=.00035;
  private offset:number;
  constructor(private send:(part:Packet)=>void,offset=0,private talk=false){this.offset=offset;}

  add(samples:Float32Array){
    for(let at=0;at<samples.length;at+=800)this.feed(samples.subarray(at,at+800));
  }
  private feed(samples:Float32Array){
    const level=measure(samples);
    const active=level.rms>Math.max(.0012,Math.min(.012,this.noise*3));
    if(!this.voiced&&!active)this.noise=.96*this.noise+.04*level.rms;
    this.data.set(samples,this.used);this.used+=samples.length;
    if(active){
      if(!this.voiced)this.onset=performance.now()-samples.length*1000/RATE;
      this.voiced+=samples.length;this.quiet=0;
    }else this.quiet+=samples.length;
    if(!this.voiced && this.used>4800){
      this.shift(this.used-4800);
    }else if(this.voiced && (this.quiet>=10400 || this.used>=8*RATE)){
      this.flush(this.quiet<10400);
    }else if(!this.talk && this.voiced>=4000 && this.used-this.cut>=this.next){
      this.emit(false);
      this.next=this.used-this.cut+(this.next===10400?6400:14400);
    }
  }
  private shift(n:number){
    this.data.copyWithin(0,n,this.used);this.offset+=n;this.used-=n;this.cut=Math.max(0,this.cut-n);
  }
  private emit(final:boolean){
    this.send({pcm:this.data.slice(0,this.used),start:this.offset,cutoff:this.cut,final,onset:this.onset});
  }
  flush(continuous=false){
    const commit=this.voiced>=2400 && this.used-this.cut>=4000;
    if(commit)this.emit(true);
    const overlap=continuous&&commit?Math.min(9600,this.used):0;
    this.shift(this.used-overlap);this.cut=overlap;
    this.voiced=this.quiet=0;this.next=10400;
  }
}

// One pending, replaceable preview. Finals and text scoring use separate
// ordered lanes with bounded outstanding work. Older partials never commit.
export class SpeechLane {
  private decode=Promise.resolve();
  private score=Promise.resolve();
  private partial?:Packet;
  private pending=0;
  private scoring=0;
  private sequence=0;
  private index=0;
  private gate:Endpoint;
  private live=true;
  private samples=0;
  constructor(private auth:Token,private show:(preview:string,onset:number)=>void,
    private commit:(turn:Turn,onset:number)=>void,private assessed:(turn:Turn)=>void,
    private error:(e:unknown)=>void,private pause:()=>void){
    this.gate=new Endpoint(p=>this.enqueue(p));
  }
  add(x:Float32Array){this.samples+=x.length;this.gate.add(x);}
  private enqueue(p:Packet){
    if(!this.live)return;
    if(!p.final && this.pending){this.partial=p;return;}
    if(p.final){this.partial=undefined;this.sequence++;}
    const seq=this.sequence;
    this.pending++;
    this.decode=this.decode.then(async()=>{
      if(!this.live)return;
      const url="sessions/"+this.auth.id+"/captions?index="+this.index+"&start="+p.start+
        "&cutoff="+p.cutoff+"&finalize="+p.final;
      let result:Caption;
      try{result=await local<Caption>(url,"POST",this.auth.token,pcmWav(p.pcm));}
      catch(e){if(!p.final)return;throw e;}
      if(!this.live)return;
      if(!p.final){
        if(this.sequence===seq && result.turn.asr?.text)this.show(result.turn.asr.text,p.onset);
        return;
      }
      const index=this.index++;
      this.commit(result.turn,p.onset);
      if(result.turn.asr){
        this.scoring++;
        if(this.scoring>=4)this.pause();
        this.score=this.score.then(async()=>{
          if(!this.live)return;
          const turn=await local<Turn>("sessions/"+this.auth.id+"/context?index="+index,"POST",this.auth.token);
          if(this.live)this.assessed(turn);
        }).catch(e=>{if(this.live)this.error(e);}).finally(()=>{this.scoring--;});
      }
    }).catch(e=>{if(this.live)this.error(e);}).finally(()=>{
      this.pending--;
      if(this.partial&&!this.pending&&this.live){
        const latest=this.partial;this.partial=undefined;this.enqueue(latest);
      }
    });
    if(this.pending>=4)this.pause();
  }
  async flush(){
    this.partial=undefined;
    this.gate.flush();
    this.gate=new Endpoint(p=>this.enqueue(p),this.samples);
    await this.decode;
    await this.score;
  }
  close(){this.live=false;this.partial=undefined;}
}
