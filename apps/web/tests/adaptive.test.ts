import {describe,expect,it} from "vitest";
import {Endpoint} from "../lib/adaptive";

function capture(talk=false){
  const events:{samples:number;start:number;cutoff:number;final:boolean}[]=[];
  const gate=new Endpoint(p=>events.push({samples:p.pcm.length,start:p.start,cutoff:p.cutoff,final:p.final}),0,talk);
  return {events,gate};
}
const tone=(n:number)=>new Float32Array(n).fill(.02);

describe("Speech endpoint",()=>{
  it("discards silence and finalizes after a short pause with bounded pre-roll",()=>{
    const {events,gate}=capture();
    gate.add(new Float32Array(160000));
    expect(events).toHaveLength(0);
    gate.add(tone(16000));
    gate.add(new Float32Array(9600));
    expect(events.some(p=>p.final)).toBe(false);
    gate.add(new Float32Array(800));
    gate.flush();
    expect(events.filter(p=>p.final)).toEqual([{start:155200,cutoff:0,samples:31200,final:true}]);
  });
  it("offers early revisable previews then splits with 600ms overlap",()=>{
    const {events,gate}=capture();
    gate.add(tone(160000));gate.flush();
    expect(events.slice(0,2).map(p=>p.samples)).toEqual([10400,16800]);
    const finals=events.filter(p=>p.final);
    expect(finals).toHaveLength(2);
    expect(finals[1].cutoff).toBe(9600);
    expect(finals[1].start+finals[1].cutoff).toBe(128000);
    expect(finals[1].start+finals[1].samples).toBe(160000);
  });
  it("sends a single complete question in Talk mode and ignores clicks",()=>{
    const {events,gate}=capture(true);
    gate.add(tone(800));gate.add(new Float32Array(16000));
    expect(events).toHaveLength(0);
    gate.add(tone(40000));gate.add(new Float32Array(16000));
    gate.flush();
    expect(events).toHaveLength(1);
    expect(events[0].final).toBe(true);
  });
});
