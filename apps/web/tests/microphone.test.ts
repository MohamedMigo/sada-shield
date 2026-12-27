import { expect,it,vi,afterEach } from "vitest";
import { constraints,measure,To16k,micError } from "@/lib/microphone";
import { sendWindow } from "@/lib/live";

afterEach(()=>vi.unstubAllGlobals());

it.each([16000,44100,48000,96000])("resamples %i Hz across irregular packets with no duplicate tail",rate=>{
  const pcm=Float32Array.from({length:rate*3+5},(_,i)=>.3*Math.sin(2*Math.PI*440*i/rate));
  const resampler=new To16k(rate);
  const output:number[]=[];
  for(let i=0;i<pcm.length;i+=811)output.push(...resampler.push(pcm.subarray(i,i+811)));
  output.push(...resampler.flush());
  expect(output.length).toBe(Math.floor(pcm.length*16000/rate));
  expect(resampler.flush()).toHaveLength(0);
  const one=new To16k(rate).push(pcm,true);
  expect(output.every((x,i)=>Math.abs(x-one[i])<1e-6)).toBe(true);
  expect(measure(one).rms).toBeCloseTo(.3/Math.sqrt(2),3);
  expect(Math.max(...output.map((x,i)=>i<64||i>output.length-64?0:Math.abs(x-.3*Math.sin(2*Math.PI*440*i/16000))))).toBeLessThan(.001);
});

it("rejects ultrasonic aliasing, preserves silence and detects invalid PCM",()=>{
  const pcm=Float32Array.from({length:48000},(_,i)=>Math.sin(2*Math.PI*12000*i/48000));
  expect(measure(new To16k(48000).push(pcm,true).slice(60,-60)).rms).toBeLessThan(.002);
  expect(measure(new To16k(44100).push(new Float32Array(44100),true))).toEqual({rms:0,peak:0});
  expect(()=>measure(Float32Array.of(NaN))).toThrow();
});

it("uses an exact chosen device and exposes permission guidance",()=>{
  expect(constraints({deviceId:"usb",processing:false})).toMatchObject({deviceId:{exact:"usb"},noiseSuppression:false});
  expect(constraints({deviceId:"",processing:true}).deviceId).toBeUndefined();
  expect(micError(Object.assign(new Error(),{name:"NotAllowedError"}))).toMatch(/site/);
});

it("rejects a mismatched window acknowledgement",async()=>{
  vi.stubGlobal("fetch",vi.fn(async()=>({ok:true,json:async()=>({windows:[{input_levels:{samples:100}}]})})));
  await expect(sendWindow({id:"fixture",token:"fixture"},0,new Float32Array(20),()=>true)).rejects.toThrow(/mismatch/);
});

it("retries a busy engine without changing the WAV or its index",async()=>{
  const fetch=vi.fn().mockResolvedValueOnce({ok:false,status:429,json:async()=>({detail:"busy"})})
    .mockResolvedValueOnce({ok:true,json:async()=>({windows:[{input_levels:{samples:20}}]})});
  vi.stubGlobal("fetch",fetch);
  await sendWindow({id:"fixture",token:"fixture"},0,new Float32Array(20),()=>true);
  expect(fetch.mock.calls[0][0]).toBe(fetch.mock.calls[1][0]);
  expect(fetch.mock.calls[0][1].body).toBe(fetch.mock.calls[1][1].body);
});
