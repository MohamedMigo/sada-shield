import { expect,it } from "vitest";
import { Framer, pcmWav, stamp, summary } from "@/lib/live";

it("preserves all samples exactly once across interruptions and disjoint windows",()=>{
  const chunks:Float32Array[]=[];
  const capture=new Framer(4,a=>chunks.push(a));
  capture.add(Float32Array.of(1,2));
  capture.add(Float32Array.of(3,4,5,6,7,8,9));
  capture.flush();capture.flush();
  capture.add(Float32Array.of(10,11));capture.flush();
  expect(chunks.map(a=>Array.from(a))).toEqual([[1,2,3,4],[5,6,7,8],[9],[10,11]]);
  expect(()=>new Framer(0,()=>{})).toThrow();
});

it("creates exact PCM16 windows without padding, including silence",()=>{
  const wav=pcmWav(new Float32Array(64600));
  expect(wav.size).toBe(129244);
  expect(wav.type).toBe("audio/wav");
  expect(pcmWav(new Float32Array(1200)).size).toBe(2444);
  expect(stamp(124.41)).toBe("02:04");
  expect(summary().scored).toBe(0);
});
