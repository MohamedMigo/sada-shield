import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { attention, similarity } from "@/components/context-exercises";
import type { components } from "@contracts/api";
import { NlpExplorer } from "@/components/nlp-explorer";

afterEach(()=>{ cleanup(); vi.unstubAllGlobals(); sessionStorage.clear(); });

it("does not submit a classroom example until asked and handles a model outage", async()=>{
  const call = vi.fn().mockResolvedValue(new Response(null,{status:503}));
  vi.stubGlobal("fetch",call);
  render(<NlpExplorer/>);
  fireEvent.click(screen.getByText("Warning"));
  expect(call).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Explore text"));
  expect((await screen.findByRole("alert")).textContent).toContain("unavailable");
  expect(screen.queryByText("Download PDF")).toBeNull();
  fireEvent.click(screen.getByText("Clear"));
  expect(screen.queryByRole("alert")).toBeNull();
  expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("");
});

it("keeps token inspection available after abstention and clears stale results on edit",async()=>{
  const text="زقزقوز";
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(Response.json({
    original:text,normalized:text,tokens:[text],unigrams:[text],bigrams:[],dimensions:2,
    active:[],prediction:null,status:"abstained",decision:null,model_id:"test-only"
  })));
  render(<NlpExplorer/>);
  fireEvent.change(screen.getByRole("textbox"),{target:{value:text}});
  fireEvent.click(screen.getByText("Explore text"));
  await screen.findByText("No known terms");
  expect(screen.getByText("Normalized")).toBeDefined();
  expect(screen.queryByText("Compare CAMeLBERT-DA")).toBeNull();
  fireEvent.click(screen.getByText("Everyday"));
  expect(screen.queryByText("No known terms")).toBeNull();
});

it("rejects an explanation for a different input",async()=>{
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(Response.json({ original:"different" })));
  render(<NlpExplorer/>);
  fireEvent.click(screen.getByText("Explore text"));
  expect((await screen.findByRole("alert")).textContent).toContain("verify");
});

it("matches the fixed attention exercise independently of classifier scores",()=>{
  expect(attention[1].weights[1]).toBeCloseTo(.503490,6);
  for(const row of attention) expect(row.weights.reduce((x,y)=>x+y,0)).toBeCloseTo(1);
  expect(attention[1].output[0]).toBeCloseTo(.751745,6);
});

it("uses matching sparse columns and refuses zero vectors or different model IDs",()=>{
  const fixture=(indices:number[]):components["schemas"]["Explanation"]=>({
    original:"اختبار",normalized:"اختبار",tokens:[],unigrams:[],bigrams:[],model_id:"fixture",dimensions:8,
    threshold:.5,intercept:0,decision:null,status:"abstained",prediction:null,
    active:indices.map(index=>({index,term:String(index),tfidf:1,count:1,idf:1,coefficient:0,contribution:0})),
  });
  const a=fixture([3,1]);
  expect(similarity(a,fixture([1,7]))).toBeCloseTo(.5);
  expect(similarity(a,fixture([1,3]))).toBeCloseTo(1);
  expect(similarity(a,fixture([]))).toBeNull();
  expect(similarity(a,{...a,model_id:"different"})).toBeNull();
});
