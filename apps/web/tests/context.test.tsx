import { afterEach, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { Assessment } from "@/components/assessment";
import type { Advisory } from "@/lib/records";
import { assistantReply } from "@/lib/assistant";

afterEach(cleanup);
const text = "👋 ابعتلي الرمز";
const fixture: Advisory = {
  policy:"test-only", reason:"Fixture explanation", reason_ar:"مثال اختبار",
  action:"Check", action_ar:"راجع", agreement:"disagree",status:"High Risk",
  lexical:{known:1,tokens:2,weak:true,label:"scam",baseline_s:0.01,generic_support:[]},
  reading:{category:"DIRECT_SUSPICIOUS_REQUEST",active_secret:true,active_payment:false,
    pressure:false,incomplete:false,spans:[
      {rule:"active request",start:2,end:14,text:"ابعتلي الرمز"},
      {rule:"credential",start:9,end:14,text:"الرمز"}]},
};

it("preserves exact Arabic spans across emoji and overlapping cues",()=>{
  const view=render(<Assessment value={fixture} text={text}/>);
  expect(view.container.querySelector("blockquote")?.textContent).toBe(text);
  expect(view.container.querySelector('mark[title*="credential"]')?.textContent).toBe("الرمز");
  expect(screen.getByText("Classifier disagreement")).toBeDefined();
  view.rerender(<Assessment value={fixture} text="نص آخر"/>);
  expect(view.container.querySelector("mark")).toBeNull();
});

it("grounds the Arabic explanation and identifies disagreements",()=>{
  const response=assistantReply("ما نتيجة التحليل؟",{
    transcript:text,advisory:fixture,terms:[],bonaFide:0,spoof:0,abstained:false,
  });
  expect(response.text).toContain(fixture.reason_ar);
  expect(response.text).toContain("مختلفين");
  expect(response.text).toContain(fixture.action_ar);
});
