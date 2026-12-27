import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { PDFDocument } from "pdf-lib";
import { AnalysisTools } from "@/components/analysis-tools";
import { HistoryList } from "@/components/history";
import { remember, records, type RecordData } from "@/lib/records";
import { createPdf } from "@/lib/report";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

const fixture: RecordData = { id:"test", date:new Date().toISOString(), text:"موعد الطبيب",
  fraud:{ label:"not_scam", scam_probability:.42, supporting_terms:[], model_id:"fixture-only" } };

it("keeps bounded tab history and excludes bearer tokens", () => {
  for (let i=0; i<23; i++) remember({...fixture, id:String(i)});
  const extra = { ...fixture, access_token:"token-fixture" };
  remember(extra); remember(fixture);
  expect(records()).toHaveLength(20);
  expect(JSON.stringify(records())).not.toContain("token-fixture");
  remember({...fixture, id:"expired", date:new Date(0).toISOString()});
  expect(records().some(x=>x.id === "expired")).toBe(false);
});

it("records an explicit comparison separately and allows clearing history", async () => {
  const mock = vi.fn().mockResolvedValue(Response.json({ label:"scam",model:"fixture", revision:"fixture",score:.8,
    threshold:.6,processing_s:.05,execution:"kaggle_batch" }));
  vi.stubGlobal("fetch", mock);
  render(<AnalysisTools initial={fixture}/>);
  expect(mock).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Compare CAMeLBERT-DA"));
  await screen.findByText("Scam language");
  // History is written in a React effect after the comparison renders.
  await waitFor(() => expect(records()[0]?.comparison?.label).toBe("scam"));
  expect(records()[0].fraud?.label).toBe("not_scam");
  expect(mock.mock.calls[0][1].body).toBe(JSON.stringify({text:fixture.text}));
  cleanup(); render(<HistoryList/>);
  fireEvent.click(await screen.findByText("Clear history"));
  fireEvent.click(screen.getByText("Confirm clear"));
  expect(records()).toHaveLength(0);
});

it("retains the baseline when experimental inference fails", async () => {
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(Response.json({}, {status:503})));
  render(<AnalysisTools initial={fixture}/>);
  fireEvent.click(screen.getByText("Compare CAMeLBERT-DA"));
  expect((await screen.findByRole("alert")).textContent).toContain("unavailable");
  expect(records()[0].comparison).toBeUndefined();
  expect(records()[0].fraud).toEqual(fixture.fraud);
});

it("creates a readable PDF even with unavailable results", async () => {
  const blob=await createPdf({...fixture,text:"",fraud:undefined});
  expect(blob.type).toBe("application/pdf");
  const reader=new FileReader();
  const bytes=await new Promise<ArrayBuffer>((resolve,reject)=>{
    reader.onload=()=>resolve(reader.result as ArrayBuffer);
    reader.onerror=reject;
    reader.readAsArrayBuffer(blob);
  });
  const pdf=await PDFDocument.load(new Uint8Array(bytes));
  expect(pdf.getPageCount()).toBe(1);
  expect(pdf.getTitle()).toContain("SADA Shield");
});
