import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { FraudForm } from "@/components/fraud-form";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

function submit() {
  render(<FraudForm />);
  fireEvent.change(screen.getByLabelText("Arabic transcript"), { target: { value: "موعد الطبيب" } });
  fireEvent.click(screen.getByRole("button", { name: "Analyze transcript" }));
}

it("sends the transcript and displays only the prediction returned by the API", async () => {
  const fetcher = vi.fn().mockResolvedValue(Response.json({
    label: "not_scam", scam_probability: 0.24, supporting_terms: ["موعد"], model_id: "test-only",
  }));
  vi.stubGlobal("fetch", fetcher);
  submit();
  expect(await screen.findByText("24.0%")).toBeDefined();
  expect(screen.getByText("Non-scam")).toBeDefined();
  expect(screen.getByText("موعد")).toBeDefined();
  expect(fetcher.mock.calls[0][0]).toBe("/api/v1/fraud/predict");
  expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual({ text: "موعد الطبيب" });
  fireEvent.change(screen.getByLabelText("Arabic transcript"), { target: { value: "نص جديد" } });
  expect(screen.queryByText("Model result")).toBeNull();
});

it.each([
  [503, {}, "unavailable"],
  [400, { detail: "Unsupported transcript" }, "Unsupported transcript"],
  [200, { label: "scam", scam_probability: 2 }, "invalid prediction"],
])("reports an unavailable or invalid prediction (%s)", async (status, body, message) => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(body, { status: Number(status) })));
  submit();
  expect((await screen.findByRole("alert")).textContent).toContain(message);
  expect(screen.queryByText("Model result")).toBeNull();
});


it("compares fresh API results and clears both on request", async () => {
  const fetcher = vi.fn();
  for (const [label, scam_probability] of [["scam", 0.81], ["not_scam", 0.21]] as const) {
    fetcher.mockResolvedValueOnce(Response.json({
      model_id: "test-only", label, scam_probability, supporting_terms: ["كود"],
    }));
  }
  vi.stubGlobal("fetch", fetcher);
  render(<FraudForm />);
  const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
  click("Direct request");
  expect(fetcher).not.toHaveBeenCalled();
  click("Analyze transcript");
  await screen.findByText("81.0%");
  click("Keep result and compare");
  expect(screen.queryByText("Model result")).toBeNull();
  click("Quoted warning");
  click("Analyze transcript");
  expect(await screen.findByText("Label changed")).toBeDefined();
  expect(screen.getByText(/percentage points/).textContent).toContain("-60.0");
  expect(fetcher).toHaveBeenCalledTimes(2);
  expect(JSON.parse(fetcher.mock.calls[1][1].body).text).toContain("اقفل المكالمة");
  click("Clear all");
  expect(screen.queryByText("Label changed")).toBeNull();
  expect(screen.queryByLabelText("First result")).toBeNull();
});

it("does not compare models across releases and removes a kept result independently",async()=>{
  const fetcher=vi.fn();
  for(const model_id of ["old-fixture","new-fixture"]){
    fetcher.mockResolvedValueOnce(Response.json({model_id,label:"scam",scam_probability:.81,supporting_terms:[]}));
  }
  vi.stubGlobal("fetch",fetcher);
  submit();
  fireEvent.click(await screen.findByText("Keep result and compare"));
  fireEvent.click(screen.getByText("Routine message"));
  fireEvent.click(screen.getByText("Analyze transcript"));
  await screen.findByText(/Model changed/);
  expect(screen.queryByText(/percentage points/)).toBeNull();
  fireEvent.click(screen.getByText("Remove comparison"));
  expect(screen.queryByLabelText("First result")).toBeNull();
  expect(screen.getByText("new-fixture")).toBeDefined();
});
