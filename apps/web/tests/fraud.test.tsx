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
