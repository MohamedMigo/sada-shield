import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AudioAnalysis } from "@/components/audio-analysis";

// All wire responses in this suite are UI fixtures.
const job = {
  id: "fixture", audio_sha256: "a".repeat(64), duration_s: 1, completed_stages: 3,
  transcript: "موعد", transcript_source: "machine", transcript_revision: 1,
  asr: { status: "succeeded", result: { model: "fixture ASR", revision: "test", processing_s: .1, language: "ar", text: "موعد" } },
  fraud: { status: "needs_review", detail: "Review test transcript." },
  authenticity: { status: "failed", detail: "Test provider offline." },
};
beforeEach(() => {
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:fixture") });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

function drop(name = "fixture.wav") {
  fireEvent.drop(screen.getByText("Choose or drop an audio file"), {
    dataTransfer: { files: [new File(["fixture bytes"], name)] },
  });
}

it("rejects an unsupported file before enabling upload", () => {
  render(<AudioAnalysis />); drop("fixture.txt");
  expect(screen.getByRole("alert").textContent).toContain("WAV or MP3");
  expect((screen.getByRole("button", { name: "Analyze recording" }) as HTMLButtonElement).disabled).toBe(true);
});

it("keeps failure separate and submits an RTL correction without uploading audio again", async () => {
  const changed = { ...job, transcript: "تنبيه", transcript_source: "analyst", transcript_revision: 2,
    fraud: { status: "succeeded", result: { label: "scam", model_id: "fixture NLP", scam_probability: .82,
      processing_s: .03, transcript_revision: 2, supporting_terms: ["تنبيه"] } } };
  const fetcher = vi.fn().mockResolvedValueOnce(Response.json({ access_token: "fixture-only", job }))
    .mockResolvedValueOnce(Response.json(changed));
  vi.stubGlobal("fetch", fetcher);
  render(<AudioAnalysis />); drop();
  expect(screen.getByLabelText("Recording playback")).toBeDefined();
  fireEvent.click(screen.getByRole("button", { name: "Analyze recording" }));
  expect(await screen.findByText("Test provider offline.")).toBeDefined();
  const text = screen.getByRole("textbox");
  expect(text.getAttribute("dir")).toBe("rtl");
  fireEvent.change(text, { target: { value: "تنبيه" } });
  fireEvent.click(screen.getByRole("button", { name: "Reanalyze fraud" }));
  expect(await screen.findByText("Scam language detected")).toBeDefined();
  expect(screen.queryByText("Classified as bona fide")).toBeNull();
  expect(fetcher.mock.calls.map(([, init]) => init.method)).toEqual(["POST", "PUT"]);
  expect(fetcher.mock.calls[1][1].headers.Authorization).toBe("Bearer fixture-only");
  expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({ text: "تنبيه", base_revision: 1 });
  expect(fetcher.mock.calls[1][0]).toBe("/api/v1/audio/analyses/fixture/transcript");
});

it("polls a queued job and retries a transient status failure without resubmitting", async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(Response.json({ access_token: "fixture-only",
    job: { ...job, completed_stages: 0, transcript: "", asr: { status: "running" } } }))
    .mockRejectedValueOnce(new Error("Offline")).mockResolvedValueOnce(Response.json(job));
  vi.stubGlobal("fetch", fetcher);
  render(<AudioAnalysis />); drop();
  fireEvent.click(screen.getByRole("button", { name: "Analyze recording" }));
  expect(await screen.findByText("0 of 3 stages finished")).toBeDefined();
  fireEvent.click(await screen.findByRole("button", { name: "Retry status" }, { timeout: 3000 }));
  expect(await screen.findByText("3 of 3 stages finished", {}, { timeout: 3000 })).toBeDefined();
  expect(fetcher.mock.calls.filter(([, init]) => init.method === "POST")).toHaveLength(1);
});
