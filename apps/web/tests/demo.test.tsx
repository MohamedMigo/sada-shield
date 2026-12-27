import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { AudioWorkspace } from "@/components/audio-workspace";
import { peaks } from "@/components/waveform";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); sessionStorage.clear(); });

it("measures peaks from every channel and preserves silence", () => {
  const input = {numberOfChannels:2,getChannelData:(channel:number) =>
    new Float32Array(channel ? [0,.5,0,0] : [-1,0,0,.25])} as AudioBuffer;
  expect(peaks(input,4)).toEqual([1,.5,0,.25]);
});

it("shows the selected profile and handles an unavailable public input", async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(Response.json({live_local:true,advanced_demo:true,sample:true}))
    .mockResolvedValueOnce(new Response("",{status:404}));
  vi.stubGlobal("fetch",fetcher);
  render(<AudioWorkspace/>);
  fireEvent.click(await screen.findByRole("button",{name:"Advanced Demo"}));
  expect(screen.getByText("Saved Kaggle inference")).toBeDefined();
  fireEvent.click(screen.getByRole("button",{name:"Load demo sample"}));
  expect((await screen.findByRole("alert")).textContent).toContain("unavailable");
  fireEvent.click(screen.getByRole("button",{name:"Live Local"}));
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.getByText("Live CPU inference")).toBeDefined();
  expect(fetcher.mock.calls.map(call=>call[0])).toEqual(["/api/v1/audio/profiles","/api/v1/audio/sample"]);
});

it("disables saved inference if the result files are unverified", async () => {
  vi.stubGlobal("fetch",vi.fn().mockResolvedValue(Response.json({live_local:true,advanced_demo:false,sample:false})));
  render(<AudioWorkspace/>);
  const button=await screen.findByRole("button",{name:"Advanced Demo"});
  expect((button as HTMLButtonElement).disabled).toBe(true);
  expect(screen.queryByText("Load demo sample")).toBeNull();
});

it("does not claim local or saved execution if profile discovery fails", async () => {
  vi.stubGlobal("fetch",vi.fn().mockRejectedValue(new Error("offline")));
  render(<AudioWorkspace/>);
  expect((await screen.findByRole("alert")).textContent).toContain("could not be checked");
  expect(screen.queryByText("Live CPU inference")).toBeNull();
});
