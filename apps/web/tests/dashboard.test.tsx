import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { HealthPanel } from "@/components/health-panel";
import { ModuleGrid } from "@/components/module-grid";
import { Shell } from "@/components/shell";

vi.mock("next/navigation", () => ({ usePathname: () => "/modules/fraud-nlp" }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const reply = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const healthy = () => reply(200, { service: "sada-api", status: "healthy", database: "reachable" });

describe("workspace shell", () => {
  it("exposes all navigation destinations and highlights the current section", () => {
    render(<Shell><p>Module detail</p></Shell>);
    const links = within(screen.getByRole("navigation")).getAllByRole("link");
    expect(links.map(link => link.getAttribute("href"))).toEqual(["/", "/live", "/audio", "/text", "/nlp", "/history", "/models"]);
    expect(links[3].getAttribute("aria-current")).toBe("page");
    expect(screen.getByRole("main").textContent).toBe("Module detail");
  });

  it("links all modules and distinguishes the text baseline from planned integrations", () => {
    render(<ModuleGrid />);
    expect(screen.getAllByText("Configurable provider")).toHaveLength(2);
    expect(screen.getByText("Text baseline")).toBeDefined();
    expect(screen.getAllByRole("link").map(link => link.getAttribute("href"))).toEqual([
      "/modules/speech-recognition", "/modules/fraud-nlp", "/modules/audio-deepfake",
    ]);
  });
});

describe("service health", () => {
  it("renders both live checks and lets the operator refresh after an outage", async () => {
    const fetcher = vi.fn().mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce(healthy());
    vi.stubGlobal("fetch", fetcher);
    render(<HealthPanel />);
    expect(await screen.findByText("Unavailable")).toBeDefined();
    expect(screen.getByText("Unknown")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findAllByText("Reachable")).toHaveLength(2);
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(fetcher.mock.calls[0][0]).toBe("/api/v1/health");
  });

  it("distinguishes a responding API from an unavailable database", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(reply(503, {
      service: "sada-api", status: "degraded", database: "unavailable",
    })));
    render(<HealthPanel />);
    expect(await screen.findByText("Unavailable")).toBeDefined();
    expect(screen.getByText("Reachable")).toBeDefined();
  });

  it("treats an unexpected success payload as an unknown database state", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(reply(200, { status: "healthy" })));
    render(<HealthPanel />);
    expect(await screen.findByText("Unknown")).toBeDefined();
    expect(screen.queryByText("Reachable")).toBeNull();
  });
});
