import type { paths } from "@contracts/api";

export const healthPath = "/api/v1/health" satisfies keyof paths;
type Responses = paths[typeof healthPath]["get"]["responses"];
type Health = Responses[200]["content"]["application/json"] | Responses[503]["content"]["application/json"];

export async function readHealth(signal: AbortSignal): Promise<Health> {
  const response = await fetch(healthPath, { cache: "no-store", signal });
  const body: unknown = await response.json();
  if (body && typeof body === "object" && "service" in body && body.service === "sada-api"
      && "status" in body && "database" in body) {
    if (response.status === 200 && body.status === "healthy" && body.database === "reachable") {
      return { service: body.service, status: body.status, database: body.database };
    }
    if (response.status === 503 && body.status === "degraded" && body.database === "unavailable") {
      return { service: body.service, status: body.status, database: body.database };
    }
  }
  throw new Error("Unexpected health response");
}
