import type { paths } from "@contracts/api";

const path = "/api/v1/fraud/predict" satisfies keyof paths;
type Operation = paths[typeof path]["post"];
type Request = Operation["requestBody"]["content"]["application/json"];
export type Prediction = Operation["responses"][200]["content"]["application/json"];

function isPrediction(value: unknown): value is Prediction {
  if (!value || typeof value !== "object") return false;
  return "label" in value && (value.label === "scam" || value.label === "not_scam")
    && "scam_probability" in value && typeof value.scam_probability === "number"
    && value.scam_probability >= 0 && value.scam_probability <= 1
    && "model_id" in value && typeof value.model_id === "string" && value.model_id.length > 0
    && "supporting_terms" in value && Array.isArray(value.supporting_terms)
    && value.supporting_terms.length <= 5 && value.supporting_terms.every(term => typeof term === "string");
}

export async function classifyTranscript(text: string): Promise<Prediction> {
  const body: Request = { text };
  const response = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json", "X-SADA-Context":"true" },
    body: JSON.stringify(body), cache: "no-store", signal: AbortSignal.timeout(15000),
  });
  if (response.status === 503) throw new Error("The trained fraud baseline is unavailable.");
  if (response.status === 400) {
    const error = await response.json();
    throw new Error(typeof error?.detail === "string" ? error.detail : "Unsupported transcript.");
  }
  if (response.status === 422) throw new Error("Enter an Arabic transcript of up to 8,000 characters.");
  if (!response.ok) throw new Error("The fraud API is unavailable. Try again when it is online.");
  const result: unknown = await response.json();
  if (!isPrediction(result)) throw new Error("The API returned an invalid prediction.");
  return result;
}
