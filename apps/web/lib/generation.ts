import type { components } from "@contracts/api";
type Ask = components["schemas"]["Ask"];
type Fragment = components["schemas"]["Fragment"];

export async function generate(request: Ask, signal: AbortSignal, show: (text: string)=>void) {
  const response = await fetch("/api/v1/live/assistant", {
    method: "POST", signal, cache:"no-store", headers:{"Content-Type":"application/json"},
    body: JSON.stringify(request),
  });
  if (!response.ok || !response.body) throw new Error("Generator unavailable");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let partial = "", text = "";
  let complete: {text:string; rate:number; first:number} | undefined;
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      partial += chunk.value;
      const lines = partial.split("\n");
      partial = lines.pop()!;
      for (const line of lines) {
        const event: Fragment = JSON.parse(line);
        if (complete || event.error) throw new Error("Local inference interrupted");
        if (event.done && text && event.tokens_per_s && event.first_s != null) {
          complete = {text, rate:event.tokens_per_s, first:event.first_s};
          continue;
        }
        if (!event.delta || text.length + event.delta.length > 200) throw new Error("Invalid fragment");
        text += event.delta;
        show(text);
      }
    }
    if (complete && !partial) return complete;
    throw new Error("Incomplete local response");
  } finally {
    if (!complete) await reader.cancel().catch(()=>undefined);
    reader.releaseLock();
  }
}
