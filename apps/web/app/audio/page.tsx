import { AudioWorkspace } from "@/components/audio-workspace";

export const metadata = { title: "Audio analysis" };

export default function AudioPage() {
  return <>
    <div className="page-heading"><div><h1>Audio analysis</h1>
      <p>Review an Arabic call for fraud language and signs of synthetic speech.</p>
    </div></div>
    <AudioWorkspace />
  </>;
}
