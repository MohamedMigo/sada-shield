import { HistoryList } from "@/components/history";

export const metadata = { title: "Analysis history" };
export default function HistoryPage() {
  return <>
    <div className="page-heading"><div><h1>Analysis history</h1>
      <p>Up to 20 results with transcripts, kept in this tab for up to an hour. Audio files and access tokens are excluded.</p>
      <p>Clearing this list removes browser copies. The API manages audio jobs separately.</p></div></div>
    <HistoryList/>
  </>;
}
