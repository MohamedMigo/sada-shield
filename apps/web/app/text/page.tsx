import Link from "next/link";
import { FraudForm } from "@/components/fraud-form";
export const metadata = { title: "Text analysis" };
export default function TextPage() {
  return <>
    <div className="page-heading"><div><h1>Text analysis</h1>
      <p>Assess an Arabic message or call transcript and inspect the supporting language.</p></div><Link className="secondary" href="/nlp">Open NLP Explorer</Link></div>
    <FraudForm/>
  </>;
}
