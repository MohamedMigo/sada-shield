import Link from "next/link";
import { ArrowUpRight, Fingerprint, ScanText, ScrollText } from "lucide-react";
import { SignalBanner } from "@/components/signal-banner";
import { HistoryList } from "@/components/history";

const links = [
  { href:"/text", icon:ScanText, title:"Fraud language", detail:"See which Arabic terms support the text classifier’s decision." },
  { href:"/audio", icon:Fingerprint, title:"Voice authenticity", detail:"Check the start of a recording for signs of synthetic speech." },
  { href:"/models", icon:ScrollText, title:"Model evidence", detail:"Explore measured performance, sample sizes and limitations." }
];

export default function Overview() {
  return <>
    <SignalBanner/>
    <div className="feature-grid">{links.map(({href,icon:Icon,title,detail}) =>
      <Link className="feature" href={href} key={title}>
        <span className="feature-icon"><Icon/></span><ArrowUpRight className="arrow" size={18}/>
        <h2>{title}</h2><p>{detail}</p>
      </Link>)}</div>
    <HistoryList preview/>
  </>;
}
