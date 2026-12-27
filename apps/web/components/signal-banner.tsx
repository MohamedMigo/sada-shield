import Link from "next/link";
import { ArrowRight, AudioLines, FileText } from "lucide-react";

// Decorative scope illustration. No trace is derived from an analysis.
export function SignalBanner() {
  return <section className="hero">
    <div className="hero-copy">
      <div className="eyebrow"><AudioLines size={18}/> Arabic voice intelligence</div>
      <h1>Detect fraud in<br/><span>Arabic conversations.</span></h1>
      <p>Check a call or message for signs of fraud. Review the words and the authenticity of the voice separately.</p>
      <div className="hero-buttons">
        <Link className="primary" href="/audio"><AudioLines size={19}/>Analyze audio<ArrowRight size={17}/></Link>
        <Link className="secondary" href="/text"><FileText size={18}/>Analyze text</Link>
      </div>
    </div>
    <svg className="security-art" viewBox="0 0 570 380" aria-hidden="true">
      <defs>
        <radialGradient id="aura"><stop stopColor="#3070fd" stopOpacity=".7"/><stop offset="1" stopColor="#3267ed" stopOpacity="0"/></radialGradient>
        <linearGradient id="surface" x2=".8" y2="1"><stop stopColor="#77f7ff"/><stop offset=".35" stopColor="#4273ee"/><stop offset=".7" stopColor="#2238ae"/><stop offset="1" stopColor="#10195d"/></linearGradient>
        <linearGradient id="edge" x2=".7" y2="1"><stop stopColor="#a8fbff"/><stop offset=".42" stopColor="#69bdff"/><stop offset=".8" stopColor="#6371f4"/><stop offset="1" stopColor="#c3b3ff"/></linearGradient>
        <linearGradient id="trace"><stop stopColor="#366bff" stopOpacity="0"/><stop offset=".28" stopColor="#36dfff"/><stop offset=".7" stopColor="#80deff"/><stop offset="1" stopColor="#7f6aff"/></linearGradient>
        <path id="shield" d="M0 -116 Q48 -86 96 -81 L96 -17 Q96 66 0 116 Q-96 66 -96 -17 L-96 -81 Q-48 -86 0 -116Z"/>
        <filter id="glow" x="-80%" width="260%" y="-80%" height="260%"><feGaussianBlur stdDeviation="6"/></filter>
      </defs>
      <circle cx="302" cy="188" r="240" fill="url(#aura)"/>
      <g fill="none" stroke="#6d9ffc">
        {[137,158,182].map(n=><circle key={n} cx="302" cy="188" r={n} opacity={n===158?.55:.21} strokeDasharray={n===158?"1 6":undefined}/>)}
        <path d="M145 188H459 M302 6V370" opacity=".25"/>
      </g>
      <g fill="none" stroke="url(#trace)">
        {Array.from({length:38},(_,i)=><path key={i} opacity=".5" strokeWidth=".85"
          d={`M-26 ${209+i*.6} C65 ${134-i*1.6} 100 ${339+i*.45} 178 ${166-i*1.25} S285 190 367 ${232+i*.5} S461 ${42+i*4} 600 ${220+i*1.7}`}/>)}
      </g>
      <g transform="translate(302 188)">
        <use href="#shield" fill="#1755eb" filter="url(#glow)" stroke="#4ae8ff" strokeWidth="7"/>
        <use href="#shield" fill="url(#surface)" stroke="url(#edge)" strokeWidth="3"/>
        <use href="#shield" fill="#101f64" stroke="#b0efff" strokeWidth="1.4" transform="scale(.887)"/>
        <path d="M0 -101 Q42 -75 84 -71 L84 -15 Q84 57 0 101Z" fill="#394de2" opacity=".32"/>
        <g strokeLinecap="round" strokeWidth="7">
          {[10,25,50,34,88,45,64,29,11].map((v,i)=><path key={i} d={`M${-52+i*13} ${-6-v/2}v${v}`} stroke={i%3===1?"#62ecff":"#caefff"}/>)}
        </g>
      </g>
      {[[175,69],[454,141],[147,219],[391,316],[495,88],[90,140]].map(([x,y])=><g key={x}><circle cx={x} cy={y} r="6" fill="#30f6ff" filter="url(#glow)"/><circle cx={x} cy={y} r="2.6" fill="#98faff"/></g>)}
    </svg>
  </section>;
}
