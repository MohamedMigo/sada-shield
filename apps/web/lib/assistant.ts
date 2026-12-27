/** Session-only Arabic guidance. These rules route questions, never classify a call. */
import type { Advisory } from "./records";
export type AssistantEvidence = {
  advisory?: Advisory | null;
  findingRef?: string | null;
  transcript: string;
  comparison?: "scam" | "not_scam";
  fraud?: "scam" | "not_scam";
  terms: string[];
  bonaFide: number;
  spoof: number;
  abstained: boolean;
};

export const sources = {
  bank: {
    name: "البنك المركزي المصري",
    url: "https://www.cbe.org.eg/ar/news-publications/news/2024/10/16/13/44/the-central-bank-of-egypt-asserts-on-the-importance-of-protecting-banking-and-personal-information",
  },
  verify: {
    name: "لجنة التجارة الفيدرالية الأمريكية",
    url: "https://consumer.ftc.gov/consumer-alerts/2026/01/how-handle-unexpected-calls-claim-your-money-risk",
  },
};

type Topic = "safety" | "code" | "voice" | "language" | "summary" | "help";
export type AssistantReply = { text: string; topic: Topic; source?: keyof typeof sources };

const normalize = (text: string) => text.toLowerCase()
  .replace(/[\u064b-\u065f\u0670ـ]/gu, "").replace(/[إأآٱ]/gu,"ا")
  .replace(/ى/gu, "ي").replace(/ة/gu, "ه").replace(/\s+/gu, " ").trim();

function questionTopic(question: string, previous?: Topic): Topic {
  const q = normalize(question);
  if (/رمز|كود|رقم سري|الرقم السري|كلمه (?:ال)?(?:مرور|سر)|بطاق|بيانات|otp|pin\b/u.test(q)) return "code";
  if (/اعمل اي|اتصرف|احمي|اتحقق|توصي|نصيح|نصايح|ابلغ|بلغ|حولت|تحويل|رابط|لينك|انصح|اتصل بمين|ماذا افعل|استرجع|حسابي|safety|advice/u.test(q)) return "safety";
  if (/صوت|مزيف|تزييف|تقليد|مفبرك|اصطناعي|حقيقي|voice|fake/u.test(q)) return "voice";
  if (/لخص|ملخص|نتيج|تحليل|المكالمه|summary/u.test(q)) return "summary";
  if (/ليه|لماذا|دليل|ادله|كلمات|سبب|اشرح|يعني ايه|ازاي|why/u.test(q) && previous) return previous;
  if (/احتيال|نصب|نصاب|دليل|ادله|كلمات|تحذير|خطر|نص|امان|امن|اطمن|مضمون|ليه|لماذا|fraud|scam/u.test(q)) return "language";
  return "help";
}

function language(e: AssistantEvidence) {
  if (!e.transcript.trim()) return "لا يوجد نص للمكالمة يمكنني تفسيره حتى الآن.";
  if (e.advisory) {
    const note = e.advisory.agreement === "disagree" ? " النموذجين مختلفين." : "";
    return e.advisory.reason_ar + note + " " + e.advisory.action_ar;
  }
  if (e.abstained) return "امتنع النظام عن إصدار حكم على النص. راجع دقة التفريغ وسياق الحوار.";
  if (!e.fraud) return "تحليل لغة المكالمة غير متاح حاليًا.";
  const label = e.fraud === "scam"
    ? "رصد مصنف النص نمطًا يشبه لغة الاحتيال. قد يشبه التحذير من الاحتيال محاولة فعلية."
    : "صنّف النموذج النص على أنه غير احتيالي. هذا لا يضمن أمان المكالمة.";
  // Cite short, observed Arabic terms only. Never read back numbers or a whole call.
  const content = " " + normalize(e.transcript).replace(/[^\p{L}]+/gu, " ") + " ";
  const terms = e.terms.filter(term => /^[ء-ي ]{2,32}$/u.test(term) && term.trim() &&
    content.includes(" " + normalize(term) + " ")).slice(0, 3);
  const extra = e.comparison && e.comparison !== e.fraud
    ? " المصنف التجريبي مختلف مع النتيجة. راجع النص قبل ما تاخد قرار." : "";
  return terms.length ? label + extra + " من الكلمات المؤثرة في التصنيف «" + terms.join("»، «") + "»." : label + extra;
}

function voice(e: AssistantEvidence) {
  const count = e.spoof + e.bonaFide;
  if (!count) return "لا توجد مقاطع صوتية لها نتيجة موثقة حتى الآن.";
  return "عدد المقاطع التي فحصها كاشف الصوت " + count + ". صُنّف " + e.spoof +
    " منها كصوت اصطناعي و" + e.bonaFide + " كصوت طبيعي. لا تكفي هذه النتيجة لتأكيد هوية المتصل أو نواياه.";
}

export function assistantReply(question: string, e: AssistantEvidence, previous?: Topic): AssistantReply {
  const topic = questionTopic(question, previous);
  switch (topic) {
    case "code": return { topic, source:"bank", text:
      "لا تشارك رمز التحقق أو الرقم السري أو بيانات بطاقتك مع المتصل. إذا شاركت أي بيانات، اتصل ببنكك فورًا من خلال قنواته الرسمية." };
    case "safety": return { topic, source:"verify", text:
      "إذا شككت في المكالمة، أنهها. لا تحوّل أموالًا أو تمنح أحدًا تحكمًا في جهازك. اتصل بالجهة بنفسك من تطبيقها الرسمي أو بالرقم المطبوع على بطاقتك. إذا حوّلت مالًا، أبلغ بنكك فورًا." };
    case "voice": return { topic, text:voice(e) };
    case "language": return { topic, text:language(e) };
    case "summary": return { topic, text:language(e) + " " + voice(e) };
    case "help": return { topic, text:"أستطيع شرح نتيجة النص أو فحص الصوت، وتقديم نصائح للتحقق من المتصل. جرّب «ما نتيجة التحليل؟» أو «أعمل إيه لو طلب مني كود؟»." };
  }
}

export function localArabicVoice(voices: SpeechSynthesisVoice[]) {
  const arabic = voices.filter(v => v.localService === true && /^ar(?:[-_]|$)/i.test(v.lang));
  return arabic.find(v => /^ar[-_]EG$/i.test(v.lang)) ?? arabic[0];
}

export const QUESTION_SECONDS = 14;

export function questionWav(audio: Pick<AudioBuffer, "sampleRate" | "length" | "numberOfChannels" | "getChannelData">): Blob {
  if (audio.sampleRate !== 16000 || !audio.numberOfChannels || audio.length < 4000 || audio.length > 15 * 16000)
    throw new Error("Question duration or sample rate unsupported");
  const channels = Array.from({length:audio.numberOfChannels}, (_, i) => audio.getChannelData(i));
  const bytes = new ArrayBuffer(44 + audio.length * 2);
  const view = new DataView(bytes);
  const tag = (offset: number, text: string) => {
    for (let i=0; i<text.length; i++) view.setUint8(offset+i, text.charCodeAt(i));
  };
  tag(0,"RIFF"); view.setUint32(4,bytes.byteLength-8,true); tag(8,"WAVEfmt ");
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,16000,true); view.setUint32(28,32000,true);
  view.setUint16(32,2,true); view.setUint16(34,16,true);
  tag(36,"data"); view.setUint32(40,audio.length*2,true);
  let peak = 0;
  for (let i=0; i<audio.length; i++) {
    let sum = 0;
    for (const channel of channels) sum += channel[i];
    const sample = Math.max(-1,Math.min(1,sum/channels.length));
    if (!Number.isFinite(sum)) throw new Error("Invalid samples");
    peak = Math.max(peak, Math.abs(sample));
    view.setInt16(44+2*i, Math.round(sample * 32767), true);
  }
  if (peak < .0001) throw new Error("Silent question");
  return new Blob([bytes],{type:"audio/wav"});
}
