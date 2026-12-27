"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Headphones, Mic, Send, Square, Trash2, Volume2, VolumeX } from "lucide-react";
import {
  assistantReply, localArabicVoice, questionWav, QUESTION_SECONDS, sources,
  type AssistantEvidence, type AssistantReply,
} from "@/lib/assistant";
import { constraints, type MicChoice } from "@/lib/microphone";
import { generate } from "@/lib/generation";
import "@/app/assistant.css";

type Props = {
  evidence: AssistantEvidence;
  blocked: boolean;
  generative?: boolean;
  input?: MicChoice;
  onBusy: (active: boolean) => void;
  askVoice: (audio: Blob) => Promise<string>;
};
type Phase = "idle" | "permission" | "recording" | "transcribing" | "speaking" | "generating";
type Turn = { question: string; reply: AssistantReply; followup?: string; speed?: string };

export function SadaAssistant({ evidence, blocked, onBusy, askVoice, generative, input }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [useModel, setUseModel] = useState(false);
  const controller = useRef<AbortController|null>(null);
  const [question, setQuestion] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [voiceName, setVoiceName] = useState("");
  const [muted, setMuted] = useState(false);
  const current = useRef({ evidence, blocked, onBusy, muted });
  const thread = useRef<HTMLDivElement>(null);
  const operation = useRef(0);
  const recorder = useRef<MediaRecorder | null>(null);
  const utterance = useRef<SpeechSynthesisUtterance | null>(null);
  const timeout = useRef<number | undefined>(undefined);

  useEffect(() => { current.current = { evidence, blocked, onBusy, muted }; }, [evidence, blocked, onBusy, muted]);
  useEffect(() => {
    if (thread.current) thread.current.scrollTop = thread.current.scrollHeight;
  }, [turns]);

  const stop = useCallback(() => {
    operation.current++;
    if (controller.current) {
      controller.current.abort();
      controller.current = null;
      setTurns(old=>old.map(t=>t.speed ? t : {...t, followup:undefined}));
    }
    window.clearTimeout(timeout.current);
    const rec = recorder.current;
    recorder.current = null;
    if (rec) {
      rec.onstop = rec.ondataavailable = rec.onerror = null;
      if (rec.state !== "inactive") rec.stop();
      rec.stream.getTracks().forEach(t => t.stop());
    }
    if (utterance.current) {
      utterance.current = null;
      window.speechSynthesis.cancel();
    }
    current.current.onBusy(false);
    setPhase("idle");
  }, []);

  useEffect(() => {
    const synth = window.speechSynthesis;
    function refreshVoice() {
      setVoiceName(localArabicVoice(synth.getVoices())?.name ?? "");
    }
    if (synth && window.SpeechSynthesisUtterance) {
      refreshVoice();
      synth.addEventListener("voiceschanged", refreshVoice);
    }
    const onHidden = () => { if (document.hidden) stop(); };
    document.addEventListener("visibilitychange", onHidden);
    return () => {
      document.removeEventListener("visibilitychange", onHidden);
      synth?.removeEventListener("voiceschanged", refreshVoice);
      stop();
    };
  }, [stop]);
  useEffect(() => { if (blocked) stop(); }, [blocked, stop]);

  function speak(text: string) {
    const synth = window.speechSynthesis;
    if (current.current.blocked || current.current.muted || recorder.current || !synth || !window.SpeechSynthesisUtterance) return;
    // Never leave voice selection to the browser's potentially remote default.
    const voice = localArabicVoice(synth.getVoices());
    if (!voice) return;
    const id = ++operation.current;
    const item = new SpeechSynthesisUtterance(text);
    item.voice = voice;
    item.lang = voice.lang;
    item.onend = () => { if (operation.current === id) stop(); };
    item.onerror = () => {
      if (operation.current === id) {
        stop();
        setError("تعذّر تشغيل الصوت المحلي. يمكنك قراءة الرد.");
      }
    };
    utterance.current = item;
    current.current.onBusy(true);
    setPhase("speaking");
    timeout.current = window.setTimeout(() => { if (operation.current === id) stop(); }, 60000);
    try { synth.speak(item); }
    catch { stop(); setError("تعذّر تشغيل الصوت المحلي."); }
  }

  async function ask(text: string) {
    const clean = text.trim();
    if (!clean) return;
    const reply = assistantReply(clean, current.current.evidence, turns.at(-1)?.reply.topic);
    setError("");
    setTurns(old => [...old.slice(-11), {question:clean, reply}]);
    setQuestion("");
    if (!useModel || !generative || current.current.blocked) {
      speak(reply.text);
      return;
    }
    const id = ++operation.current;
    const abort = controller.current = new AbortController();
    const ev = current.current.evidence;
    const update = (followup: string, speed?:string) => {
      if (operation.current === id)
        setTurns(old => [...old.slice(0,-1), {question:clean,reply,followup,speed}]);
    };
    setPhase("generating");
    onBusy(true);
    timeout.current = window.setTimeout(()=>abort.abort(), 48000);
    let spoken = reply.text;
    try {
      const result = await generate({
        question:clean.slice(0,500), topic:reply.topic,
        finding_ref:ev.findingRef ?? undefined,
        observed:reply.topic === "voice" ? ev.spoof+ev.bonaFide>0 : !!ev.transcript.trim(),
        history:turns.slice(-3).map(t=>({question:t.question.slice(0,500), followup:t.followup??""})),
      },abort.signal,update);
      if (operation.current !== id) return;
      update(result.text, result.rate.toFixed(1)+" tok/s · "+Math.round(result.first*1000)+" ms TTFT");
      spoken += " "+result.text;
    } catch {
      if (operation.current !== id) return;
      update("");
      setError("تعذّر توليد المتابعة محليًا. الرد المعروض مبني على القواعد فقط.");
    } finally {
      if (operation.current === id) {
        window.clearTimeout(timeout.current);
        controller.current = null;
        setPhase("idle");
        onBusy(false);
      }
    }
    if (operation.current === id) speak(spoken);
  }

  function finishRecording() {
    const rec = recorder.current;
    if (!rec || rec.state !== "recording") return;
    window.clearTimeout(timeout.current);
    setPhase("transcribing");
    rec.stop();
    rec.stream.getTracks().forEach(t => t.stop());
  }

  async function startQuestion() {
    if (blocked || phase !== "idle" || utterance.current) return;
    setError("");
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.OfflineAudioContext) {
      setError("التسجيل غير متاح في هذا المتصفح. اكتب سؤالك بالعربية.");
      return;
    }
    const id = ++operation.current;
    const active = () => id === operation.current && !current.current.blocked;
    setPhase("permission"); onBusy(true);
    let stream: MediaStream | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:input?constraints(input):{channelCount:1, echoCancellation:true}});
      if (!active()) { stream.getTracks().forEach(t => t.stop()); return; }
      const rec = new MediaRecorder(stream);
      recorder.current = rec;
      const chunks: Blob[] = [];
      rec.ondataavailable = event => { if (active() && event.data.size) chunks.push(event.data); };
      rec.onerror = () => { if (active()) { stop(); setError("توقف التسجيل. جرّب مرة أخرى."); } };
      rec.onstop = async () => {
        rec.stream.getTracks().forEach(t => t.stop());
        if (!active()) return;
        window.clearTimeout(timeout.current);
        setPhase("transcribing");
        const blob = new Blob(chunks,{type:rec.mimeType});
        try {
          if (!blob.size || blob.size > 4 * 1024 * 1024) throw new Error("Invalid recording");
          const audio = await new OfflineAudioContext(1,1,16000).decodeAudioData(await blob.arrayBuffer());
          if (!active()) return;
          const text = await askVoice(questionWav(audio));
          if (!active()) return;
          if (!text.trim()) throw new Error("No question");
          stop();
          ask(text);
        } catch {
          if (active()) {
            stop();
            setError("لم أتمكن من تفريغ السؤال. تكلّم بوضوح أو اكتب سؤالك.");
          }
        }
      };
      rec.start();
      setPhase("recording");
      timeout.current = window.setTimeout(finishRecording, QUESTION_SECONDS * 1000);
    } catch {
      stream?.getTracks().forEach(t => t.stop());
      if (active()) { stop(); setError("الميكروفون غير متاح. راجع إذن التسجيل أو اكتب سؤالك."); }
    }
  }

  const busy = phase !== "idle";
  return <section className="panel sada-assistant" aria-labelledby="assistant-title">
    <div className="sa-head">
      <h2 id="assistant-title"><Headphones size={20}/>SADA Assistant</h2>
      <span className="planned">{generative && useModel ? "Rules + Qwen · CPU" : "Rule-based"}</span>
    </div>
    <div dir="rtl" lang="ar" className="sa-body">
      <p>أشرح نتائج الجلسة بقواعد محددة. لا تكتب أو تسجّل أي بيانات سرية.</p>
      {generative && <label className="sa-mode">
        <input type="checkbox" checked={useModel} disabled={busy||blocked} onChange={e=>setUseModel(e.target.checked)}/>
        متابعة بالمصري مع <bdi>Qwen</bdi> محليًا
        <small>يولّد نصيحة وسؤالًا ضمن عبارات محدودة من آخر ثلاث رسائل. نتائج الفحص تُعرض مباشرة من الجلسة.</small>
      </label>}
      <div className="sa-quick">
        {["ما نتيجة التحليل؟","هل الصوت مزيف؟","أعمل إيه؟"].map(q =>
          <button type="button" disabled={busy} key={q} onClick={() => ask(q)}>{q}</button>)}
      </div>
      <div role="log" aria-label="المحادثة" ref={thread} className="sa-thread" tabIndex={turns.length ? 0 : -1}>
        {turns.map(({question:q,reply,followup,speed}, i) => <div key={i}>
          <p className="sa-question" dir="auto">{q}</p>
          <p className="sa-answer">{reply.text}</p>
          {reply.source && <a href={sources[reply.source].url} target="_blank" rel="noreferrer">{sources[reply.source].name}</a>}
          {followup && <div className="sa-follow"><small dir="ltr">Qwen · {speed??"…"}</small>
            <p>{followup}</p></div>}
        </div>)}
      </div>
      <form className="sa-compose" onSubmit={e => {e.preventDefault(); if (!busy) ask(question);}}>
        <input aria-label="سؤالك" placeholder="اكتب سؤالك هنا" value={question} maxLength={500}
          disabled={busy} onChange={e => setQuestion(e.target.value)}/>
        <button type="submit" aria-label="إرسال" disabled={!question.trim() || busy}><Send size={17}/></button>
      </form>
      <div className="sa-controls">
        {phase === "recording" ?
          <button type="button" className="sa-recording" onClick={finishRecording}><Square size={14}/>إنهاء وإرسال</button> :
          <button type="button" onClick={startQuestion} disabled={blocked || busy}><Mic size={16}/>سؤال صوتي</button>}
        {busy && <button type="button" onClick={stop}>{phase === "speaking" ? "إيقاف الصوت" : "إلغاء"}</button>}
        <button type="button" aria-pressed={muted} disabled={!voiceName && !utterance.current} onClick={() => {
          if (utterance.current) stop();
          setMuted(!muted);
        }}>{muted ? <VolumeX size={16}/> : <Volume2 size={16}/>}{muted ? "تشغيل الصوت" : "كتم الصوت"}</button>
        {!!turns.length && <button type="button" aria-label="مسح المحادثة" title="مسح المحادثة"
          onClick={() => {stop();setTurns([]);setError("");setQuestion("");}}><Trash2 size={15}/></button>}
      </div>
      <p className="sa-note" role="status">{blocked ? "أوقف تسجيل المكالمة مؤقتًا للسؤال بالصوت أو لسماع الرد." :
        phase === "recording" ? "جارٍ تسجيل السؤال وإرساله تلقائيًا بعد ١٤ ثانية." :
        phase === "permission" ? "في انتظار إذن الميكروفون…" :
        phase === "transcribing" ? "جارٍ تفريغ السؤال محليًا…" :
        phase === "generating" ? "جارٍ توليد المتابعة على جهازك…" :
        phase === "speaking" ? "جارٍ تشغيل الرد بجهازك…" :
        "يُرسل السؤال الصوتي تلقائيًا للتحليل المحلي بعد ١٤ ثانية."}</p>
      {!voiceName && <p className="sa-note">لا يوجد صوت عربي محلي متاح. ستظهر الردود كتابةً فقط.</p>}
      {voiceName && !muted && <small>الصوت المحلي · <bdi>{voiceName}</bdi></small>}
      {error && <p role="alert">{error}</p>}
    </div>
  </section>;
}
