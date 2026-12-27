import { Blob as NodeBlob } from "node:buffer";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SadaAssistant } from "@/components/sada-assistant";
import { assistantReply, localArabicVoice, questionWav, type AssistantEvidence } from "@/lib/assistant";

// Fixtures exercise assistant routing and browser controls, never model quality.
const empty: AssistantEvidence = { transcript:"", terms:[], bonaFide:0, spoof:0, abstained:false };
const signals: AssistantEvidence = {
  transcript:"موعد البنك اليوم", terms:["البنك", "غائب", "123456"], fraud:"scam", bonaFide:3, spoof:2, abstained:false,
};
const props = () => ({evidence:signals, blocked:false, onBusy:vi.fn(), askVoice:vi.fn()});
// jsdom's Blob omits the arrayBuffer implementation available in supported browsers.
beforeEach(() => { vi.stubGlobal("Blob",NodeBlob); });
afterEach(() => {
  cleanup(); vi.unstubAllGlobals(); vi.useRealTimers();
  Reflect.deleteProperty(navigator, "mediaDevices");
});

it("separates observed windows, text terms, missing evidence and abstention", () => {
  const reply = assistantReply("ما نتيجة التحليل؟", signals);
  expect(reply.text).toContain("«البنك»");
  expect(reply.text).not.toMatch(/غائب|123456/);
  expect(reply.text).toContain("المقاطع التي فحصها كاشف الصوت 5");
  expect(assistantReply("إيه الدليل؟",signals,"voice").topic).toBe("voice");
  expect(assistantReply("هل المكالمة آمنة؟",empty).text).toContain("لا يوجد نص");
  expect(assistantReply("هل الصوت مزيف؟",empty).text).toContain("لا توجد مقاطع");
  expect(assistantReply("فيه نصب؟",{...signals,abstained:true}).text).toContain("امتنع");
  expect(assistantReply("ده نصب؟",{...signals,fraud:"not_scam"}).text).toContain("لا يضمن");
});

it("routes Egyptian safety questions to guidance without treating the question as evidence", () => {
  expect(assistantReply("أديهم الكود؟",empty).source).toBe("bank");
  expect(assistantReply("أعمل إيه لو حد اتصل؟",empty).source).toBe("verify");
  expect(assistantReply("إيه أخبار الجو؟",signals).topic).toBe("help");
});

function pcm(value: number, length = 8000) {
  return {sampleRate:16000, numberOfChannels:2, length, getChannelData:() =>
    new Float32Array(length).fill(value)};
}
it("encodes bounded mono PCM16 questions with no synthetic padding", async () => {
  const wav = questionWav(pcm(.5));
  expect(wav.type).toBe("audio/wav");
  const bytes = new DataView(await wav.arrayBuffer());
  expect(bytes.byteLength).toBe(44+8000*2);
  expect(bytes.getUint32(24,true)).toBe(16000);
  expect(bytes.getUint16(22,true)).toBe(1);
  expect(bytes.getInt16(44,true)).toBe(16384);
  for (const input of [pcm(0),pcm(NaN),pcm(1,20),pcm(1,240001)]) expect(()=>questionWav(input)).toThrow();
});

const arabic = {name:"Fixture voice",localService:true,lang:"ar-EG"} as SpeechSynthesisVoice;
function synthesis(voices:SpeechSynthesisVoice[]) {
  const synth = {speak:vi.fn(), cancel:vi.fn(), getVoices:()=>voices, addEventListener:vi.fn(), removeEventListener:vi.fn()};
  vi.stubGlobal("SpeechSynthesisUtterance",class {constructor(public text:string){}});
  vi.stubGlobal("speechSynthesis",synth);
  return synth;
}
it("never uses remote speech or a non-Arabic fallback and keeps a clearable typed history", async () => {
  const voices = [{...arabic,localService:false},{...arabic,lang:"en-US"}];
  expect(localArabicVoice(voices)).toBeUndefined();
  const synth = synthesis(voices);
  render(<SadaAssistant {...props()}/>);
  fireEvent.change(screen.getByLabelText("سؤالك"),{target:{value:"كيف أتحقق من المتصل؟"}});
  fireEvent.click(screen.getByLabelText("إرسال"));
  expect(screen.getByRole("log").textContent).toContain("تطبيقها الرسمي");
  expect(synth.speak).not.toHaveBeenCalled();
  fireEvent.click(screen.getByLabelText("مسح المحادثة"));
  expect(screen.getByRole("log").textContent).toBe("");
});

it("stops local TTS on mute or live capture and prevents microphone feedback", () => {
  const synth = synthesis([arabic]);
  const p = props();
  const {rerender} = render(<SadaAssistant {...p}/>);
  fireEvent.click(screen.getByText("هل الصوت مزيف؟"));
  expect(synth.speak.mock.calls[0][0].voice).toBe(arabic);
  expect(p.onBusy).toHaveBeenLastCalledWith(true);
  expect((screen.getByText("سؤال صوتي") as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByText("كتم الصوت"));
  expect(synth.cancel).toHaveBeenCalledOnce();
  expect(p.onBusy).toHaveBeenLastCalledWith(false);
  fireEvent.click(screen.getByText("أعمل إيه؟"));
  expect(synth.speak).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByText("تشغيل الصوت"));
  fireEvent.click(screen.getByRole("button", {name:"ما نتيجة التحليل؟"}));
  rerender(<SadaAssistant {...p} blocked/>);
  expect(synth.cancel).toHaveBeenCalledTimes(2);
  fireEvent.click(screen.getByRole("button", {name:"ما نتيجة التحليل؟"}));
  expect(synth.speak).toHaveBeenCalledTimes(2);
  expect((screen.getByText("سؤال صوتي") as HTMLButtonElement).disabled).toBe(true);
});

function recording() {
  const track = {stop:vi.fn()};
  const stream = {getTracks:()=>[track]};
  const getUserMedia = vi.fn().mockResolvedValue(stream);
  Object.defineProperty(navigator,"mediaDevices",{configurable:true,value:{getUserMedia}});
  vi.stubGlobal("OfflineAudioContext",class {decodeAudioData=async()=>pcm(.3)});
  vi.stubGlobal("MediaRecorder",class {
    constructor(public stream:MediaStream){}
    state="inactive"; mimeType="audio/webm";
    ondataavailable?: (event:{data:Blob})=>void;
    onstop?: ()=>void;
    start(){this.state="recording";}
    stop(){this.state="inactive";this.ondataavailable?.({data:new Blob(["fixture"])});this.onstop?.();}
  });
  return {track, getUserMedia, stream};
}

it("asks for the mic only on click and releases it before handing off real question bytes",async () => {
  const {track,getUserMedia}=recording();
  const p=props();
  p.askVoice.mockImplementation(async (audio:Blob)=>{
    expect(track.stop).toHaveBeenCalled();
    expect(audio.type).toBe("audio/wav");
    return "هل الصوت مزيف؟";
  });
  render(<SadaAssistant {...p}/>);
  expect(getUserMedia).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("سؤال صوتي"));
  fireEvent.click(await screen.findByText("إنهاء وإرسال"));
  await waitFor(()=>expect(screen.getByRole("log").textContent).toContain("كاشف الصوت"));
  expect(p.askVoice).toHaveBeenCalledOnce();
  expect(p.onBusy).toHaveBeenLastCalledWith(false);
});

it("cancels pending permission and drops the stream if access is granted late", async () => {
  const {track,stream,getUserMedia}=recording();
  let grant!: (s:typeof stream)=>void;
  getUserMedia.mockImplementation(()=>new Promise(resolve=>{grant=resolve;}));
  const p=props();
  render(<SadaAssistant {...p}/>);
  fireEvent.click(screen.getByText("سؤال صوتي"));
  fireEvent.click(screen.getByText("إلغاء"));
  await act(async()=>grant(stream));
  expect(track.stop).toHaveBeenCalled();
  expect(p.askVoice).not.toHaveBeenCalled();
});

it("keeps empty speech out of the conversation", async () => {
  recording();
  const p=props();
  p.askVoice.mockResolvedValue(" ");
  render(<SadaAssistant {...p}/>);
  fireEvent.click(screen.getByText("سؤال صوتي"));
  fireEvent.click(await screen.findByText("إنهاء وإرسال"));
  expect((await screen.findByRole("alert")).textContent).toContain("تفريغ");
  expect(screen.getByRole("log").textContent).toBe("");
  expect(p.onBusy).toHaveBeenLastCalledWith(false);
});

it("explains only observed disagreement",()=>{
  expect(assistantReply("ما نتيجة التحليل؟",signals).text).not.toContain("المصنف التجريبي");
  expect(assistantReply("ما نتيجة التحليل؟",{...signals,comparison:"not_scam"}).text)
    .toContain("المصنف التجريبي مختلف");
});

it("offers generation only when installed and keeps the grounded answer on failure",async()=>{
  const request=vi.fn().mockResolvedValue({ok:false});
  vi.stubGlobal("fetch",request);
  const result=render(<SadaAssistant {...props()}/>);
  expect(screen.queryByRole("checkbox")).toBeNull();
  result.rerender(<SadaAssistant {...props()} generative/>);
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.click(screen.getByRole("button",{name:"ما نتيجة التحليل؟"}));
  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(screen.getByText(/رصد مصنف النص/)).toBeTruthy();
  const body=JSON.parse(request.mock.calls[0][1].body);
  expect(body).toEqual({question:"ما نتيجة التحليل؟",history:[],topic:"summary",observed:true});
  expect(JSON.stringify(body)).not.toContain(signals.transcript);
});
