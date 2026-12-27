import { PDFDocument, StandardFonts, rgb, type PDFPage } from "pdf-lib";
import { fraudLabel, voiceLabel, type RecordData } from "./records";

import { summary, stamp, type Snapshot } from "./live";

const ink = rgb(.07,.12,.24), blue = rgb(.20,.28,.80), muted = rgb(.29,.35,.46);

// Browser shaping handles connected Arabic letters and mixed-direction runs.
// Only these lines become images. English evidence and model IDs stay searchable.
export async function createPdf(r: RecordData, live?:Snapshot) {
  const pdf = await PDFDocument.create();
  pdf.setTitle("SADA Shield | Analysis report");
  pdf.setCreator("SADA Shield");
  const font = await pdf.embedFont(StandardFonts.Helvetica);
  const bold = await pdf.embedFont(StandardFonts.HelveticaBold);
  let page: PDFPage;
  let y = 0;

  function next() {
    page = pdf.addPage([595,842]);
    page.drawRectangle({ x:0,y:762,width:595,height:80,color:ink });
    page.drawRectangle({ x:0,y:759,width:595,height:3,color:blue });
    page.drawText("SADA  Shield", {x:40,y:796,size:19,font:bold,color:rgb(1,1,1)});
    page.drawText("ANALYSIS REPORT    /    " + (live ? "LIVE" : r.audio ? "AUDIO" : "TEXT"), {x:377,y:799,size:10,font:bold,color:rgb(.74,.81,1)});
    page.drawLine({start:{x:40,y:50},end:{x:555,y:50},color:rgb(.8,.82,.9)});
    page.drawText("Confidential   /   Research MVP   /   Human review required", {x:40,y:30,size:9,font,color:muted});
    page.drawText(String(pdf.getPageCount()), {x:540,y:30,size:10,font:bold,color:blue});
    y = 725;
  }
  function room(height: number) { if (y < 60+height) next(); }
  function line(text: string, heading = false) {
    const face = heading ? bold : font;
    const size = heading ? 14 : 10.5;
    room(heading ? 54 : 17);
    if (heading) y -= 10;
    let row = "";
    for (const word of text.replace(/[^\x20-\x7e]/g," ").split(" ")) {
      const candidate = row ? row+" "+word : word;
      if (face.widthOfTextAtSize(candidate,size)>510) {
        page.drawText(row, { x:40,y,font:face,size,color:ink });
        y -= 16; room(17); row = word;
      } else row = candidate;
    }
    page.drawText(row, {x:40,y,font:face,size,color:heading ? blue : ink});
    y -= heading ? 23 : 17;
  }

  async function arabic(input: string) {
    const canvas = document.createElement("canvas");
    canvas.width = 1545; canvas.height = 81;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable");
    ctx.direction = "rtl"; ctx.textAlign = "right"; ctx.font = "42px Arial, sans-serif";
    async function draw(value: string) {
      room(29);
      ctx!.fillStyle = "white"; ctx!.fillRect(0,0,1545,81);
      ctx!.fillStyle = "#111e3b"; ctx!.fillText(value,1540,55);
      const image = await pdf.embedPng(canvas.toDataURL("image/png"));
      page.drawImage(image, { x:40, y:y-10, width:515, height:27 });
      y -= 27;
    }
    for (const paragraph of input.split(/\r?\n/)) {
      let row = "";
      for (const word of paragraph.trim().split(/\s+/)) {
        if (!word) continue;
        if (row && ctx.measureText(row+" "+word).width>1534) { await draw(row); row = ""; }
        if (row) row += " ";
        for (const part of word.match(/.{1,35}/gu) ?? []) {
          if (ctx.measureText(row+part).width<=1534) row += part;
          else for (const char of part) {
            if (ctx.measureText(row+char).width>1534) { await draw(row); row = ""; }
            row += char;
          }
        }
      }
      if (row) await draw(row);
    }
  }

  next();
  const {audio:a, fraud:f, comparison:c} = r;
  line("Report ID   "+r.id+"     /     "+r.date);
  const advisory = live ? summary(live).latest?.advisory : r.advisory;
  if (advisory) {
    const {reading,lexical}=advisory;
    line("Overall assessment / "+advisory.status,true);
    line(reading.category.replaceAll("_"," ")+" / Heuristic NLP / "+advisory.policy);
    line(advisory.reason+" "+advisory.action);
    await arabic(advisory.reason_ar+" "+advisory.action_ar);
    line("Classifier agreement: "+advisory.agreement+". Scores are uncalibrated and never averaged.");
    if(lexical){
      line(lexical.known+" of "+lexical.tokens+" tokens known. "+(lexical.weak?"Weak lexical evidence. ":"")+
        (lexical.label && lexical.baseline_s!=null?"TF-IDF cutoff 0.5 / "+(lexical.baseline_s*1000).toFixed(2)+" ms":"Baseline abstained."));
      if(lexical.generic_support.length){line("General vocabulary");await arabic(lexical.generic_support.join("، "));}
    }
    const rules = new Set(reading.spans.map(s=>s.rule));
    for(const rule of rules) {
      line(rule);
      await arabic([...new Set(reading.spans.filter(s=>s.rule===rule).map(s=>s.text))].join("، "));
    }
  }
  if (live) {
    if (!live.final) throw new Error("Only final sessions can be exported.");
    const {latest,spoof,bonaFide,scored}=summary(live);
    const f=latest?.fraud, c=latest?.comparison;
    line("Live microphone   /   Local inference   /   Final session summary",true);
    line((live.samples/16000).toFixed(3)+" s analyzed. Times exclude pauses. Audio is omitted.");
    line("Fraud risk   /   "+(f?.label??"No decision"),true);
    if(f)line(f.model_id+"   /   Uncalibrated score "+f.scam_probability.toFixed(7));
    if(c)line("Experimental "+c.execution+" "+c.model+"   "+c.revision+"   "+c.label+"   score "+c.score+"   cutoff "+c.threshold);
    for(const t of live.utterances??[]){
      line(stamp(t.start_s)+" - "+stamp(t.end_s)+" / ASR "+t.activity+" / TF-IDF "+(t.fraud?.label??"unscored")+" / CAMeLBERT "+(t.comparison?.label??"unscored"));
      if(t.context){
        line("Context rule "+t.context.rule+" / "+t.context.category);
        if(t.context.cues.length)await arabic(t.context.cues.join(" · "));
      }
      for(const note of t.notes??[])line(note);
    }
    line("Voice authenticity   /   "+scored+" of "+live.windows.length+" windows scored",true);
    line(scored<2?"Insufficient voice evidence":spoof && bonaFide?"Uncertain / conflicting voice labels":"Consistent window labels only. Identity unverified.");
    line("Bona fide "+bonaFide+"   /   Spoof "+spoof+"   /   No whole-call verdict");
    for(const m of [live.windows.find(w=>w.voice)?.voice,(live.utterances?.length?live.utterances:live.windows).find(w=>w.asr)?.asr]){
      if(m)line(m.model+"   /   "+m.revision);
    }
    line("ASR can split words. Fraud decisions use accumulated text and simulated training labels. A non-scam label cannot establish safety. AASIST-L can flag human speech as spoof. Voice decisions cannot establish identity or intent.");
    line("Final Arabic transcript",true);
    if(live.transcript)await arabic(live.transcript);
    else line("No transcript available.");
    line("Evidence timeline",true);
    for(const w of live.windows){
      line(stamp(w.start_s)+" - "+stamp(w.end_s)+"   /   "+w.activity+"   /   "+w.processing_s.toFixed(3)+" s processing"+(live.utterances?.length?"":"   /   Context "+(w.fraud?.label??"unscored"))+"   /   Voice "+(w.voice?.label??"unscored"));
      for(const note of w.notes??[])line(note);
    }
    return new Blob([new Uint8Array(await pdf.save())],{type:"application/pdf"});
  }
  if (a) {
    if (a.profile === "advanced_demo") line("Advanced Demo   /   Saved Kaggle inference   /   Local TF-IDF baseline");
    if (a.profile === "live_local") line("Live Local   /   On-device inference");
    if (a.profile === "advanced_demo") line("Google FLEURS ar_eg   /   CC BY 4.0   /   Read speech without a fraud label");
    line("Recording SHA-256   "+a.audio_sha256);
    line("Recording   "+a.duration_s.toFixed(2)+" s     /     Transcript revision "+a.transcript_revision+"     /     "+(a.transcript_source || "Unavailable"));
  }
  line("Fraud risk   /   "+fraudLabel(r),true);
  if (f) {
    line("TF-IDF + logistic regression     /     "+f.model_id);
    line("Uncalibrated scam score   "+f.scam_probability.toFixed(7));
    if (f.supporting_terms.length) { line("Terms supporting this classification"); await arabic(f.supporting_terms.join("   ·   ")); }
  } else line(a?.fraud?.detail || "No verified text result.");
  if (c) {
    if (f && f.label !== c.label) line("Classifiers disagree. Review the context before interpreting this result.");
    if (c.execution === "local_cache") line("Classifier source   Cached exact-text local inference. Time is the original inference duration.");
    if (c.execution === "kaggle_batch") line("Classifier source   Saved Kaggle inference");
    line("Experimental comparison   /   "+(c.label === "scam" ? "Scam" : "Non-scam"),true);
    line(c.model+"     /     "+c.processing_s.toFixed(3)+" s");
    line("Checkpoint   "+c.revision);
    line("Text SHA-256   "+c.text_sha256);
    line("Score   "+c.score+"     /     Frozen validation threshold   "+c.threshold);
  }
  if (a?.profile === "advanced_demo" && !c) line("CAMeLBERT comparison unavailable for this transcript.");
  line("Voice authenticity   /   "+voiceLabel(r),true);
  const v = a?.authenticity?.result;
  if (v) {
    if (v.execution === "kaggle_batch") line("Detector source   Saved Kaggle inference");
    line(v.model+"     /     "+v.processing_s.toFixed(3)+" s");
    line("Revision   "+v.revision);
    line("Initial "+v.observed_s.toFixed(4)+" s only. Raw logits   bona fide "+v.bonafide_logit.toFixed(4)+"   spoof "+v.spoof_logit.toFixed(4));
  } else line(a?.authenticity?.detail || (a ? "No verified voice result." : "Text-only submission. No audio was analyzed."));
  line("Interpretation limits",true);
  line("The language baseline learned from simulated calls. Errors in transcription can affect results. A warning or a report of fraud can resemble an attempt. Voice scores cannot establish identity or intent. A non-scam decision cannot establish safety.");
  if (c) line("CAMeLBERT uses historical simulated labels. Its score is uncalibrated and uses its own decision threshold.");
  line("Submitted transcript",true);
  if (a?.asr?.result) {
    if (a.asr.result.execution === "kaggle_batch") line("ASR source   Saved Kaggle inference");
    line(a.asr?.result.model+"     /     "+a.asr?.result.processing_s.toFixed(3)+" s");
    line("Revision   "+a.asr?.result.revision);
  } else if (a) line(a.asr?.detail || "Machine transcription unavailable.");
  if (r.text) await arabic(r.text);
  else line("Transcript unavailable.");
  return new Blob([new Uint8Array(await pdf.save())],{type:"application/pdf"});
}
