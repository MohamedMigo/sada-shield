import Link from "next/link";
import { AudioLines, Fingerprint, ScanText } from "lucide-react";

export const metadata = { title: "Models and evidence" };

export default function ModelsPage() {
  return <>
    <div className="page-heading"><div><h1>Models &amp; evidence</h1>
      <p>Historical research measurements from Kaggle and local CPU checks. Live results show the model that actually ran.</p></div></div>
    <div className="model-panels">
      <section className="panel">
        <h2><ScanText/> Fraud language</h2>
        <p>The <a href="https://doi.org/10.17632/p384bgyzz3.5">ASLC-448 v5</a> benchmark comprises 448 simulated Arabic calls. We used 267 for training, 90 for validation and 91 for historical testing.</p>
        <div className="table-wrap" tabIndex={0}><table><thead><tr><th>Classifier</th><th>Macro F1</th><th>Correct</th><th>Mean latency</th></tr></thead>
          <tbody><tr><td>TF-IDF + logistic regression <small>Default · CPU</small></td><td>1.000</td><td>91 / 91</td><td>0.782 ms</td></tr>
          <tr><td>CAMeLBERT-DA <small>Experimental · GPU</small></td><td>1.000</td><td>91 / 91</td><td>13.053 ms</td></tr></tbody></table></div>
        <p>Both models matched all 45 non-scam and 46 scam labels. They ran on different hardware. This result gives no evidence of an advantage for the transformer or accuracy on real calls.</p>
        <p>The labels can include descriptions of fraud. Check whether a speaker is making a request, discussing a past incident or warning someone.</p>
        <Link href="/text" className="text-link">Analyze a transcript</Link>
      </section>
      <section className="panel">
        <h2><AudioLines/> Arabic transcription</h2>
        <p>On three <a href="https://huggingface.co/datasets/google/fleurs">Google FLEURS</a> Arabic clips with 69 reference words, Whisper Small made 20 word errors (28.99% WER). Base made 25 (36.23% WER).</p>
        <p>These 38.34 seconds of read speech leave conversational Egyptian Arabic, phone noise and code-switching untested. Review names, negations and amounts carefully.</p>
        <p><strong>Advanced Demo</strong> · Whisper Small<br/><strong>Live Local</strong> · Whisper Tiny</p>
      </section>
      <section className="panel">
        <h2><Fingerprint/> Voice authenticity</h2>
        <p><a href="https://huggingface.co/ArabicSpeech/ArA-DF-Baseline">ArA-DF</a> separated three human FLEURS clips and three synthetic ASLC clips in one feasibility run. The sources differ and only one synthesis source was tested.</p>
        <p>Upload analysis examines up to the first 4.04 seconds. Live microphone analysis checks multiple complete speech windows. A bona fide classification cannot establish identity or rule out fraud.</p>
        <p><strong>Advanced Demo</strong> · ArA-DF, provisional<br/><strong>Live Local</strong> · AASIST-L</p>
      </section>
      <section className="panel measured">
        <h2>Advanced Demo · One saved recording</h2>
        <p>The demonstration uses 8.16 seconds of public FLEURS Arabic read speech. Its text has no fraud annotation. Only the unchanged recording and exact Whisper transcript can reproduce these saved results.</p>
        <div className="model-readings">
          <div><small>Whisper Small</small><strong>0.922 s</strong><p>Arabic transcription</p></div>
          <div><small>ArA-DF</small><strong>1.206 s</strong><p>Bona fide · first 4.0375 s</p></div>
          <div><small>CAMeLBERT-DA</small><strong>8.148 s</strong><p>Non-scam · experimental</p></div>
        </div>
        <p>The live TF-IDF baseline flagged scam language (score 0.5829290). CAMeLBERT returned non-scam because its score of 0.9593603 fell below the frozen threshold of 0.9995236. These scores are uncalibrated. These timings are individual Kaggle observations. They include different processing steps and cannot establish typical latency or real-world accuracy.</p>
        <Link className="text-link" href="/audio">Open audio analysis</Link>
      </section>
      <section className="panel">
        <h2><AudioLines/> Live microphone · CPU diagnostic</h2>
        <p>Whisper Tiny made 19 word errors across 30 reference words on one 14.16-second Arabic FLEURS recording. With added noise at 12 dB SNR, errors rose to 24 and the final fraud label changed.</p>
        <p>AASIST-L flagged all three full windows of the clean human recording as spoof in this file-based run. On separate authored text probes, TF-IDF flagged two ordinary exchanges and two warnings. Results need human review.</p>
        <Link className="text-link" href="/live">Open live analysis</Link>
      </section>
      <section className="panel">
        <h2>Voice v2 research · Training blocked</h2>
        <p>Of 192 screened recordings, 158 remained in technically clean pairs. One human training speaker, a sampling-rate shortcut and zero full-window validation or test pairs prevent a defensible independent experiment. No recordings were admitted. The custom XLS-R head is inactive.</p>
      </section>
    </div>
  </>;
}
