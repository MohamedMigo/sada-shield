import { AudioLines, Fingerprint, ScanText } from "lucide-react";

export const modules = [
  {
    slug: "speech-recognition",
    name: "Speech recognition",
    kind: "Speech to text",
    description: "Transcribe Arabic speech into text for language analysis.",
    input: "Arabic speech audio",
    output: "Arabic transcript",
    directory: "speech_recognition",
    icon: AudioLines,
    color: "violet",
  },
  {
    slug: "fraud-nlp",
    name: "Fraud NLP",
    kind: "Language analysis",
    description: "Identify fraud indicators in Arabic transcripts and explain the language cues.",
    input: "Arabic transcript",
    output: "Language indicators with supporting text",
    directory: "fraud_nlp",
    icon: ScanText,
    color: "blue",
  },
  {
    slug: "audio-deepfake",
    name: "Audio deepfake",
    kind: "Audio forensics",
    description: "Examine acoustic evidence for signs of synthetic speech.",
    input: "Speech audio",
    output: "Synthetic speech assessment with acoustic evidence",
    directory: "audio_deepfake",
    icon: Fingerprint,
    color: "teal",
  },
] as const;
