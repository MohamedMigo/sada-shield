"use client";

import { Pause, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";

function clock(seconds: number) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

// Each column is a measured peak across all channels of the decoded recording.
export function peaks(buffer: AudioBuffer, count = 144) {
  const bars = new Float32Array(count);
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const samples = buffer.getChannelData(channel);
    for (let i = 0; i < samples.length; i++) {
      const index = Math.floor(i * count / samples.length);
      bars[index] = Math.max(bars[index], Math.abs(samples[i]));
    }
  }
  const max = Math.max(.001, ...bars);
  return Array.from(bars, value => value / max);
}

export function Waveform({ file, url }: { file: File; url: string }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [duration, setDuration] = useState(0);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [bars, setBars] = useState<number[]>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (!duration || duration > 300) return;
    let active = true;
    async function read() {
      const decoder = new OfflineAudioContext(1, 1, 16000);
      const data = await decoder.decodeAudioData(await file.arrayBuffer());
      if (active) setBars(peaks(data));
    }
    read().catch(() => { if (active) setBars([]); });
    return () => { active = false; };
  }, [file, duration]);
  return <div className="audio-player">
    <audio ref={audio} aria-label="Recording playback" preload="metadata" src={url}
      onLoadedMetadata={event => {
        const length = event.currentTarget.duration;
        if (Number.isFinite(length) && length > 0) setDuration(length);
      }}
      onError={() => setError("Browser playback unavailable. Check the recording format.")}
      onTimeUpdate={event => setPosition(event.currentTarget.currentTime)}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
    <div className="row"><strong>{file.name}</strong><small>{clock(position)} / {clock(duration)}</small></div>
    <div className="wave">
      <button className="play" type="button" aria-label={playing ? "Pause recording" : "Play recording"}
        disabled={!duration} onClick={() => {
          if (playing) audio.current?.pause();
          else audio.current?.play().catch(() => setError("Cannot play this recording."));
        }}>
        {playing ? <Pause size={19}/> : <Play size={19}/>}
      </button>
      <div className="scrub">
        {!!bars?.length && <svg viewBox="0 0 576 64" preserveAspectRatio="none" role="img" aria-label="Decoded audio waveform">
          {bars.map((v,i) => <rect x={i*4} y={31-v*30} width={2.65} height={2+v*60} rx={1.3} key={i}
            fill={i < (position/duration)*bars.length ? "var(--aqua)" : "var(--wave)"}/>)}
        </svg>}
        <input type="range" aria-label="Seek recording" aria-valuetext={clock(position)} min="0"
          max={duration} step=".01" value={position} disabled={!duration}
          onChange={e => { if (audio.current) audio.current.currentTime = Number(e.target.value); }} />
      </div>
    </div>
    {duration > 300 && <p role="alert">Choose a recording of five minutes or less.</p>}
    {bars?.length === 0 && <p>Waveform unavailable in this browser.</p>}
    {error && <p role="alert">{error}</p>}
  </div>;
}
