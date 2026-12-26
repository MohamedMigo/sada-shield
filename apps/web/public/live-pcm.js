// Send native-rate mono samples. The browser downmixes only the selected track.
// No channel is routed to playback. An empty input bus is a missing packet,
// different from a valid block of zeros.
class SadaPCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(Math.round(sampleRate/20));
    this.n = 0;
    this.stopped = false;
    this.port.onmessage = ({data}) => {
      if (this.stopped || data !== "flush") return;
      this.stopped = true;
      if (this.n) this.port.postMessage(this.buf.slice(0,this.n));
      this.port.postMessage(null);
    };
  }
  process(inputs) {
    if (this.stopped) return false;
    const channel = inputs[0]?.[0];
    if (channel) for (let i=0;i<channel.length;i++) {
      this.buf[this.n++] = channel[i];
      if (this.n === this.buf.length) {
        this.port.postMessage(this.buf);
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("sada-pcm",SadaPCM);
