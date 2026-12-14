class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.pcm = new Float32Array(2560);
    this.playback = new Float32Array(2560);
    this.offset = 0;
    this.phase = 0;
    this.sum = 0;
    this.reference = 0;
    this.count = 0;
  }
  process(inputs, outputs) {
    const samples = inputs[0][0];
    const speaker = inputs[1]?.[0];
    const output = outputs[0][0];
    if (speaker) output.set(speaker);
    else output.fill(0);
    for (let i = 0; i < output.length; i++) {
      this.sum += samples?.[i] ?? 0;
      this.reference += output[i];
      this.count++;
      this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      this.pcm[this.offset] = this.sum / this.count;
      this.playback[this.offset++] = this.reference / this.count;
      this.sum = 0;
      this.reference = 0;
      this.count = 0;
      if (this.offset === this.pcm.length) {
        const { pcm, playback } = this;
        if (inputs.length === 1) this.port.postMessage(pcm, [pcm.buffer]);
        else this.port.postMessage({ pcm, playback }, [pcm.buffer, playback.buffer]);
        this.pcm = new Float32Array(2560);
        this.playback = new Float32Array(2560);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('capture', Capture);
