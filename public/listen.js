// Passes the sound of the shared tab to the page, stamped with the audio clock. See src/engine/watch.ts.
registerProcessor('listen', class extends AudioWorkletProcessor {
  block = new Float32Array(4096);
  size = 0;
  process([input]) {
    if (!input[0]) return true;
    if (!this.size) this.start = currentTime;
    for (let i = 0; i < input[0].length; i++) {
      let sum = 0;
      for (const channel of input) sum += channel[i];
      this.block[this.size++] = sum / input.length;
    }
    if (this.size === this.block.length) {
      this.port.postMessage({ start: this.start, block: this.block });
      this.size = 0;
    }
    return true;
  }
});
