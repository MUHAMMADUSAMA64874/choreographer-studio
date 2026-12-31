import { beatAt, indexAt } from './beatClock';

/**
 * Lightweight Web Audio API metronome click synthesizer for Beat Verification.
 */
class MetronomeEngine {
  private ctx: AudioContext | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  public unlock(): void { this.ensureContext(); }

  private pending = new Set<OscillatorNode>();

  public cancel() {
    for (const osc of this.pending) osc.stop();
    this.pending.clear();
  }

  public playClick(isDownbeat: boolean, delay = 0): void {
    const ctx = this.ensureContext();
    const now = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = isDownbeat ? 'triangle' : 'sine';
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 760, now);
    gain.gain.setValueAtTime(isDownbeat ? 0.22 : 0.12, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);
    osc.connect(gain);
    gain.connect(ctx.destination);
    this.pending.add(osc);
    osc.onended = () => { this.pending.delete(osc); osc.disconnect(); gain.disconnect(); };
    osc.start(now);
    osc.stop(now + 0.06);
  }
}

export const metronome = new MetronomeEngine();

// YouTube and silent rehearsals expose a position but no HTMLAudioElement.
// Read from the same clock as the dancer. A null position signals buffering.
export function followBeatGrid(
  grid: Parameters<typeof beatAt>[0],
  position: () => number | null,
  rate: () => number,
) {
  let previous: number | null = null;
  let next = 0;
  const schedule = () => {
    const t = position();
    if (t === null) {
      if (previous !== null) metronome.cancel();
      previous = null;
      return;
    }
    const speed = rate() || 1;
    if (previous === null || t < previous || t - previous > .35) {
      metronome.cancel();
      next = indexAt(grid.beats, t - .03 * speed) + 1;
    }
    previous = t;
    while (next < grid.beats.length) {
      const time = grid.beats[next];
      const delay = (time - t) / speed;
      if (delay > .075) break;
      if (delay > -.04) metronome.playClick(beatAt(grid, time).down, Math.max(0, delay));
      next++;
    }
  };
  schedule();
  const timer = setInterval(schedule, 20);
  return () => { clearInterval(timer); metronome.cancel(); };
}

// Tap timestamps are wall-clock milliseconds. Scale them back to song time.
export function tappedTiming(taps: readonly number[], rate: number, position?: number) {
  if (taps.length < 3) return null;
  const interval = (taps[taps.length - 1] - taps[0]) * rate / (taps.length - 1);
  if (!(interval > 0)) return null;
  const bpm = Math.max(40, Math.min(240, Math.round(120000 / interval) / 2));
  if (position === undefined) return { bpm, offset: undefined };
  const period = 60 / bpm;
  const phase = position % period;
  // A tap exactly on a beat can leave a floating-point remainder of one whole beat.
  return { bpm, offset: period - phase < .00005 ? 0 : Number(phase.toFixed(4)) };
}

// A small offline drum groove keeps the demo on the same media clock as uploads.
export function demoTrack(beats: number[], duration: number) {
  const sampleRate = 22050;
  const samples = Math.ceil(duration * sampleRate);
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const text = (at: number, s: string) => [...s].forEach((c,i) => view.setUint8(at+i,c.charCodeAt(0)));
  const word = (at: number, n: number) => view.setUint16(at,n,true);
  const dword = (at: number, n: number) => view.setUint32(at,n,true);
  text(0,'RIFF'); dword(4,buffer.byteLength - 8); text(8,'WAVEfmt '); dword(16,16);
  word(20,1); word(22,1); dword(24,sampleRate); dword(28,sampleRate*2);
  word(32,2); word(34,16); text(36,'data'); dword(40,samples*2);
  let noise = 17;
  const tau = Math.PI * 2;
  beats.forEach((start, beat) => {
    const end = beats[beat+1] ?? duration;
    const hz = [55, 65.41, 73.42, 49][Math.floor(beat/8)%4];
    for(let i = Math.round(start*sampleRate); i < Math.round(end*sampleRate); i++) {
      const t = i / sampleRate - start;
      const hat = t % ((end - start) / 2);
      noise = (noise * 16807) % 2147483647;
      const hiss = noise/1073741824 - 1;
      const kick = Math.sin(tau*(52*t + 2.8*(1-Math.exp(-40*t))))*Math.exp(-14*t);
      const snare = hiss*Math.exp(-22*t);
      const bass = Math.sin(tau*hz*t)*Math.exp(-6*t);
      const signal = (beat%2 ? .34*snare : .52*kick) + .12*hiss*Math.exp(-85*hat) + .2*bass;
      view.setInt16(44+i*2, Math.round(signal*24000), true);
    }
  });
  return new Blob([buffer], {type:'audio/wav'});
}
