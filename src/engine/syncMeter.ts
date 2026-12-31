// Dev-only opt-in. Measure the robot's rendered pelvis, independent of the count lights.
type Frame = { t: number; y: number };

function dip(frames: Frame[], beat: number, duration: number) {
  if (frames.length < 3 || frames.some((s, i) => i && s.t - frames[i - 1].t > 0.065)) return null;
  const low = frames.reduce((a, b) => a.y <= b.y ? a : b);
  // Require a real descent and recovery of at least 2 mm, except at track edges.
  const before = beat < 0.05 || frames.some(s => s.t < low.t && s.y - low.y >= 0.002);
  const after = duration - beat < 0.05 || frames.some(s => s.t > low.t && s.y - low.y >= 0.002);
  if (!before || !after || !frames.some(s => Math.abs(s.t - beat) <= 0.04)) return null;
  return (low.t - beat) * 1000;
}

export function createSyncMeter(beats: number[], duration: number) {
  const windows = beats.map((t, i) => Math.min(0.16, 0.37 * Math.min(
    (beats[i + 1] ?? Infinity) - t, t - (beats[i - 1] ?? -Infinity))));
  const frames: Frame[] = [];
  const results = new Map<number, number | null>();
  let previous = -1, wall = 0, elapsed = 0, intervals = 0, gap = 0, index = 0;

  function report() {
    const errors: number[] = [], exceptions: string[] = [];
    for (const [i, ms] of results) {
      if (ms !== null) errors.push(Math.abs(ms));
      if (ms === null || Math.abs(ms) > 50)
        exceptions.push(`#${i + 1} ${ms === null ? '?' : (ms > 0 ? '+' : '') + ms.toFixed(0)}`);
    }
    errors.sort((a, b) => a - b);
    const n = errors.length;
    const median = n ? ((errors[(n - 1) >> 1] + errors[n >> 1]) / 2).toFixed(1) : '–';
    const fps = elapsed ? (intervals * 1000 / elapsed).toFixed(1) : '–';
    return [
      `Robot · ${previous.toFixed(2)} s  |  ${fps} fps`,
      `${results.size} / ${beats.length} beats checked`,
      `${results.size - exceptions.length} within 50 ms`,
      `${results.size - n} unclear · ${exceptions.length - (results.size - n)} late/early`,
      `Median ${median} ms  |  Max ${errors.at(-1)?.toFixed(1) ?? '–'} ms`,
      `Frame gap ${(gap * 1000).toFixed(1)} ms`,
      'Exceptions ' + (exceptions.slice(-8).join(', ') || 'none'),
    ].join('\n');
  }

  return (t: number, y: number, now: number) => {
    if (t === previous) return;
    // The transport rewinds immediately on end. Keep its report until replay.
    const ended = t === 0 && previous >= duration - 0.15;
    const delta = t - previous;
    if (previous < 0 || (!ended && (delta < 0 || delta > 0.25))) {
      frames.length = 0;
      if (t < 0.1) {
        results.clear();
        elapsed = intervals = gap = 0;
      }
      index = 0;
      while (index < beats.length && beats[index] < t - 0.04) index++;
    } else if (!ended) {
      gap = Math.max(gap, delta);
      if (now - wall < 250) { elapsed += now - wall; intervals++; }
    }
    wall = now;
    previous = ended ? duration : t;
    if (!ended && index < beats.length && Math.abs(t - beats[index]) <= windows[index]) frames.push({ t, y });
    if (ended || (index < beats.length && t >= beats[index] + windows[index])) {
      if (index < beats.length) results.set(index, dip(frames, beats[index], duration));
      frames.length = 0;
      index++;
      const summary = report();
      if (ended) previous = -1;
      return summary;
    }
  };
}
