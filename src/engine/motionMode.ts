export type MotionMode = 'adaptive' | 'auto' | 'filmi' | 'isolation' | 'urban' | 'mine' | 'cloud';
export type MotionOptions = { learnedSteps: number; ai?: boolean };
export type VideoReport = { videoSteps: number; totalSteps: number; learned: number; learnedSteps: number; armsOnly?: number; partly?: number; repeated?: number; dancers?: number; dancer?: string };

/** A step can be visible in the preview without enough clear frames to remix. */
export function videoSummary(reports: VideoReport[]): string {
  let tracked = 0, total = 0, complete = 0;
  for (const report of reports) {
    tracked += report.videoSteps;
    total += report.totalSteps;
    complete += report.learned;
  }
  // Each response includes the whole library. Reimporting a recording can replace a group.
  const library = reports.at(-1)?.learnedSteps ?? 0;
  const source = reports.length > 1 ? ` across ${reports.length} videos` : '';
  const only = reports.length === 1 ? reports[0] : undefined;
  return (only?.dancers === 2 ? 'Two dancers found. Choose who to learn beside the steps. ' : '') +
    `Copied ${tracked} of ${total} steps${source}${only?.dancers === 2 && only.dancer ? ` for “${only.dancer}”` : ''}.` +
    (only?.armsOnly ? ` In ${only.armsOnly} of them the camera showed only the arms.` : '') +
    (only?.partly ? ` ${only.partly} more come from short shots, repeated on the beat.` : '') +
    (only?.repeated ? ` ${only.repeated} more repeat steps from this song, where the camera looked away.` : tracked + (only?.partly ?? 0) < total ? ' Studio filled the gaps.' : '') +
    (only ? '' : ` ${complete} complete 8-count${complete === 1 ? '' : 's'} in this import, ${library} in the library.` +
    (library < 2 ? ' Remix needs at least 2.' : ' To mix them, open Show new steps and choose Remix my video steps.'));
}

export const MODES: { id: MotionMode; label: string; hint: string }[] = [
  { id: 'adaptive', label: 'Music driven', hint: 'Written gestures and footwork matched to mood and rhythm' },
  { id: 'auto', label: 'AI dance', hint: 'New movement from the model trained for Studio' },
  { id: 'filmi', label: 'AI filmi ensemble', hint: 'Open arms and big film-song shapes' },
  { id: 'isolation', label: 'AI isolation groove', hint: 'Popping, waves and body isolations' },
  { id: 'urban', label: 'AI urban fusion', hint: 'Jazz lines with hip-hop hits' },
  { id: 'mine', label: 'Remix my video steps', hint: 'New combinations of steps learned from your dance videos' },
  { id: 'cloud', label: 'My own AI', hint: 'Your AI account or local model chooses the steps. Studio builds the motion' },
];

/** Why a mode cannot run now, or null when it can. */
export function modeBlocked(mode: MotionMode, options: MotionOptions, manual = false): string | null {
  if (mode === 'adaptive') return null;
  if (manual) return 'attach matching audio first';
  if (mode === 'cloud') return options.ai ? null : 'connect it';
  if (mode === 'mine') return options.learnedSteps < 2 ? 'needs 2 full 8-counts from video' : null;
  return null;
}

export const requestStyle = (mode: MotionMode) => mode === 'adaptive' ? { style: 'adaptive' } :
  mode === 'cloud' ? { style: 'adaptive', flavour: 'cloud' } :
  { style: 'neural', flavour: mode === 'auto' ? undefined : mode };
