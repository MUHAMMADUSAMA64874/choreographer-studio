// Summaries show at most one decimal; beat editing keeps two decimals.
export function formatBpm(bpm: number) {
  return Number(bpm.toFixed(1));
}

// Hide upload suffixes such as " - 8K 4K Music Video ..." in displayed song names.
export function formatTitle(title: string) {
  return title.replace(/\s+[-|]\s+\d+K\b.*$/i, '').trim() || title.trim();
}

// Older cached dances carry the pre-rename genre label; display the neutral one.
const GENRE_LABELS: Record<string, string> = { Bollywood: 'South Asian Pop' };
export function formatGenre(genre: string) {
  return GENRE_LABELS[genre] ?? genre;
}

// Round to the field precision, then clamp; null for empty/invalid input.
export function boundedTiming(next: number, min: number, max: number, precision: number): number | null {
  if (!Number.isFinite(next)) return null;
  return Math.max(min, Math.min(max, Number(next.toFixed(precision))));
}
