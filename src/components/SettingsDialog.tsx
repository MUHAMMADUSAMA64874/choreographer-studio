import { useEffect, useRef, useState } from 'react';
import { Download, FileJson, X } from 'lucide-react';
import type { AudioAnalysis, ChoreoV1 } from '../types/choreo';
import { deleteSong as forgetSong, listSongs, stepsToShare } from '../engine/studio';
import { previewGrid } from '../engine/beatClock';
import { formatBpm, formatTitle } from '../engine/format';

interface Props {
  open: boolean;
  analysis: AudioAnalysis | null;
  bpm: number;
  offset: number;
  dance: ChoreoV1;
  busy: string;
  error: string;
  onImportChoreoFile: (file: File) => void;
  onLoadSong: (songId: string, youtubeId?: string) => void;
  onClose: () => void;
}

interface SongSummary {
  songId: string;
  title: string;
  bpm: number;
  sizeBytes?: number;
  youtubeId?: string;
  hasDance: boolean;
}

const secondary = 'inline-flex items-center justify-center gap-1.5 rounded-lg border border-white/15 bg-white/5 px-3 py-2 text-sm font-medium text-slate-100 hover:bg-white/10 disabled:opacity-50';

export function SettingsDialog({open, analysis, bpm, offset, dance, busy, error, onImportChoreoFile, onLoadSong, onClose}: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const upload = useRef<HTMLInputElement>(null);
  const [songs, setSongs] = useState<SongSummary[] | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [libraryError, setLibraryError] = useState('');
  useEffect(() => {
    if (!open) {
      setConfirmDelete(null);
      setLibraryError('');
      setSongs(null);
      return;
    }
    let live = true;
    listSongs()
      .then(found => { if (live) setSongs(found); })
      .catch(() => { if (live) setLibraryError('Could not load your saved songs. Reopen this dialog to try again.'); });
    return () => { live = false; };
  }, [open]);

  async function deleteSong(song: SongSummary, button: HTMLButtonElement) {
    if (deleting) return;
    setConfirmDelete(null);
    setDeleting(song.songId);
    setLibraryError('');
    try {
      await forgetSong(song.songId);
      if (document.activeElement === button) heading.current?.focus();
      setSongs(prev => prev?.filter(s => s.songId !== song.songId) ?? prev);
    } catch {
      if (ref.current?.open) setLibraryError(`Could not delete “${song.title}”. Reopen this dialog to check your saved songs.`);
    } finally {
      setDeleting(null);
    }
  }
  useEffect(() => {
    const dialog = ref.current;
    if (open && dialog && !dialog.open) {
      dialog.showModal();
      heading.current?.focus();
    }
    if (!open && dialog?.open) dialog.close();
  }, [open]);
  const grid = analysis && previewGrid(analysis, analysis.durationSec, bpm, offset);

  function save(name: string, data: unknown) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
    link.download = name + '.json';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 4000);
  }

  const saveDance = () => save(dance.meta.title.replace(/[^\p{L}\p{N} _-]+/gu, '').trim().slice(0, 60) || 'dance', dance);
  async function shareSteps() {
    const steps = await stepsToShare().catch(() => []);
    if (steps.length) save('my dance steps', { format: 'choreographer-steps-1', steps });
    else setLibraryError('There are no steps of your own yet. Add a video file of your own dance first.');
  }

  return <dialog ref={ref} aria-labelledby="dance-dialog-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClose={event => { if (open && !event.currentTarget.open) onClose(); }}>
    <div className="max-h-[90dvh] overflow-y-auto p-5 text-sm sm:p-6">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 ref={heading} tabIndex={-1} className="text-xl font-bold text-white" id="dance-dialog-title">Songs and dance files</h2>
          <p className="mt-1 truncate text-sm text-slate-300" title={analysis?.title}>{analysis ? formatTitle(analysis.title) : 'Add a song to plan your dance.'}</p>
          {grid && <p className="text-sm text-slate-400">
            {formatBpm(bpm)} BPM, {grid.beats.length} beats, {analysis?.timingSource === 'manual' ? 'Manual timing' : analysis?.sections.length+' sections'}
          </p>}
        </div>
        <button className="-mt-2 -mr-2 grid size-11 shrink-0 place-items-center rounded-lg hover:bg-white/10" aria-label="Close settings" onClick={onClose}>
          <X size={19} />
        </button>
      </div>
      <div className="mt-4 space-y-5 text-sm leading-relaxed text-slate-300">
        {open && !songs && !libraryError && <p role="status">Loading saved songs…</p>}
        {libraryError && <p role="alert" className="rounded-lg bg-rose-500/10 p-2 text-rose-200">{libraryError}</p>}
        {songs && songs.length > 0 && <section className="songs">
          <h3 className="mb-1 text-base font-semibold text-white">Your songs</h3>
          <ul className="space-y-1.5">
            {songs.map(song => <li key={song.songId} className="flex items-center gap-2">
              <button type="button" className="min-w-0 flex-1 text-left hover:text-white disabled:opacity-50" disabled={!!busy}
                onClick={() => onLoadSong(song.songId, song.youtubeId)} title={song.title}>
                <span className="block truncate text-[15px] font-medium text-white">{formatTitle(song.title)}</span>
                <span className="font-mono-tech text-[13px] text-slate-400">
                  {formatBpm(song.bpm)} BPM, {song.sizeBytes ? Math.round(song.sizeBytes / 1048576) + ' MB' : 'YouTube'}{song.hasDance ? ', saved dance' : ''}
                </span>
              </button>
              {<button type="button" className={secondary} disabled={!!busy}
                aria-disabled={!!deleting || !!busy}
                onBlur={() => setConfirmDelete(null)}
                onKeyDown={e => { if (e.repeat && e.key === 'Enter') e.preventDefault(); }}
                onClick={e => {
                  if (deleting) return;
                  if (confirmDelete === song.songId) void deleteSong(song, e.currentTarget);
                  else setConfirmDelete(song.songId);
                }}>
                {deleting === song.songId ? 'Deleting…' : confirmDelete === song.songId ? 'Confirm delete' : 'Delete'}
                <span className="sr-only"> {song.title}</span>
              </button>}
            </li>)}
          </ul>
        </section>}
        <section className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <div className="max-w-sm flex-1 basis-48">
            <h3 className="mb-1 font-semibold text-white">Open a dance file</h3>
            <p>Load the same recording first. The dance is then saved with that song.</p>
          </div>
          <button className={secondary} onClick={() => upload.current?.click()} disabled={!!busy}>
            <FileJson size={15} /> Choose file
          </button>
          <input hidden type="file" accept=".json,application/json" ref={upload} onChange={e => {
            const file = e.currentTarget.files?.[0];
            if (file) onImportChoreoFile(file);
            e.currentTarget.value = '';
          }} />
        </section>
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-4">
          <span className="text-slate-400">Keep this routine, or send it to someone with the same recording.</span>
          <button className={secondary} disabled={!!busy} onClick={saveDance}><Download size={15} /> Save dance file</button>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <div className="max-w-sm flex-1 basis-48">
            <h3 className="mb-1 font-semibold text-white">Help the robot dance better</h3>
            <p>Save the steps learned from videos of your own dancing, then attach the file to <a className="underline" target="_blank" rel="noreferrer" href="https://github.com/MUHAMMADUSAMA64874/choreographer-studio/issues/new?template=dance_steps.md">a GitHub issue</a>. It holds joint positions only, no picture or sound. Steps copied from YouTube are left out.</p>
          </div>
          <button type="button" className={secondary} disabled={!!busy} onClick={() => void shareSteps()}><Download size={15} /> Save my steps</button>
        </div>
        <p className="border-t border-white/10 pt-4 text-slate-400">Songs, dances and learned steps stay in this browser. Clearing its site data removes them. <a className="underline hover:text-white" href="/NOTICE.txt" target="_blank">Licences and credits</a></p>
        {busy && <p role="status" className="text-cyan-200">{busy}</p>}
        {error && <p role="alert" className="rounded-lg bg-rose-500/10 p-2 text-rose-200">{error}</p>}
      </div>
    </div>
  </dialog>;
}
