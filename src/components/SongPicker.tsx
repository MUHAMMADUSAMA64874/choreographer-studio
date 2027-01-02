import { useEffect, useId, useRef, useState } from 'react';
import { ArrowRight, AudioLines, Check, Clapperboard, ExternalLink, FileMusic, LockKeyhole, Paperclip, RotateCw, Upload, X } from 'lucide-react';
import { parseVideoDuration, parseYouTubeId } from '../engine/youtube';
import { videoFileError } from '../engine/videoPose';
import { canWatch } from '../engine/watch';
import './SongPicker.css';

export type VideoChoice = { id: string; title: string; bpm: number; offset: number };
export type FailedVideo = { choice: VideoChoice; message: string; file?: File; duration?: number };

interface Props {
  open: boolean;
  onClose: () => void;
  onFile: (file: File) => void;
  onLearn?: (files: File[]) => void;
  onVideo: (video: VideoChoice, file?: File) => void;
  onCopy: (video: VideoChoice) => void;
  onExternal: (video: VideoChoice, duration: number) => void;
  failedVideo?: FailedVideo | null;
}

const songs = [
  { id: 'qFkNATtc3mc', title: 'Ghungroo', bpm: 118 },
  { id: '4WRJHbL4dAk', title: 'Kala Chashma', bpm: 106 },
  { id: 'udra3Mfw2oo', title: 'London Thumakda', bpm: 140, separate: 214 },
];

const watchUrl = (id: string) => 'https://www.youtube.com/watch?v=' + id;

const formats = ['.mp3', '.wav', '.ogg', '.m4a', '.flac', '.aac', '.webm'];

// Pure picker validation, kept separate so it can be tested without the DOM.
export function audioFileError(file: { name: string; size: number }): string | null {
  if (!formats.some(ext => file.name.toLowerCase().endsWith(ext))) {
    return 'Choose an MP3, WAV, OGG, M4A, FLAC, AAC or WebM file.';
  }
  if (!file.size) return 'This file is empty. Choose another recording.';
  if (file.size > 80 * 1024 * 1024) return 'Choose an audio file up to 80 MB.';
  return null;
}

interface AudioProps {
  onFile: (file: File) => void;
  file?: File;
  onRemove?: () => void;
  compactLabel?: string;
}

export function AudioPicker({ onFile, file, onRemove, compactLabel }: AudioProps) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const errorId = useId();

  function select(files: FileList) {
    const file = files[0];
    if (!file) return;
    if (files.length > 1) return setError('Choose one audio file at a time.');
    const problem = audioFileError(file);
    if (problem) return setError(problem);
    setError('');
    onFile(file);
  }

  return <>
    <input hidden ref={input} type="file" accept={formats.join(',')}
      aria-label={onRemove ? 'Matching audio file' : 'Local audio file'}
      onChange={event => {
        if (event.currentTarget.files) select(event.currentTarget.files);
        event.currentTarget.value = '';
      }} />
    <button type="button" className={compactLabel ? 'compact-audio' : file ? 'picker-file' : onRemove ? 'picker-attach' : 'picker-drop'}
      aria-label={compactLabel ?? (file ? 'Remove attached audio, ' + file.name : onRemove ? 'Attach matching MP3' : 'Choose audio file')}
      aria-describedby={error ? errorId : onRemove || compactLabel ? undefined : errorId + '-formats'} data-dragging={dragging}
      onClick={() => {
        if (file && onRemove) {
          setError('');
          onRemove();
        } else input.current?.click();
      }}
      onDragOver={event => {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'copy';
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={event => {
        event.preventDefault();
        setDragging(false);
        select(event.dataTransfer.files);
      }}>
      {compactLabel ? compactLabel : file ? <>
        <FileMusic size={18} /><span title={file.name}>{file.name}</span><X size={17} />
      </> : onRemove ? <>
        <Paperclip size={16} /> Attach matching MP3 <small>Optional</small>
      </> : <>
        <AudioLines size={38} strokeWidth={1.6} />
        <strong>Drop your song here</strong>
        <span id={errorId + '-formats'}>MP3, WAV, OGG, M4A, FLAC, AAC or WebM, up to 80 MB</span>
        <span className="picker-action"><Upload size={16} /> Choose audio file</span>
      </>}
    </button>
    {error && <p role="alert" id={errorId}>{error}</p>}
  </>;
}

function formatDuration(seconds?: number) {
  if (!seconds || seconds < 5 || seconds > 900) return '';
  const rounded = Math.round(seconds);
  return Math.floor(rounded / 60) + ':' + String(rounded % 60).padStart(2, '0');
}

type VideoFormProps = Pick<Props, 'onVideo' | 'onCopy' | 'onFile' | 'onExternal' | 'failedVideo'> & {
  chooseLocal: () => void;
};

function VideoForm({ onVideo, onCopy, onFile, onExternal, failedVideo, chooseLocal }: VideoFormProps) {
  const linkInput = useRef<HTMLInputElement>(null);
  const durationInput = useRef<HTMLInputElement>(null);
  const errorId = useId();
  const previous = failedVideo?.choice;
  const [url, setUrl] = useState(previous ? watchUrl(previous.id) : '');
  const [bpm, setBpm] = useState(String(previous?.bpm ?? 120));
  const [offset, setOffset] = useState(String(Math.round((previous?.offset ?? 0) * 1000)));
  const [file, setFile] = useState(failedVideo?.file);
  const [external, setExternal] = useState(!!failedVideo);
  const [duration, setDuration] = useState(formatDuration(failedVideo?.duration ??
    songs.find(item => item.id === previous?.id)?.separate));
  const [error, setError] = useState<'link' | 'duration' | null>(null);
  const id = parseYouTubeId(url);
  const copies = canWatch();
  const song = songs.find(item => item.id === id);
  const failure = previous?.id === id ? failedVideo : null;

  function changeUrl(value: string) {
    setUrl(value);
    setError(null);
    const nextId = parseYouTubeId(value);
    if (nextId === id) return;
    const nextSong = songs.find(item => item.id === nextId);
    if (id) {
      setFile(undefined);
      setOffset('0');
    }
    setDuration(formatDuration(nextSong?.separate));
    setExternal(Boolean(nextSong?.separate) && !(!id && file));
    if (id || nextSong) setBpm(String(nextSong?.bpm ?? 120));
  }

  return <form className="picker-form" onSubmit={event => {
    event.preventDefault();
    if (!id) {
      setError('link');
      linkInput.current?.focus();
      return;
    }
    const choice = {
      id,
      title: failure?.choice.title ?? song?.title ?? 'YouTube ' + id,
      bpm: !external && file ? song?.bpm ?? 120 : Number(bpm),
      offset: !external && file ? 0 : Number(offset) / 1000,
    };
    const button = (event.nativeEvent as SubmitEvent).submitter?.getAttribute('value');
    if (button === 'copy') return onCopy(choice);
    const retry = button === 'retry';
    if (!external || retry) return onVideo(choice, file);
    const seconds = parseVideoDuration(duration);
    if (!seconds) {
      setError('duration');
      durationInput.current?.focus();
      return;
    }
    // Preserve the original precision for a saved dance paired to this video.
    const exact = failure?.duration;
    onExternal(choice, exact && formatDuration(exact) === duration ? exact : seconds);
  }}>
    <div>
      <div className="picker-link">
        <label htmlFor={errorId + '-url'}>Video link</label>
        {id && <a target="_blank" rel="noopener" referrerPolicy="strict-origin-when-cross-origin" href={watchUrl(id)}>
          Open on YouTube <ExternalLink size={14} />
        </a>}
      </div>
      <input ref={linkInput} id={errorId + '-url'} type="text" inputMode="url" aria-required="true" autoComplete="off"
        spellCheck={false} autoCapitalize="none" placeholder="https://youtu.be/…" value={url}
        aria-invalid={error === 'link'} aria-describedby={error === 'link' ? errorId : undefined}
        onChange={event => changeUrl(event.currentTarget.value)} />
      {error === 'link' && <p id={errorId} role="alert">Paste a YouTube video link starting with https:// or pick a song below.</p>}
    </div>
    <div role="group" aria-label="Official videos" className="picker-songs">
      {songs.map(item => <button key={item.id} type="button" aria-pressed={id === item.id}
        onClick={() => changeUrl(watchUrl(item.id))}>
        {item.title}
        {id === item.id && <Check size={15} />}
      </button>)}
    </div>
    {failure && <p className="picker-failure" role="alert">{failure.message}</p>}
    {copies ? <>
      <button type="submit" value="copy" className="picker-action">Copy this dance</button>
      <p>Your browser asks to share this tab. Choose <b>Allow</b> with tab audio on. The video plays from start to end while the robot learns the steps, and once more at half speed on a slower computer. Next time it opens at once.</p>
      <p>Studio follows the two lead dancers and you choose who to learn. Close-ups give the arms only, and short shots repeat to fill a step. Where the camera looks away, a step from the same song repeats. Only the movement and the beat are kept, no picture or sound.</p>
    </> : <p>Copying a dance from a link needs Chrome or Edge on a computer. On this device, use <b>Video file</b>.</p>}
    <details className="picker-own" open={!!failure || !copies}>
    <summary>Use the link for music only</summary>
    <div className="picker-form">
    {external ? <p><b>Play in another tab.</b> {song?.separate ? 'This video may block embedding. Check the length and tempo.' : 'Enter the video length.'} Start each player separately.
      The dance runs silently. Pause or skip in both tabs to stay in sync.</p>
      : <p>YouTube plays the audio. Studio doesn’t extract it.</p>}
    {(external || !file) && <div>
      <div className={external ? 'picker-timing external' : 'picker-timing'}>
        {external && <label>Length (m:ss)
          <input type="text" autoComplete="off" ref={durationInput} placeholder="3:25" value={duration} aria-required="true"
            aria-invalid={error === 'duration'} aria-describedby={error === 'duration' ? errorId : undefined}
            onChange={event => { setDuration(event.currentTarget.value); setError(null); }} />
        </label>}
        <label>Tempo (BPM)
          <input type="number" inputMode="decimal" min={40} max={240} step="any" required
            value={bpm} onChange={event => setBpm(event.currentTarget.value)} />
        </label>
        <label>First beat (ms)
          <input type="number" inputMode="numeric" min={0} max={4000} required
            value={offset} onChange={event => setOffset(event.currentTarget.value)} />
        </label>
      </div>
      {error === 'duration' && <p id={errorId} role="alert">Enter 0:05 to 15:00, or the total length in seconds.</p>}
      {!external && <p>Set the tempo manually or tap along later in <b>Beat check</b>.</p>}
    </div>}
    {!external && <div>
      <AudioPicker onFile={setFile} file={file} onRemove={() => setFile(undefined)} />
      <p role="status">{file
        ? 'Studio will analyse the beats, genre and mood in this browser. Remove the file for timing only.'
        : 'A link gives timing only. For mood and beat detection, attach the same edit within one second of the video length.'}</p>
    </div>}
    <button type="submit" className="picker-action">
      {external ? 'Build dance with manual timing' : 'Load video'} <ArrowRight size={17} />
    </button>
    {external && (failure || song?.separate) ? <div className="picker-recovery">
      <button type="submit" value="retry"><RotateCw size={15} /> {failure ? 'Retry video' : 'Try embedded'}</button>
      <button type="button" title={file?.name} onClick={() => file ? onFile(file) : chooseLocal()}>
        <FileMusic size={15} />{file ? 'Use attached audio' : 'Use local file'}
      </button>
    </div> : id && <button type="button" className="picker-switch" onClick={() => {setExternal(!external); setError(null);}}>
      {external ? 'Use the embedded player' : 'Practice with YouTube in another tab'}
    </button>}
    </div></details>
  </form>;
}

const sources = [
  { name: 'YouTube link', id: 1 },
  { name: 'Video file', id: 2 },
  { name: 'Audio only', id: 0 },
];

function LearnPanel({ onLearn }: { onLearn: (files: File[]) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  function select(list: FileList | null) {
    const files = [...list ?? []];
    if (!files.length) return;
    const bad = files.find(file => videoFileError(file));
    if (bad) setError(files.length > 1 ? `${bad.name}: ${videoFileError(bad)}` : videoFileError(bad)!);
    else onLearn(files);
  }
  return <>
    <input hidden multiple ref={input} type="file" accept="video/*,.mkv" aria-label="Dance video file"
      onChange={event => { select(event.currentTarget.files); event.currentTarget.value = ''; }} />
    <button type="button" className="picker-drop" aria-label="Choose dance video" data-dragging={dragging}
      onClick={() => input.current?.click()}
      onDragOver={event => { event.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={event => { event.preventDefault(); setDragging(false); select(event.dataTransfer.files); }}>
      <Clapperboard size={38} strokeWidth={1.6} />
      <strong>Drop the song’s video here</strong>
      <span>One or two dancers, head to toe where possible. MP4, MOV or WebM</span>
      <span className="picker-action"><Upload size={16} /> Choose dance videos</span>
    </button>
    {error && <p role="alert">{error}</p>}
    <p>The robots copy the lead dancers step by step, and you choose who to learn. Where the camera looks away, a step from the same song repeats.</p>
    <p className="picker-privacy"><LockKeyhole size={15} />The video stays in this browser. Studio keeps only the movement and the soundtrack, also here.</p>
  </>;
}

export function SongPicker({ open, onClose, onFile, onLearn, onVideo, onCopy, onExternal, failedVideo }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const uid = useId();
  const [chosenTab, setTab] = useState<number | null>(null);
  const tab = chosenTab ?? 1;

  useEffect(() => {
    const dialog = ref.current;
    if (open && !dialog?.open) {
      dialog?.showModal();
      dialog?.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus();
    } else if (!open) {
      dialog?.close();
      setTab(null);
    }
  }, [open]);

  return <dialog className="song-picker" ref={ref} aria-labelledby={uid}
    {...({ closedby: 'any' } as Record<string, string>)}
    onClose={event => { if (open && !event.currentTarget.open) onClose(); }}>
    <header>
      <h2 id={uid}>Add a song</h2>
      <button type="button" aria-label="Close song picker" onClick={onClose}><X size={19} /></button>
    </header>
    <div role="tablist" aria-label="Song source" onKeyDown={event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const position = sources.findIndex(source => source.id === tab);
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? sources.length - 1 :
        (position + (event.key === 'ArrowRight' ? 1 : sources.length - 1)) % sources.length;
      setTab(sources[next].id);
      event.currentTarget.querySelectorAll('button')[next].focus();
    }}>
      {sources.map(({ name, id: index }) => (
        <button key={name} type="button" role="tab" id={uid + '-tab-' + index}
          aria-selected={index === tab} aria-controls={uid + '-panel-' + index}
          tabIndex={index === tab ? 0 : -1} onClick={() => setTab(index)}>
          {name}
        </button>
      ))}
    </div>
    <div role="tabpanel" id={uid + '-panel-0'} aria-labelledby={uid + '-tab-0'} hidden={tab !== 0}>
      {open && <AudioPicker onFile={onFile} />}
      <p>There is no video to copy here, so Studio makes up the steps from the music.</p>
      <p className="picker-privacy"><LockKeyhole size={15} />Your song is measured and stored in this browser. It is never uploaded.</p>
    </div>
    {<div role="tabpanel" id={uid + '-panel-1'} aria-labelledby={uid + '-tab-1'} hidden={tab !== 1}>
      {open && <VideoForm key={failedVideo?.choice.id} onVideo={onVideo} onCopy={onCopy} onFile={onFile} onExternal={onExternal}
        failedVideo={failedVideo} chooseLocal={() => {
          setTab(0);
          ref.current?.querySelector<HTMLButtonElement>('[role="tab"]:last-child')?.focus();
        }} />}
    </div>}
    <div role="tabpanel" id={uid + '-panel-2'} aria-labelledby={uid + '-tab-2'} hidden={tab !== 2}>
      {open && onLearn && <LearnPanel onLearn={onLearn} />}
    </div>
  </dialog>;
}
