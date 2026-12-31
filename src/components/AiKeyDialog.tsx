import { useEffect, useRef, useState } from 'react';
import { Trash2, X } from 'lucide-react';
import { PROVIDERS, forgetAccount, listModels, saveAccount, savedAccount } from '../engine/ai';
import './dialog.css';

/** Connect an AI account or a model running on the visitor's computer. The key stays in this browser. */
export function AiKeyDialog({ onClose, onSaved, onForgotten }: { onClose: () => void; onSaved: () => void; onForgotten: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [saved, setSaved] = useState(savedAccount);
  const [provider, setProvider] = useState(saved?.provider ?? 'gemini');
  const service = PROVIDERS.find(item => item.id === provider)!;
  const [key, setKey] = useState('');
  const [base, setBase] = useState(saved?.base ?? '');
  const [model, setModel] = useState(saved?.model ?? '');
  const [models, setModels] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const known = saved?.provider === provider ? saved : null;
  const secret = key.trim() || known?.key;
  const address = service.local && (base.trim() || service.local);

  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);

  function choose(id: string) {
    setProvider(id);
    setKey('');
    setBase(saved?.provider === id ? saved.base ?? '' : '');
    setModel(saved?.provider === id ? saved.model : '');
    setModels([]);
    setError('');
  }

  async function check() {
    setBusy(true);
    setError('');
    try {
      const found = await listModels({ provider, key: secret, base: address });
      const picked = found.models.includes(model) ? model : found.suggested;
      setModels(found.models);
      setModel(picked);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong. Try again.');
    }
    setBusy(false);
  }

  function finish() {
    try {
      saveAccount({ provider, model, key: secret, base: address });
      onSaved();
    } catch { setError('This browser is blocking storage, so the connection cannot be kept.'); }
  }

  const ready = models.length > 0 || (!!known && !key.trim() && base === (known.base ?? ''));
  return <dialog ref={dialog} className="runtime-gate ai-key" aria-labelledby="ai-key-title"
    onCancel={event => { event.preventDefault(); onClose(); }}>
    <header>
      <h2 id="ai-key-title">Use your own AI</h2>
      <button type="button" aria-label="Close AI connection" onClick={onClose}><X size={18} /></button>
    </header>
    <p>Your AI chooses the steps for each part of the song. Studio still builds the movement. You can use an account or a free model on your own computer.</p>
    <form onSubmit={event => { event.preventDefault(); if (ready) finish(); else void check(); }}>
      <label>AI
        <select value={provider} disabled={busy} onChange={event => choose(event.currentTarget.value)}>
          <optgroup label="With an API key">{PROVIDERS.filter(p => !p.local).map(p => <option key={p.id} value={p.id}>{p.label}</option>)}</optgroup>
          <optgroup label="Without a key">{PROVIDERS.filter(p => p.local).map(p => <option key={p.id} value={p.id}>{p.label}</option>)}</optgroup>
        </select>
      </label>
      {service.local && <label>Address
        <input type="url" spellCheck={false} value={base} disabled={busy} placeholder={service.local}
          onChange={event => { setBase(event.currentTarget.value); setModels([]); }} />
      </label>}
      {(!service.local || provider === 'custom') && <label>API key{service.local && ' (if it needs one)'}
        <input type="password" autoComplete="off" spellCheck={false} value={key} disabled={busy}
          placeholder={known?.key ? 'Saved. Paste a new key to replace it' : 'Paste your key'}
          onChange={event => { setKey(event.currentTarget.value); setModels([]); }} />
      </label>}
      {service.keys && <a href={service.keys} target="_blank" rel="noreferrer">Get a {service.label} key</a>}
      {provider === 'ollama' && <p className="ai-note">Close Ollama, set the variable <code>OLLAMA_ORIGINS</code> to <code>{location.origin}</code>, then open it again. Your browser may ask to reach apps on this device. Choose Allow.</p>}
      {provider === 'atomic' && <p className="ai-note">In Atomic Chat, start the local API server. Your browser may ask to reach apps on this device. Choose Allow.</p>}
      {ready && <label>Model
        {models.length ? <select value={model} disabled={busy} onChange={event => setModel(event.currentTarget.value)}>
          {models.map(name => <option key={name}>{name}</option>)}
        </select> : <span className="ai-model">{model}<button type="button" disabled={busy} onClick={() => void check()}>Change</button></span>}
      </label>}
      {error && <p role="alert">{error}</p>}
      <p className="ai-note">{service.local ? 'Studio sends tempo and mood numbers to the address above.'
        : 'Each press of New steps uses your account’s credit. The key is kept unencrypted in this browser and is sent only to this company, so do not save one on a shared computer.'} The recording and its title are never sent.</p>
      <footer>
        {known && <button type="button" disabled={busy} onClick={() => { forgetAccount(); setSaved(null); setModel(''); setModels([]); setKey(''); onForgotten(); }}><Trash2 size={16} /> Remove</button>}
        <button type="submit" className="runtime-primary" disabled={busy || (!ready && !service.local && !secret)}>
          {busy ? 'Checking…' : ready ? 'Use this' : 'Connect'}
        </button>
      </footer>
    </form>
  </dialog>;
}
