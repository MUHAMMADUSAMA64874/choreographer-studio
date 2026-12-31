// The visitor's own AI account or local model. Requests go from this browser straight to that service.
export type Provider = { id: string; label: string; base?: string; keys?: string; prefer?: RegExp; local?: string };
export type Account = { provider: string; model: string; key?: string; base?: string };

export const PROVIDERS: Provider[] = [
  { id: 'gemini', label: 'Google Gemini', base: 'https://generativelanguage.googleapis.com/v1beta/openai', keys: 'https://aistudio.google.com/apikey', prefer: /flash(?!.*lite)/ },
  { id: 'openai', label: 'OpenAI', base: 'https://api.openai.com/v1', keys: 'https://platform.openai.com/api-keys', prefer: /mini|luna/ },
  { id: 'anthropic', label: 'Anthropic', base: 'https://api.anthropic.com/v1', keys: 'https://platform.claude.com/settings/keys', prefer: /haiku/ },
  { id: 'openrouter', label: 'OpenRouter', base: 'https://openrouter.ai/api/v1', keys: 'https://openrouter.ai/keys', prefer: /gpt-mini-latest/ },
  { id: 'ollama', label: 'Ollama on this computer', local: 'http://localhost:11434/v1' },
  { id: 'atomic', label: 'Atomic Chat on this computer', local: 'http://localhost:1337/v1' },
  { id: 'custom', label: 'Another OpenAI-compatible address', local: 'http://localhost:8080/v1' },
];
const NOT_CHAT = /audio|image|embed|realtime|live|tts|transcri|whisper|moderation|veo|imagen|aqa|dall|sora/i;
const SAVED = 'choreo-ai';

export function savedAccount(): Account | null {
  try {
    const found = JSON.parse(localStorage.getItem(SAVED) ?? 'null');
    return found?.model && PROVIDERS.some(p => p.id === found.provider) ? found : null;
  } catch { return null; }
}
export const saveAccount = (account: Account) => localStorage.setItem(SAVED, JSON.stringify(account));
export const forgetAccount = () => localStorage.removeItem(SAVED);

/** Only http(s) addresses, and plain http only on this computer or home network. */
export function cleanBase(text: string): string {
  let url: URL;
  try { url = new URL(text.trim()); } catch { throw new Error('Enter a full address, such as http://localhost:11434/v1.'); }
  const near = /^(localhost|\[::1\]|[\w-]+\.local)$/.test(url.hostname) ||
    /^(127\.\d+|10\.\d+|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+$/.test(url.hostname);
  if (url.protocol !== 'https:' && !(url.protocol === 'http:' && near)) throw new Error('Use an https address, or http on this computer.');
  return (url.origin + url.pathname).replace(/\/+$/, '');
}

async function call(account: Omit<Account, 'model'>, path: string, body?: object, wait = 20_000) {
  const provider = PROVIDERS.find(p => p.id === account.provider)!;
  const base = provider.base ?? cleanBase(account.base ?? provider.local!);
  const headers: Record<string, string> = body ? { 'Content-Type': 'application/json' } : {};
  if (provider.id === 'anthropic') {
    headers['anthropic-dangerous-direct-browser-access'] = 'true';
    if (!body) Object.assign(headers, { 'x-api-key': account.key ?? '', 'anthropic-version': '2023-06-01' });
  }
  if (account.key && !headers['x-api-key']) headers.Authorization = `Bearer ${account.key}`;
  let response: Response;
  try {
    response = await fetch(base + path, {
      method: body ? 'POST' : 'GET', headers, body: body && JSON.stringify(body), redirect: 'error',
      credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(wait),
    });
  } catch {
    throw new Error(provider.id === 'ollama' ? `Could not reach Ollama. Start it with OLLAMA_ORIGINS set to ${location.origin}, and choose Allow if the browser asks about devices on your network.`
      : provider.local ? `Could not reach ${base}. Start the app’s local server, let it accept requests from ${location.origin}, and choose Allow if the browser asks.`
        : `Could not reach ${provider.label}. Check your internet connection and try again.`);
  }
  if (!response.ok) {
    const why: Record<number, string> = {
      400: 'rejected the request. Check the key and choose another model', 401: 'did not accept this key', 403: 'did not allow this request',
      402: 'says this account has no credit', 404: 'does not offer this model', 429: 'says the limit or credit is used up. Try later or check your plan',
    };
    throw new Error(`${provider.label} ${why[response.status] ?? `is not available now (error ${response.status})`}.`);
  }
  return response.json().catch(() => { throw new Error(`${provider.label} sent an unreadable reply. Try again.`); });
}

/** Check the account and list its text models, with a quick one first choice. */
export async function listModels(account: Omit<Account, 'model'>): Promise<{ models: string[]; suggested: string }> {
  const provider = PROVIDERS.find(p => p.id === account.provider)!;
  if (provider.id === 'openrouter') await call(account, '/key'); // its model list is public and would accept any key
  const found = await call(account, provider.id === 'anthropic' ? '/models?limit=100' : '/models');
  const models = (Array.isArray(found?.data) ? found.data : []).map((m: { id?: unknown }) => String(m?.id ?? '').replace(/^models\//, ''))
    .filter((name: string) => name && !NOT_CHAT.test(name)) as string[];
  if (!models.length) throw new Error(provider.local ? `${provider.label} has no model yet. Download one there first.` : `${provider.label} lists no text models for this key.`);
  return { models, suggested: models.find(name => provider.prefer?.test(name)) ?? models[0] };
}

export async function askAi(prompt: string): Promise<string> {
  const account = savedAccount();
  if (!account) throw new Error('Connect an AI account or a local model first.');
  const reply = await call(account, '/chat/completions', { model: account.model, messages: [{ role: 'user', content: prompt }] }, 300_000);
  const text = reply?.choices?.[0]?.message?.content;
  if (typeof text !== 'string' || !text) throw new Error('The AI sent an empty reply. Try again or choose another model.');
  return text;
}
