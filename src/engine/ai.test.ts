import { afterEach, expect, it, vi } from 'vitest';
import { askAi, cleanBase, listModels, saveAccount } from './ai';

const store = new Map<string, string>();
vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v), removeItem: (k: string) => store.delete(k) });
vi.stubGlobal('location', { origin: 'https://studio.test' });
afterEach(() => { store.clear(); });

it('sends a key only over https and keeps plain http on this computer or home network', () => {
  expect(cleanBase('http://localhost:11434/v1/')).toBe('http://localhost:11434/v1');
  expect(cleanBase('http://192.168.1.20:8080/v1')).toBe('http://192.168.1.20:8080/v1');
  expect(cleanBase('https://example.com/v1')).toBe('https://example.com/v1');
  for (const bad of ['http://example.com/v1', 'http://localhost.example.com/v1', 'http://10.example.com/v1', 'javascript:alert(1)', 'v1']) expect(() => cleanBase(bad)).toThrow();
});

it('lists chat models, suggests a quick one and asks the saved account', async () => {
  const fetch = vi.fn(async (url: string) => Response.json(url.endsWith('/models')
    ? { data: [{ id: 'models/text-embedding' }, { id: 'models/big-pro' }, { id: 'models/new-flash' }] }
    : { choices: [{ message: { content: 'steps' } }] }));
  vi.stubGlobal('fetch', fetch);
  expect(await listModels({ provider: 'gemini', key: 'k' })).toEqual({ models: ['big-pro', 'new-flash'], suggested: 'new-flash' });
  await expect(askAi('hello')).rejects.toThrow(/Connect/);
  saveAccount({ provider: 'gemini', model: 'new-flash', key: 'secret' });
  expect(await askAi('hello')).toBe('steps');
  const [url, request] = fetch.mock.calls.at(-1) as unknown as [string, RequestInit];
  expect(url).toBe('https://generativelanguage.googleapis.com/v1beta/openai/chat/completions');
  expect(request).toMatchObject({ redirect: 'error', credentials: 'omit', headers: { Authorization: 'Bearer secret' } });
});

it('explains a refusal without repeating the key', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('secret', { status: 401 })));
  const error = await listModels({ provider: 'openai', key: 'secret' }).catch((e: Error) => e.message);
  expect(error).toBe('OpenAI did not accept this key.');
});
