import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { demoTrack } from '../src/engine/audioClock';

// The whole path a visitor takes, with the real engine running in the page.
// PYODIDE_DIR serves the Python runtime from disk on a machine without the CDN.
const local = process.env.PYODIDE_DIR;

test('a recording becomes a dance, and is still there after a reload', async ({ page, context }) => {
  test.setTimeout(240_000);
  if (local) await context.route('https://cdn.jsdelivr.net/pyodide/**', route => {
    const name = new URL(route.request().url()).pathname.split('/').at(-1)!;
    const type = /js$/.test(name) ? 'text/javascript' : name.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream';
    return route.fulfill({ body: readFileSync(`${local}/${name}`), contentType: type, headers: { 'Access-Control-Allow-Origin': '*' } });
  });
  const beats = Array.from({ length: 48 }, (_, i) => i / 2);
  const wav = Buffer.from(await demoTrack(beats, 24).arrayBuffer());
  await page.goto('/');
  await page.getByRole('button', { name: 'Add song' }).click();
  await page.getByLabel('Local audio file').setInputFiles({ name: 'Test pulse.wav', mimeType: 'audio/wav', buffer: wav });
  await expect(page.locator('.song strong')).toHaveText('Test pulse', { timeout: 180_000 });
  await expect(page.locator('.song-tempo')).toHaveText('120 BPM');

  const steps = page.locator('.step-row strong');
  const mode = page.getByRole('combobox', { name: 'Movement' });
  for (const kind of ['auto', 'adaptive']) {
    const before = await steps.allInnerTexts();
    await mode.selectOption(kind === 'auto' ? 'filmi' : 'adaptive');
    await expect(page.locator('.progress-message')).toHaveCount(0, { timeout: 90_000 });
    await expect(page.getByRole('alert')).toHaveCount(0);
    expect(await steps.allInnerTexts()).not.toEqual(before);
  }
  // A step far from the current one must open on a normal click, even while the list follows the music.
  const last = page.locator('.step-row').last();
  await page.getByRole('slider', { name: /Timeline position/ }).press('Home');
  await last.click();
  await expect(last).toHaveAttribute('aria-current', 'step');

  await page.reload();
  await expect(page.locator('.song strong')).toHaveText('Test pulse', { timeout: 120_000 });
  await page.getByRole('button', { name: 'Songs and dance files' }).click();
  await page.getByRole('button', { name: 'Delete Test pulse' }).click();
  await page.getByRole('button', { name: 'Confirm delete' }).click();
  await expect(page.getByRole('button', { name: 'Delete Test pulse' })).toHaveCount(0);
});

test('a local model connects from the page and its errors are readable', async ({ page }) => {
  await page.route('http://localhost:11434/**', route => route.fulfill({ json: { data: [{ id: 'llama3.2' }, { id: 'nomic-embed-text' }] } }));
  await page.route('http://localhost:1337/**', route => route.abort());
  await page.route('https://generativelanguage.googleapis.com/**', route => route.fulfill({ status: 401, json: {} }));
  await page.goto('/');
  const list = (provider: string, key?: string) => page.evaluate(async ([provider, key]) => {
    const { listModels } = await import('/src/engine/ai.ts' as string);
    return listModels({ provider, key }).catch((error: Error) => error.message);
  }, [provider, key] as const);
  expect(await list('ollama')).toEqual({ models: ['llama3.2'], suggested: 'llama3.2' });
  expect(await list('atomic')).toContain('Could not reach http://localhost:1337/v1');
  expect(await list('gemini', 'wrong')).toBe('Google Gemini did not accept this key.');
});
