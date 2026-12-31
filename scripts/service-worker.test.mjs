import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const worker = readFileSync(new URL('../public/sw.js', import.meta.url), 'utf8');
const origin = 'http://127.0.0.1:5173';
const script = '/assets/index-DA9wHs_1.js';
const css = '/assets/index-3d2YGbcQ.css';
const immutable = 'public, max-age=31536000, immutable';

// Cache Storage and fetch live entirely inside this test, including legacy entries.
function studio({ status = 200, policy = immutable, type, redirected = false, failure } = {}) {
  const listeners = {};
  const legacy = () => new Map([[origin + script, new Response('old script')], [origin + '/', new Response('old index')]]);
  const stores = new Map([['unrelated', legacy()], ['choreographer-v1', legacy()]]);
  const caches = {
    keys: async () => [...stores.keys()],
    delete: async key => stores.delete(key),
    match: async req => stores.get('unrelated')?.get(req.url)?.clone(),
    async open(key) {
      if (failure === 'open') throw new Error('Cache storage unavailable');
      if (!stores.has(key)) stores.set(key, new Map());
      const storage = stores.get(key);
      return {
        add: async path => storage.set(origin + path, new Response('cached index')),
        async match(req) {
          if (failure === 'read') throw new Error('Read failed');
          return storage.get(req.url)?.clone();
        },
        async put(req, response) {
          if (failure === 'write') throw new Error('Quota exceeded');
          storage.set(req.url, response);
        },
      };
    },
  };
  let calls = 0;
  const fetch = async req => {
    const mime = type ?? (req.url.endsWith('.css') ? 'text/css' : 'application/javascript');
    const response = new Response('fresh ' + ++calls, {
      status, headers: { 'Content-Type': mime, 'Cache-Control': policy },
    });
    Object.defineProperty(response, 'redirected', { value: redirected });
    return response;
  };
  const self = {
    location: { origin }, skipWaiting: async () => {}, clients: { claim: async () => {} },
    addEventListener: (name, fn) => { listeners[name] = fn; },
  };
  runInNewContext(worker, { self, caches, fetch, URL });
  async function dispatch(name, request) {
    let result;
    const pending = [];
    listeners[name]({ request, respondWith: p => { result = p; }, waitUntil: p => pending.push(p) });
    const response = await result;
    await Promise.all(pending);
    return response?.text();
  }
  const get = (path, init = {}) => dispatch('fetch', {
    url: new URL(path, origin).href, method: 'GET', headers: new Headers(), cache: 'default', ...init,
  });
  return { stores, dispatch, get };
}

test('install and activation preserve existing caches and never preload the index', async () => {
  const { stores, dispatch } = studio();
  await dispatch('install');
  await dispatch('activate');
  assert.equal(stores.size, 2);
  assert.equal(await stores.get('unrelated')?.get(origin + '/')?.text(), 'old index');
  assert.equal(await stores.get('choreographer-v1')?.get(origin + '/')?.text(), 'old index');
});

test('pages, APIs, personal data and unversioned files bypass the worker', async () => {
  const { get } = studio();
  for (const path of ['/', '/index.html', '/api', '/api/songs/latest', '/uploads/private.wav',
    '/assets/main.js', '/src/main.tsx', script + '?private=1', 'https://example.org' + script]) {
    assert.equal(await get(path), undefined, path);
  }
  for (const init of [{ mode: 'navigate' }, { method: 'POST' }, { cache: 'no-store' }, { cache: 'reload' },
    { headers: new Headers({ Authorization: 'test' }) }, { headers: new Headers({ Range: 'bytes=0-100' }) }]) {
    assert.equal(await get(script, init), undefined);
  }
});

test('only the Studio asset cache can serve a matching fingerprint', async () => {
  const { get } = studio();
  assert.equal(await get(script), 'fresh 1');
  assert.equal(await get(script), 'fresh 1');
  assert.equal(await get(css), 'fresh 2');
  assert.equal(await get(css), 'fresh 2');
});

test('errors, redirects, HTML and non-public responses never become cache hits', async () => {
  for (const options of [{ status: 404 }, { status: 500 }, { status: 206 }, { redirected: true },
    { type: 'text/html' }, { type: 'text/css' }, { policy: '' }, { policy: 'private' },
    { policy: 'public' }, { policy: 'immutable' }, { policy: 'public, no-store, immutable' },
    { policy: 'public, immutable, no-cache' }, { policy: 'public, immutable, private="Cookie"' }]) {
    const { get } = studio(options);
    assert.equal(await get(script), 'fresh 1');
    assert.equal(await get(script), 'fresh 2', JSON.stringify(options));
  }
});

test('cache storage failure leaves successful responses usable', async () => {
  for (const failure of ['open', 'read', 'write']) {
    assert.equal(await studio({ failure }).get(script), 'fresh 1');
  }
});
