// Leave legacy and unrelated stores intact. Only this namespace is consulted.
const CACHE = 'choreographer-static-v2';
const ASSET = /^\/assets\/[\w.-]+-[\w-]{8}\.(js|css)$/;

self.addEventListener('install', event => {
  event.waitUntil(self.skipWaiting());
});

self.addEventListener('activate', event => {
  event.waitUntil(self.clients.claim());
});

function isPublicAsset(response, extension) {
  if (response.status !== 200 || response.redirected) return false;
  const mime = (response.headers.get('Content-Type') || '').split(';')[0].trim().toLowerCase();
  if (extension === 'css' ? mime !== 'text/css' : !['application/javascript', 'text/javascript'].includes(mime)) {
    return false;
  }
  const policy = (response.headers.get('Cache-Control') || '').toLowerCase().split(',').map(s => s.trim());
  return policy.includes('public') && policy.includes('immutable') &&
    !policy.some(s => /^(private|no-store|no-cache)\b/.test(s));
}

async function loadAsset(event, extension) {
  const { request } = event;
  const cache = await caches.open(CACHE).catch(() => null);
  if (!cache) return fetch(request);
  const hit = await cache.match(request).catch(() => null);
  if (hit) return hit;
  const response = await fetch(request);
  if (isPublicAsset(response, extension)) {
    // Cache Storage is optional. Quota errors must not break the app.
    event.waitUntil(cache.put(request, response.clone()).catch(() => {}));
  }
  return response;
}

self.addEventListener('fetch', event => {
  // Only Vite's fingerprinted bundles qualify. Leave navigation, uploads,
  // API calls, development sources and forced reloads to the browser.
  const { request } = event;
  if (request.method !== 'GET' || request.mode === 'navigate' || request.cache !== 'default' ||
      request.headers.has('Authorization') || request.headers.has('Range')) return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || url.search) return;
  const asset = ASSET.exec(url.pathname);
  if (asset) event.respondWith(loadAsset(event, asset[1]));
});
