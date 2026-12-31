import { expect, test as base, type Locator } from '@playwright/test';

declare global {
  interface Window {
    camera: {
      mode: 'body' | 'deny' | 'permission' | 'model' | 'cropped' | 'missing' | 'error' | 'ended';
      requested?: boolean;
      track?: MediaStreamTrack;
      resume?: () => void;
      closed?: boolean;
    };
  }
}

// Stub only the external tracker and the physical camera. Chrome still plays a
// real MediaStream and Coach draws and scores each pose against the demo.
const tracker = `
  export async function loadPoseModel() {
    const camera = window.camera;
    if (camera.mode === 'model') await new Promise(resolve => camera.resume = resolve);
    return {
      close() { camera.closed = true; },
      detectForVideo() {
        if (camera.mode === 'error') throw new Error('Tracker failure');
        if (camera.mode === 'missing') return { landmarks: [], worldLandmarks: [] };
        const body = Array.from({ length: 33 }, (_, i) => ({
          x: i % 2 ? .6 : .4, y: .08 + i * .027, z: 0, visibility: 1,
        }));
        if (camera.mode === 'cropped') body[27].visibility = 0;
        return { landmarks: [body], worldLandmarks: [body] };
      },
    };
  }
`;

const test = base.extend<{ start: Locator }>({
  start: async ({ page }, use) => {
    await page.route('**/*', route => {
      const { hostname, pathname } = new URL(route.request().url());
      if (!['127.0.0.1', 'localhost', '[::1]'].includes(hostname)) return route.abort();
      if (pathname === '/src/engine/poseModel.ts') return route.fulfill({ contentType: 'text/javascript', body: tracker });
      return route.continue();
    });
    await page.addInitScript(() => {
      window.camera = { mode: 'body' };
      const getUserMedia = async () => {
        const camera = window.camera;
        camera.requested = true;
        if (camera.mode === 'deny') throw new DOMException('Denied', 'NotAllowedError');
        if (camera.mode === 'permission') await new Promise<void>(resolve => { camera.resume = resolve; });
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d')!;
        const stream = canvas.captureStream(10);
        const [track] = stream.getVideoTracks();
        camera.track = track;
        if (camera.mode === 'ended') track.stop();
        const draw = () => {
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          if (track.readyState === 'live') requestAnimationFrame(draw);
        };
        draw();
        return stream;
      };
      Object.defineProperty(navigator, 'mediaDevices', { value: { getUserMedia } });
    });
    await page.goto('/');
    await page.getByRole('button', { name: 'Camera coach', exact: true }).click();
    await use(page.getByRole('button', { name: 'Start camera' }));
  },
});

test('blocked permission allows a retry and Stop releases the camera', async ({ page, start }) => {
  await page.evaluate(() => { window.camera.mode = 'deny'; });
  await start.click();
  await expect(page.getByRole('alert').filter({ hasText: /camera is blocked/i })).toBeVisible();
  await page.evaluate(() => { window.camera.mode = 'body'; });
  await start.click();
  await expect(page.getByText('Left arm', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Stop', exact: true }).click();
  await expect(start).toBeEnabled();
  expect(await page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
  expect(await page.evaluate(() => window.camera.closed)).toBe(true);
});

test('cancelling model loading stops the stream immediately and closes the late model', async ({ page, start }) => {
  await page.evaluate(() => { window.camera.mode = 'model'; });
  await start.click();
  await page.waitForFunction(() => !!window.camera.resume);
  await page.getByRole('button', { name: 'Cancel', exact: true }).click({ timeout: 5000 });
  await expect(start).toBeEnabled();
  expect(await page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
  await page.evaluate(() => window.camera.resume!());
  await expect.poll(() => page.evaluate(() => window.camera.closed)).toBe(true);
});

test('a disconnected camera clears scores, releases resources and permits retry', async ({ page, start }) => {
  await start.click();
  const limb = page.getByText('Left arm', { exact: true });
  await expect(limb).toBeVisible();
  await page.evaluate(() => window.camera.track!.dispatchEvent(new Event('ended')));
  await expect(page.getByRole('alert').filter({ hasText: /disconnect/i })).toBeVisible();
  await expect(limb).toBeHidden();
  expect(await page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
  expect(await page.evaluate(() => window.camera.closed)).toBe(true);
  await start.click();
  await expect(limb).toBeVisible();
});

test('a stream that ended before the camera request resolved allows retry', async ({ page, start }) => {
  await page.evaluate(() => { window.camera.mode = 'ended'; });
  await start.click();
  await expect(page.getByRole('alert').filter({ hasText: /disconnect/i })).toBeVisible();
  await expect(start).toBeEnabled();
});

for (const phase of ['permission', 'model'] as const) {
  test(`closing Coach releases resources even if ${phase} resolves late`, async ({ page, start }) => {
    await page.evaluate(mode => { window.camera.mode = mode; }, phase);
    await start.click();
    await page.waitForFunction(() => !!window.camera.resume);
    await page.getByRole('button', { name: 'Close camera coach' }).click();
    await expect(page.getByRole('heading', { name: 'Camera coach' })).toBeHidden();
    await page.evaluate(() => window.camera.resume!());
    await expect.poll(() => page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
    if (phase === 'model') await expect.poll(() => page.evaluate(() => window.camera.closed)).toBe(true);
  });
}

test('opening a file picker releases Coach before it hides the Stop control', async ({ page, start }) => {
  await expect(page.getByRole('button', { name: 'Close camera coach' })).toBeFocused();
  await start.click();
  await expect(page.getByText('Left arm', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Add song' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
  await expect.poll(() => page.evaluate(() => window.camera.closed)).toBe(true);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Camera coach', exact: true })).toHaveAttribute('aria-pressed', 'false');
});

test('Coach clears scores when the person is cropped or leaves the frame', async ({ page, start }) => {
  await start.click();
  const limb = page.getByText('Left arm', { exact: true });
  for (const mode of ['cropped', 'missing'] as const) {
    await expect(limb).toBeVisible();
    await page.evaluate(next => { window.camera.mode = next; }, mode);
    await expect(limb).toBeHidden();
    await page.evaluate(() => { window.camera.mode = 'body'; });
  }
  await expect(limb).toBeVisible();
});

test('a tracking exception releases the stream and lets the user restart', async ({ page, start }) => {
  await start.click();
  await expect(page.getByText('Left arm', { exact: true })).toBeVisible();
  await page.evaluate(() => { window.camera.mode = 'error'; });
  await expect.poll(() => page.evaluate(() => window.camera.track?.readyState)).toBe('ended');
  await expect(page.getByRole('alert').filter({ hasText: /tracker/i })).toBeVisible();
  expect(await page.evaluate(() => window.camera.closed)).toBe(true);
  await page.evaluate(() => { window.camera.mode = 'body'; });
  await start.click();
  await expect(page.getByText('Left arm', { exact: true })).toBeVisible();
});
