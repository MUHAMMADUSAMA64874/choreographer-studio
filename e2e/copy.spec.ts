import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';

// Copying a dance: Chrome really shares and crops the tab, and the real engine listens and builds the dance.
// Only YouTube and the body tracker are replaced, by a clicking 12 second "video" and a moving set of joints.
const local = process.env.PYODIDE_DIR;
test.use({ launchOptions: { ignoreDefaultArgs: ['--mute-audio'], args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required', '--auto-accept-this-tab-capture'] } });

const player = `
  window.YT = { Player: class {
    constructor(frame, { events }) {
      this.events = events; this.time = 0; this.state = 5; this.rate = 1;
      this.canvas = document.createElement('canvas');
      Object.assign(this.canvas.style, { width: '100%', height: '100%' });
      frame.replaceWith(this.canvas);
      this.audio = new AudioContext();
      const pen = this.canvas.getContext('2d');
      const draw = () => { const light = 40 + performance.now() / 50 % 12;
        pen.fillStyle = 'hsl(0 80% ' + light + '%)'; pen.fillRect(0, 0, 150, 400); pen.fillStyle = 'hsl(220 80% ' + light + '%)'; pen.fillRect(150, 0, 150, 400); requestAnimationFrame(draw); };
      draw();
      setTimeout(() => events.onReady({ target: this }));
    }
    getCurrentTime() { return this.state === 1 ? Math.min(12, this.time + (performance.now() - this.since) / 1000 * this.rate) : this.time; }
    getDuration() { return 12; }
    getPlayerState() { if (this.state === 1 && this.getCurrentTime() >= 12) { this.time = 12; this.state = 0; } return this.state; }
    getVideoData() { return { title: 'Test video' }; }
    getPlaybackRate() { return this.rate; } getAvailablePlaybackRates() { return [.5, 1]; }
    setPlaybackRate(rate) { this.time = this.getCurrentTime(); this.since = performance.now(); this.rate = rate; (window.rates ||= []).push(rate); }
    seekTo(t) { this.time = t; this.since = performance.now(); }
    pauseVideo() { this.time = this.getCurrentTime(); this.state = 2; this.events.onStateChange({ data: 2 }); }
    playVideo() {
      this.state = 1; this.since = performance.now(); this.events.onStateChange({ data: 1 });
      window.plays = (window.plays || 0) + 1;
      for (let i = 0; i < 24; i++) {
        const at = this.audio.currentTime + i / 2, tone = this.audio.createOscillator(), level = this.audio.createGain();
        tone.frequency.value = i % 4 ? 180 : 90;
        level.gain.setValueAtTime(.8, at); level.gain.exponentialRampToValueAtTime(.001, at + .12);
        tone.connect(level).connect(this.audio.destination); tone.start(at); tone.stop(at + .13);
      }
    }
    destroy() { this.canvas.remove(); }
  } };
  window.onYouTubeIframeAPIReady();
`;
const tracker = `
  const pose = [[0,-.6],[.03,-.63],[.03,-.63],[.03,-.63],[-.03,-.63],[-.03,-.63],[-.03,-.63],[.07,-.62],[-.07,-.62],[.03,-.58],[-.03,-.58],
    [.17,-.45],[-.17,-.45],[.4,-.45],[-.4,-.45],[.6,-.6],[-.6,-.6],[.6,-.6],[-.6,-.6],[.6,-.6],[-.6,-.6],[.6,-.6],[-.6,-.6],
    [.1,0],[-.1,0],[.13,.42],[-.13,.42],[.15,.82],[-.15,.82],[.15,.86],[-.15,.86],[.16,.88],[-.16,.88]];
  export const loadPoseModel = async () => ({ close() {}, detectForVideo(video) {
    if (video.videoWidth < 200) throw new Error('The picture was not cropped to the player');
    for (const until = performance.now() + 120; performance.now() < until;); // a slow computer
    const swing = Math.sin(performance.now() / 160) * .15;
    const world = [1, -1].map(way => pose.map(([x, y], i) => ({ x, y: i > 12 && i < 23 ? y + way * swing * Math.sign(x) : y, z: i === 0 || i > 30 ? -.12 : 0, visibility: 1 })));
    // She is on the left in red. He is on the right in blue, and taller.
    return { worldLandmarks: world, landmarks: world.map((w, n) => w.map(p => ({ ...p, x: .26 + n * .48 + p.x / 5, y: .5 + p.y * (.4 + n * .08) }))) };
  } });
`;

test('a link becomes the dance from its video, and opens at once the next time', async ({ page, context }) => {
  test.setTimeout(240_000);
  if (local) await context.route('https://cdn.jsdelivr.net/pyodide/**', route => {
    const name = new URL(route.request().url()).pathname.split('/').at(-1)!;
    const type = /js$/.test(name) ? 'text/javascript' : name.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream';
    return route.fulfill({ body: readFileSync(`${local}/${name}`), contentType: type, headers: { 'Access-Control-Allow-Origin': '*' } });
  });
  await context.route('https://www.youtube.com/**', route => route.request().url().includes('iframe_api')
    ? route.fulfill({ contentType: 'text/javascript', body: player }) : route.fulfill({ contentType: 'text/html', body: '' }));
  await page.route('**/src/engine/poseModel.ts*', route => route.fulfill({ contentType: 'text/javascript', body: tracker }));
  await page.goto('/');
  const copy = async () => {
    await page.getByRole('button', { name: 'Add song' }).click();
    await page.getByLabel('Video link').fill('https://youtu.be/abcdefghijk');
    await page.getByRole('button', { name: 'Copy this dance' }).click();
  };
  await copy();
  // Whichever comes first: the dance, or the reason there is none.
  await expect(page.locator('.studio-error').or(page.getByText('Steps from the video'))).toBeVisible({ timeout: 180_000 });
  await expect(page.locator('.studio-error')).toHaveCount(0);
  expect(await page.evaluate(() => (window as unknown as { rates: number[] }).rates), 'a slow computer looks twice').toEqual([1, .5, 1]);
  await expect(page.locator('.song strong')).toHaveText('Test video');
  await expect(page.locator('.studio-notice')).toContainText(/Two dancers found.*Copied [1-9]/);
  await expect(page.getByText('Steps from the video')).toBeVisible();
  const bpm = parseFloat(await page.locator('.song-tempo').innerText());
  expect(Math.abs(bpm - 120)).toBeLessThan(3);
  await page.screenshot({ path: 'test-results/copied.png' });

  // Both leads are on stage, and one press learns the other one's steps.
  const red = page.getByRole('button', { name: /Shorter, in red/ }), blue = page.getByRole('button', { name: /Taller, in blue/ });
  await expect(red.or(blue).and(page.locator('[aria-pressed=true]'))).toHaveCount(1);
  const other = await red.getAttribute('aria-pressed') === 'true' ? blue : red;
  await other.click();
  await expect(other).toHaveAttribute('aria-pressed', 'true');

  // Making up new steps is a separate choice, and the video's steps stay one press away.
  await page.getByText('Show new steps for this song').click();
  await page.getByRole('button', { name: 'New steps', exact: true }).click();
  await page.getByRole('button', { name: 'Back to the video’s steps' }).click({ timeout: 90_000 });
  await expect(page.getByText('Steps from the video')).toBeVisible();

  await page.reload();
  await copy();
  await expect(page.getByText('Steps from the video')).toBeVisible({ timeout: 60_000 });
  await expect(red).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { plays?: number }).plays)).toBeUndefined();
});
