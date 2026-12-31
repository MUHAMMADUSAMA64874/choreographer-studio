import { expect, test } from '@playwright/test';

test.beforeEach(async ({page, baseURL}) => {
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (!baseURL || url.origin !== new URL(baseURL).origin) return route.abort();
    return route.continue();
  });
  await page.goto('/');
  await expect(page.getByRole('button', {name: 'Play choreography'})).toBeEnabled();
});

test('keyboard navigation browses the routine without seeking or auto-playing', async ({page}) => {
  const scrub = page.getByRole('slider', { name: 'Timeline position' });
  await page.getByRole('link', {name: 'Skip to playback'}).press('Enter');
  await expect(scrub).toBeFocused();
  await scrub.press('Shift+ArrowUp');
  await expect(scrub).toHaveValue('5');
  await scrub.press('ArrowDown');
  await expect(scrub).toHaveValue('4');
  const rows = page.locator('.step-row');
  await expect(page.locator('.step-row[tabindex="0"]')).toHaveCount(1);
  await rows.nth(1).focus();
  for (const [key, index] of [['End', 3], ['Home', 0], ['ArrowDown', 1], ['ArrowUp', 0]] as const) {
    await page.keyboard.press(key);
    await expect(rows.nth(index)).toBeFocused();
    await expect(scrub).toHaveValue('4');
  }
  await page.keyboard.press('Tab');
  await expect(scrub).toBeFocused();
  await expect(page.getByRole('button', {name: 'Play choreography'})).toBeVisible();
});

test('compact controls have accessible names and stay inside the screen', async ({page}) => {
  for (const width of [320, 375, 390, 430, 700, 821, 1024]) {
    await page.setViewportSize({width, height: 740});
    await expect(page.getByRole('button', {name: 'Export video'})).toBeVisible();
    const clipped = await page.locator('.tools button, .stage-tools button, .player button, .player select')
      .evaluateAll(elements => elements.filter(e => {
        const r = e.getBoundingClientRect();
        if (!r.width) return false;
        const area = e.closest('.stage, .player, .masthead')!.getBoundingClientRect();
        return r.left < area.left - 1 || r.right > area.right + 1 || r.width < 24 || r.height < 24;
      }).map(e => e.getAttribute('aria-label') || e.textContent));
    expect(clipped, 'viewport ' + width).toEqual([]);
  }
});

