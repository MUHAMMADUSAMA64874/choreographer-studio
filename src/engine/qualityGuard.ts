/** Decide when the 3D stage should get lighter (-1) or sharper (+1). Feed it each frame's length in seconds. */
export function createQualityGuard() {
  let total = 0, frames = 0, calm = 0, raises = 2;
  return (dt: number): -1 | 0 | 1 => {
    // A covered or background window is drawn about once a second. That says nothing about the GPU.
    if (dt > .3) { total = frames = 0; return 0; }
    total += dt;
    frames++;
    if (total < 1.5) return 0;
    const rate = frames / total;
    total = frames = 0;
    if (rate < 36) { calm = 0; return -1; }
    calm = rate > 55 ? calm + 1 : 0;
    // Try the next level after 15 smooth seconds, at most twice, so quality never flickers.
    if (calm >= 10 && raises > 0) { calm = 0; raises--; return 1; }
    return 0;
  };
}
