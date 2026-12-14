export function scope(canvas) {
  const ctx = canvas.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const levels = [0, 0];
  const colors = ['#7bffcd', '#ffb47e'];
  let last = 0;
  let time = 0;
  let live = false;
  function draw(side, w, h, mid) {
    const t = time * (live ? 2.2 : 0.67) + side * 2;
    const amp = h * (0.172 + 0.1 * levels[side]);
    ctx.strokeStyle = colors[side];
    for (let line = 0; line < 32; line++) {
      const d = line / 31;
      ctx.beginPath();
      for (let i = 0; i <= w + 3; i += 3) {
        const x = side ? 1 - i / w : i / w;
        const center = 0.325 + 0.036 * Math.cos(t);
        const env = Math.exp(-22 * (x - center) ** 2) + 0.32 * Math.exp(-62 * (x - 0.62) ** 2);
        const phase = (x - center) * 19 + t + 1.9 * d;
        const y =
          Math.sin(phase) * 0.72 +
          0.33 * Math.sin(x * 34 - t * 0.6 + d * 3) +
          0.18 * Math.cos(phase * 2 + d * 2);
        ctx.lineTo(i, mid + (side ? -1 : 1) * amp * env * y);
      }
      ctx.lineWidth = line === 0 ? 1.65 : 1;
      ctx.globalAlpha = line === 0 ? 0.85 : 0.06 + 0.21 * (1 - d) ** 3;
      ctx.stroke();
    }
  }
  function paint(now) {
    requestAnimationFrame(paint);
    if (now - last < (live ? 40 : 90)) return;
    if (!reduced.matches) time += Math.min(100, now - last) / 1000;
    last = now;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const scale = Math.min(2, devicePixelRatio);
    if (canvas.width !== w * scale || canvas.height !== h * scale) {
      canvas.width = w * scale;
      canvas.height = h * scale;
      ctx.scale(scale, scale);
    }
    const mid = h * 0.405;
    ctx.clearRect(0, 0, w, h);
    const wash = ctx.createRadialGradient(0.5 * w, mid, 0, 0.5 * w, mid, w * 0.65);
    wash.addColorStop(0, '#1c413c');
    wash.addColorStop(1, '#0b211f');
    ctx.fillStyle = wash;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#cfffe921';
    for (let i = 12; i < w; i += 16)
      for (let j = mid - 80; j <= mid + 80; j += 16) ctx.fillRect(i, j, 1, 1);
    ctx.globalCompositeOperation = 'lighter';
    for (let side = 0; side < 2; side++) {
      draw(side, w, h, mid);
      levels[side] *= 0.82;
    }
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
  }
  requestAnimationFrame(paint);
  return {
    active(value) {
      live = value;
    },
    signal(side, value) {
      levels[side] = Math.min(1, Math.max(levels[side], value));
    },
  };
}
