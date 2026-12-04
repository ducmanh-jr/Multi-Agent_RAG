/**
 * Antigravity Winter Frost & Snowfall Effect for MaX2 Input Dock
 * - Organic asymmetric snow cap ridge along the top edge of .input-dock-mono
 * - Delicate corner frost crystals & micro ice speckles inside .input-dock-mono
 * - Gentle pale-blue snowfall particles that melt softly on the dock ridge
 * - Zero impact on pointer/keyboard events (pointer-events: none)
 */
(function () {
  const STORAGE_KEY = "researchdesk_winter_frost";
  const snowCanvas = document.getElementById("winter-snow-canvas");
  const snowCapCanvas = document.getElementById("winterSnowCap");
  const frostCanvas = document.getElementById("winterFrostCrystals");
  const toggleBtn = document.getElementById("winterFrostToggleBtn");
  const dockEl = document.querySelector(".input-dock-mono");

  if (!snowCanvas || !snowCapCanvas || !frostCanvas || !dockEl) return;

  const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let enabled = localStorage.getItem(STORAGE_KEY) !== "0";
  let rafId = null;

  // Deterministic PRNG so crystal/ridge geometry stays crisp and stable across resizes
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function drawSnowCap() {
    const rect = snowCapCanvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width));
    const h = Math.max(12, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    snowCapCanvas.width = Math.round(w * dpr);
    snowCapCanvas.height = Math.round(h * dpr);

    const ctx = snowCapCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const rand = mulberry32(20261204);
    const pts = [];
    const step = 7;
    for (let x = 0; x <= w; x += step) {
      const edgeT = Math.min(x / 36, (w - x) / 36, 1);
      const wave =
        Math.sin(x * 0.042) * 1.45 +
        Math.sin(x * 0.115 + 1.2) * 0.95 +
        Math.sin(x * 0.27 + 0.4) * 0.55 +
        (rand() - 0.5) * 1.3;
      const ridgeY = h - 1.2 - Math.max(1.0, (4.2 + wave) * edgeT);
      pts.push({ x, y: Math.max(1.2, Math.min(h - 1.5, ridgeY)) });
    }
    if (pts[pts.length - 1].x < w) {
      pts.push({ x: w, y: h - 1.2 });
    }

    // Soft translucent snow body
    ctx.beginPath();
    ctx.moveTo(0, h);
    ctx.lineTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      const mx = (prev.x + cur.x) * 0.5;
      const my = (prev.y + cur.y) * 0.5;
      ctx.quadraticCurveTo(prev.x, prev.y, mx, my);
    }
    ctx.lineTo(w, h);
    ctx.closePath();

    const fillGrad = ctx.createLinearGradient(0, 0, 0, h);
    fillGrad.addColorStop(0, "rgba(219, 234, 254, 0.88)");
    fillGrad.addColorStop(0.55, "rgba(239, 246, 255, 0.78)");
    fillGrad.addColorStop(1, "rgba(255, 255, 255, 0.92)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Crisp thin icy upper rim
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.strokeStyle = "rgba(147, 197, 253, 0.82)";
    ctx.lineWidth = 1.15;
    ctx.lineCap = "round";
    ctx.stroke();
  }

  function drawBranch(ctx, x, y, angle, len, depth, rand, alpha) {
    if (depth <= 0 || len < 2.2) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = `rgba(125, 179, 240, ${alpha.toFixed(3)})`;
    ctx.lineWidth = Math.max(0.45, depth * 0.28);
    ctx.stroke();

    // Side crystalline barbs
    if (depth >= 2) {
      const midX = x + (x2 - x) * 0.55;
      const midY = y + (y2 - y) * 0.55;
      const spread = 0.52 + rand() * 0.18;
      drawBranch(ctx, midX, midY, angle - spread, len * 0.48, depth - 1, rand, alpha * 0.78);
      drawBranch(ctx, midX, midY, angle + spread, len * 0.48, depth - 1, rand, alpha * 0.78);
    }
    drawBranch(ctx, x2, y2, angle + (rand() - 0.5) * 0.16, len * 0.7, depth - 1, rand, alpha * 0.85);
  }

  function drawFrostCrystals() {
    const rect = dockEl.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(80, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    frostCanvas.width = Math.round(w * dpr);
    frostCanvas.height = Math.round(h * dpr);

    const ctx = frostCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const rand = mulberry32(908172);
    ctx.lineCap = "round";

    // Bottom-left crystalline frost fronds
    const blAngles = [-1.25, -0.82, -0.45, -0.18];
    blAngles.forEach((ang, idx) => {
      drawBranch(ctx, 4 + idx * 5, h - 3, ang, 24 + rand() * 16, 3, rand, 0.24 - idx * 0.02);
    });

    // Top-right & right-edge crystalline frost fronds
    const trAngles = [2.45, 2.05, 1.72, 2.82];
    trAngles.forEach((ang, idx) => {
      drawBranch(ctx, w - 4 - idx * 7, 4 + idx * 4, ang, 26 + rand() * 18, 3, rand, 0.26 - idx * 0.02);
    });
    drawBranch(ctx, w - 3, h - 6, -2.35, 22, 3, rand, 0.22);

    // Fine frost dust speckles concentrated near corners
    for (let i = 0; i < 150; i++) {
      const isRight = rand() > 0.42;
      const px = isRight ? w - Math.pow(rand(), 1.8) * 165 : Math.pow(rand(), 1.8) * 135;
      const py = isRight ? rand() * h : h - Math.pow(rand(), 1.5) * (h * 0.85);
      const r = 0.5 + rand() * 1.1;
      const alpha = 0.14 + rand() * 0.24;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(147, 197, 253, ${alpha.toFixed(3)})`;
      ctx.fill();
    }
  }

  // Gentle snowfall particles falling toward the input dock
  let vw = window.innerWidth;
  let vh = window.innerHeight;
  const flakes = [];
  const FLAKE_COUNT = 34;

  function resizeSnowCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    vw = window.innerWidth;
    vh = window.innerHeight;
    snowCanvas.width = Math.round(vw * dpr);
    snowCanvas.height = Math.round(vh * dpr);
    const ctx = snowCanvas.getContext("2d");
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function spawnFlake(randomY) {
    return {
      x: Math.random() * vw,
      y: randomY ? Math.random() * vh : -10 - Math.random() * 60,
      r: 1.1 + Math.random() * 1.7,
      vy: 0.32 + Math.random() * 0.48,
      vx: (Math.random() - 0.5) * 0.22,
      swayOffset: Math.random() * Math.PI * 2,
      alpha: 0.38 + Math.random() * 0.44,
    };
  }

  for (let i = 0; i < FLAKE_COUNT; i++) {
    flakes.push(spawnFlake(true));
  }

  let tick = 0;
  function animateSnow() {
    if (!enabled || prefersReduced) return;
    tick += 0.015;
    const ctx = snowCanvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);

    const dockRect = dockEl.getBoundingClientRect();
    const hasDock = dockRect.width > 0 && dockRect.height > 0;

    for (let i = 0; i < flakes.length; i++) {
      const f = flakes[i];
      f.y += f.vy;
      f.x += f.vx + Math.sin(tick + f.swayOffset) * 0.18;

      if (hasDock && f.x >= dockRect.left + 12 && f.x <= dockRect.right - 12 && f.y >= dockRect.top - 4 && f.y <= dockRect.top + 8) {
        // Softly melt onto the snow cap ridge
        Object.assign(f, spawnFlake(false));
        continue;
      }
      if (f.y > vh + 12 || f.x < -12 || f.x > vw + 12) {
        Object.assign(f, spawnFlake(false));
        continue;
      }

      ctx.beginPath();
      ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(147, 197, 253, ${f.alpha.toFixed(3)})`;
      ctx.fill();
    }
    rafId = requestAnimationFrame(animateSnow);
  }

  function applyState() {
    document.body.classList.toggle("winter-frost-off", !enabled);
    if (toggleBtn) toggleBtn.classList.toggle("active", enabled);
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (enabled) {
      drawSnowCap();
      drawFrostCrystals();
      if (!prefersReduced) {
        rafId = requestAnimationFrame(animateSnow);
      }
    } else {
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      enabled = !enabled;
      try { localStorage.setItem(STORAGE_KEY, enabled ? "1" : "0"); } catch (_) {}
      applyState();
    });
  }

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (enabled) {
        drawSnowCap();
        drawFrostCrystals();
      }
    });
    ro.observe(dockEl);
  }

  window.addEventListener("resize", () => {
    resizeSnowCanvas();
    if (enabled) {
      drawSnowCap();
      drawFrostCrystals();
    }
  });

  resizeSnowCanvas();
  applyState();
})();
