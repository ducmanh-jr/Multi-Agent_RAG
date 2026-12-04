/**
 * Antigravity Winter Frost & Snowfall Effect for MaX2 Input Dock
 * - Organic asymmetric snow cap ridge along the top edge of .input-dock-mono
 * - Crisp localized corner frost crystals & micro ice speckles inside .input-dock-mono
 * - Localized pale-blue snowfall directly above .input-dock-mono that lands, holds briefly, and melts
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
  let ridgePoints = [];
  let snowCapWidth = 0;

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
    snowCapWidth = w;

    const ctx = snowCapCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const rand = mulberry32(20261204);
    const pts = [];
    const step = 7;
    for (let x = 0; x <= w; x += step) {
      const edgeT = Math.min(x / 32, (w - x) / 32, 1);
      const wave =
        Math.sin(x * 0.042) * 1.6 +
        Math.sin(x * 0.115 + 1.2) * 1.05 +
        Math.sin(x * 0.27 + 0.4) * 0.6 +
        (rand() - 0.5) * 1.4;
      const ridgeY = h - 1.2 - Math.max(1.0, (4.6 + wave) * edgeT);
      pts.push({ x, y: Math.max(1.0, Math.min(h - 1.5, ridgeY)) });
    }
    if (pts[pts.length - 1].x < w) {
      pts.push({ x: w, y: h - 1.2 });
    }
    ridgePoints = pts;

    ctx.beginPath();
    ctx.moveTo(0, h);
    ctx.lineTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.lineTo(w, h);
    ctx.closePath();

    const fillGrad = ctx.createLinearGradient(0, 0, 0, h);
    fillGrad.addColorStop(0, "rgba(191, 219, 254, 0.94)");
    fillGrad.addColorStop(0.55, "rgba(224, 242, 254, 0.88)");
    fillGrad.addColorStop(1, "rgba(255, 255, 255, 0.96)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.strokeStyle = "rgba(96, 165, 250, 0.88)";
    ctx.lineWidth = 1.25;
    ctx.lineCap = "round";
    ctx.stroke();
  }

  function getRidgeClientY(clientX, dockRect) {
    const capLeft = dockRect.left + 18;
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - capLeft));
    let localY = 6;
    if (ridgePoints.length > 0) {
      const idx = Math.min(ridgePoints.length - 1, Math.max(0, Math.round(relX / 7)));
      localY = ridgePoints[idx].y;
    }
    // .winter-snow-cap is positioned at top: -11px relative to .input-dock-mono
    return dockRect.top - 11 + localY;
  }

  function drawBranch(ctx, x, y, angle, len, depth, rand, alpha) {
    if (depth <= 0 || len < 2.2) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = `rgba(96, 165, 250, ${alpha.toFixed(3)})`;
    ctx.lineWidth = Math.max(0.5, depth * 0.3);
    ctx.stroke();

    if (depth >= 2) {
      const midX = x + (x2 - x) * 0.52;
      const midY = y + (y2 - y) * 0.52;
      const spread = 0.5 + rand() * 0.18;
      drawBranch(ctx, midX, midY, angle - spread, len * 0.5, depth - 1, rand, alpha * 0.82);
      drawBranch(ctx, midX, midY, angle + spread, len * 0.5, depth - 1, rand, alpha * 0.82);
    }
    drawBranch(ctx, x2, y2, angle + (rand() - 0.5) * 0.14, len * 0.72, depth - 1, rand, alpha * 0.88);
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

    // Crisp bottom-left crystalline frost fronds (tight localized corner)
    const blAngles = [-1.28, -0.88, -0.52, -0.22];
    blAngles.forEach((ang, idx) => {
      drawBranch(ctx, 3 + idx * 5, h - 2, ang, 26 + rand() * 14, 3, rand, 0.44 - idx * 0.04);
    });

    // Crisp top-right & right-edge crystalline frost fronds
    const trAngles = [2.42, 2.02, 1.68, 2.78];
    trAngles.forEach((ang, idx) => {
      drawBranch(ctx, w - 3 - idx * 6, 4 + idx * 4, ang, 28 + rand() * 16, 3, rand, 0.48 - idx * 0.04);
    });
    drawBranch(ctx, w - 2, h - 4, -2.35, 24, 3, rand, 0.42);

    // Dense micro ice-speckles tightly localized in bottom-left and right corners
    for (let i = 0; i < 240; i++) {
      const isRight = rand() > 0.38;
      const px = isRight ? w - Math.pow(rand(), 2.1) * 135 : Math.pow(rand(), 2.1) * 110;
      const py = isRight ? rand() * h : h - Math.pow(rand(), 1.8) * (h * 0.72);
      const r = 0.55 + rand() * 1.15;
      const alpha = 0.24 + rand() * 0.36;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(96, 165, 250, ${alpha.toFixed(3)})`;
      ctx.fill();
    }
  }

  // Localized snowfall in a compact ~155px zone directly above .input-dock-mono
  let vw = window.innerWidth;
  let vh = window.innerHeight;
  const flakes = [];
  const FLAKE_COUNT = 26;
  const ZONE_HEIGHT = 155;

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
    const dockRect = dockEl.getBoundingClientRect();
    const left = dockRect.width > 0 ? dockRect.left + 20 : vw * 0.25;
    const span = dockRect.width > 40 ? dockRect.width - 40 : vw * 0.5;
    const topBase = dockRect.width > 0 ? dockRect.top - ZONE_HEIGHT : vh - 260;
    const yStart = randomY ? topBase + Math.random() * (ZONE_HEIGHT - 10) : topBase - Math.random() * 25;

    return {
      x: left + Math.random() * span,
      y: yStart,
      r: 1.2 + Math.random() * 1.65,
      vy: 0.36 + Math.random() * 0.44,
      vx: (Math.random() - 0.5) * 0.2,
      swayOffset: Math.random() * Math.PI * 2,
      baseAlpha: 0.55 + Math.random() * 0.38,
      alpha: 0.7,
      phase: "falling", // "falling" -> "resting" -> "melting"
      holdTimer: 0,
      meltTimer: 0,
    };
  }

  for (let i = 0; i < FLAKE_COUNT; i++) {
    flakes.push(spawnFlake(true));
  }

  let lastTs = performance.now();
  let tick = 0;

  function animateSnow(now) {
    if (!enabled || prefersReduced) return;
    const dt = Math.min(0.05, Math.max(0.008, (now - lastTs) / 1000));
    lastTs = now;
    tick += dt * 1.2;

    const ctx = snowCanvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);

    const dockRect = dockEl.getBoundingClientRect();
    const hasDock = dockRect.width > 0 && dockRect.height > 0;
    if (!hasDock) {
      rafId = requestAnimationFrame(animateSnow);
      return;
    }

    const zoneTop = dockRect.top - ZONE_HEIGHT;

    for (let i = 0; i < flakes.length; i++) {
      const f = flakes[i];

      if (f.phase === "falling") {
        f.y += f.vy * (dt * 60);
        f.x += (f.vx + Math.sin(tick + f.swayOffset) * 0.16) * (dt * 60);

        // Soft fade-in at top of localized zone
        const enterRatio = Math.max(0, Math.min(1, (f.y - zoneTop) / 28));
        f.alpha = f.baseAlpha * enterRatio;

        const targetY = getRidgeClientY(f.x, dockRect);
        if (f.y >= targetY) {
          f.y = targetY;
          f.phase = "resting";
          f.alpha = Math.min(0.95, f.baseAlpha + 0.15);
          f.holdTimer = 1.3 + Math.random() * 1.4; // Hold visibly on ridge for 1.3-2.7s
        } else if (f.x < dockRect.left + 8 || f.x > dockRect.right - 8 || f.y > dockRect.bottom) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      } else if (f.phase === "resting") {
        f.holdTimer -= dt;
        // Keep pinned to ridge if dock moves
        f.y = getRidgeClientY(f.x, dockRect);
        if (f.holdTimer <= 0) {
          f.phase = "melting";
          f.meltTimer = 0.75;
        }
      } else if (f.phase === "melting") {
        f.meltTimer -= dt;
        f.y = getRidgeClientY(f.x, dockRect) + (0.75 - Math.max(0, f.meltTimer)) * 1.5;
        f.alpha = Math.max(0, f.baseAlpha * (f.meltTimer / 0.75));
        if (f.meltTimer <= 0) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      }

      if (f.alpha > 0.02) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(96, 165, 250, ${f.alpha.toFixed(3)})`;
        ctx.fill();
      }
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
        lastTs = performance.now();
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
