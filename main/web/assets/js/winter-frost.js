/**
 * Antigravity Winter Frost & Snowfall Effect for MaX2 Input Dock
 * - Organic rolling snowdrift mounds along the top edge of .input-dock-mono
 * - Uniform soft pale-ice-blue palette matching falling snow particles
 * - Slow, gentle accumulation: each melted snowflake raises its local mound imperceptibly
 * - Crisp localized corner frost crystals & micro ice speckles inside .input-dock-mono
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

  const STEP_PX = 6;
  const MAX_MOUND_HEIGHT = 18.5;
  let snowCapWidth = 0;
  let snowCapHeight = 24;
  let snowHeights = [];
  let targetSnowHeights = [];
  let capNeedsRedraw = true;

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

  function initSnowHeights(w) {
    const count = Math.max(20, Math.ceil(w / STEP_PX) + 1);
    const rand = mulberry32(20261204);
    const nextTargets = new Array(count);
    for (let i = 0; i < count; i++) {
      const x = i * STEP_PX;
      const edgeT = Math.min(x / 34, (w - x) / 34, 1);
      // Organic rolling hills (varied wavelengths, never flat-clipped)
      const hill =
        Math.sin(x * 0.022 + 0.5) * 1.15 +
        Math.sin(x * 0.058 + 1.9) * 0.85 +
        Math.sin(x * 0.135 + 0.3) * 0.45 +
        (rand() - 0.5) * 0.45;
      const baseH = Math.max(1.2, (3.2 + hill) * edgeT);
      // Preserve accumulated growth on resize if lengths match closely
      if (targetSnowHeights.length > 2) {
        const oldIdx = Math.min(targetSnowHeights.length - 1, Math.round((i / (count - 1)) * (targetSnowHeights.length - 1)));
        nextTargets[i] = Math.max(baseH, targetSnowHeights[oldIdx]);
      } else {
        nextTargets[i] = baseH;
      }
    }
    targetSnowHeights = nextTargets;
    if (snowHeights.length !== count) {
      snowHeights = nextTargets.slice();
    }
    capNeedsRedraw = true;
  }

  function resizeSnowCap() {
    const rect = snowCapCanvas.getBoundingClientRect();
    const w = Math.max(120, Math.round(rect.width));
    const h = Math.max(20, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    snowCapCanvas.width = Math.round(w * dpr);
    snowCapCanvas.height = Math.round(h * dpr);
    snowCapWidth = w;
    snowCapHeight = h;
    initSnowHeights(w);
  }

  function addSnowDepositAt(clientX, dockRect) {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const capLeft = dockRect.left + 16;
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - capLeft));
    const centerIdx = Math.round(relX / STEP_PX);
    // Gentle Gaussian spread across neighbors so mounds rise smoothly & organically
    const radius = 5;
    const peakGain = 0.24;
    for (let d = -radius; d <= radius; d++) {
      const idx = centerIdx + d;
      if (idx <= 1 || idx >= targetSnowHeights.length - 2) continue;
      const x = idx * STEP_PX;
      const edgeT = Math.min(x / 34, (snowCapWidth - x) / 34, 1);
      const weight = Math.exp(-(d * d) / (2 * 2.2 * 2.2));
      const nextVal = targetSnowHeights[idx] + peakGain * weight * edgeT;
      targetSnowHeights[idx] = Math.min(MAX_MOUND_HEIGHT * edgeT, nextVal);
    }
    capNeedsRedraw = true;
  }

  function drawSnowCap() {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const w = snowCapWidth;
    const h = snowCapHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = snowCapCanvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const baselineY = h - 1.5;
    const pts = [];
    for (let i = 0; i < snowHeights.length; i++) {
      const x = Math.min(w, i * STEP_PX);
      const y = Math.max(1.5, baselineY - snowHeights[i]);
      pts.push({ x, y });
    }

    ctx.beginPath();
    ctx.moveTo(0, baselineY);
    ctx.lineTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.lineTo(w, baselineY);
    ctx.closePath();

    // Soft, nearly uniform pale-ice-blue fill matching the falling snowflakes
    const fillGrad = ctx.createLinearGradient(0, 0, 0, baselineY);
    fillGrad.addColorStop(0, "rgba(191, 219, 254, 0.62)");
    fillGrad.addColorStop(0.65, "rgba(210, 231, 254, 0.58)");
    fillGrad.addColorStop(1, "rgba(224, 240, 255, 0.66)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

    // Subtle soft pale-blue outline (harmonized with fill, not harsh)
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const cur = pts[i];
      ctx.quadraticCurveTo(prev.x, prev.y, (prev.x + cur.x) * 0.5, (prev.y + cur.y) * 0.5);
    }
    ctx.strokeStyle = "rgba(147, 197, 253, 0.72)";
    ctx.lineWidth = 1.1;
    ctx.lineCap = "round";
    ctx.stroke();

    // Soft bottom edge matching the pale ice-blue tone
    ctx.beginPath();
    ctx.moveTo(4, baselineY);
    ctx.lineTo(w - 4, baselineY);
    ctx.strokeStyle = "rgba(147, 197, 253, 0.45)";
    ctx.lineWidth = 0.9;
    ctx.stroke();
  }

  function getRidgeClientY(clientX, dockRect) {
    const capLeft = dockRect.left + 16;
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - capLeft));
    let moundH = 3.0;
    if (snowHeights.length > 0) {
      const idx = Math.min(snowHeights.length - 1, Math.max(0, Math.round(relX / STEP_PX)));
      moundH = snowHeights[idx];
    }
    // .winter-snow-cap top is -22px, baselineY is (snowCapHeight - 1.5)
    return dockRect.top - 22 + (snowCapHeight - 1.5 - moundH);
  }

  function drawBranch(ctx, x, y, angle, len, depth, rand, alpha) {
    if (depth <= 0 || len < 2.2) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = `rgba(125, 179, 240, ${alpha.toFixed(3)})`;
    ctx.lineWidth = Math.max(0.5, depth * 0.28);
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

    const blAngles = [-1.28, -0.88, -0.52, -0.22];
    blAngles.forEach((ang, idx) => {
      drawBranch(ctx, 3 + idx * 5, h - 2, ang, 26 + rand() * 14, 3, rand, 0.36 - idx * 0.03);
    });

    const trAngles = [2.42, 2.02, 1.68, 2.78];
    trAngles.forEach((ang, idx) => {
      drawBranch(ctx, w - 3 - idx * 6, 4 + idx * 4, ang, 28 + rand() * 16, 3, rand, 0.4 - idx * 0.03);
    });
    drawBranch(ctx, w - 2, h - 4, -2.35, 24, 3, rand, 0.34);

    for (let i = 0; i < 240; i++) {
      const isRight = rand() > 0.38;
      const px = isRight ? w - Math.pow(rand(), 2.1) * 135 : Math.pow(rand(), 2.1) * 110;
      const py = isRight ? rand() * h : h - Math.pow(rand(), 1.8) * (h * 0.72);
      const r = 0.55 + rand() * 1.15;
      const alpha = 0.2 + rand() * 0.32;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(125, 179, 240, ${alpha.toFixed(3)})`;
      ctx.fill();
    }
  }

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
    const yStart = randomY ? topBase + Math.random() * (ZONE_HEIGHT - 12) : topBase - Math.random() * 25;

    return {
      x: left + Math.random() * span,
      y: yStart,
      r: 1.2 + Math.random() * 1.65,
      vy: 0.36 + Math.random() * 0.44,
      vx: (Math.random() - 0.5) * 0.2,
      swayOffset: Math.random() * Math.PI * 2,
      baseAlpha: 0.48 + Math.random() * 0.34,
      alpha: 0.6,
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

    // Smoothly interpolate snowdrift heights toward accumulated targets
    let anyMoved = false;
    for (let j = 0; j < snowHeights.length; j++) {
      const diff = targetSnowHeights[j] - snowHeights[j];
      if (Math.abs(diff) > 0.005) {
        snowHeights[j] += diff * Math.min(1, dt * 2.5);
        anyMoved = true;
      }
    }
    if (anyMoved || capNeedsRedraw) {
      capNeedsRedraw = false;
      drawSnowCap();
    }

    const zoneTop = dockRect.top - ZONE_HEIGHT;

    for (let i = 0; i < flakes.length; i++) {
      const f = flakes[i];

      if (f.phase === "falling") {
        f.y += f.vy * (dt * 60);
        f.x += (f.vx + Math.sin(tick + f.swayOffset) * 0.16) * (dt * 60);

        const enterRatio = Math.max(0, Math.min(1, (f.y - zoneTop) / 28));
        f.alpha = f.baseAlpha * enterRatio;

        const targetY = getRidgeClientY(f.x, dockRect);
        if (f.y >= targetY) {
          f.y = targetY;
          f.phase = "resting";
          f.alpha = Math.min(0.88, f.baseAlpha + 0.12);
          f.holdTimer = 1.1 + Math.random() * 1.2;
        } else if (f.x < dockRect.left + 8 || f.x > dockRect.right - 8 || f.y > dockRect.bottom) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      } else if (f.phase === "resting") {
        f.holdTimer -= dt;
        f.y = getRidgeClientY(f.x, dockRect);
        if (f.holdTimer <= 0) {
          f.phase = "melting";
          f.meltTimer = 0.7;
          // As the flake melts into the ridge, gently raise the local snow mound
          addSnowDepositAt(f.x, dockRect);
        }
      } else if (f.phase === "melting") {
        f.meltTimer -= dt;
        f.y = getRidgeClientY(f.x, dockRect) + (0.7 - Math.max(0, f.meltTimer)) * 1.2;
        f.alpha = Math.max(0, f.baseAlpha * (f.meltTimer / 0.7));
        if (f.meltTimer <= 0) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      }

      if (f.alpha > 0.02) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(147, 197, 253, ${f.alpha.toFixed(3)})`;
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
      resizeSnowCap();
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
        resizeSnowCap();
        drawSnowCap();
        drawFrostCrystals();
      }
    });
    ro.observe(dockEl);
  }

  window.addEventListener("resize", () => {
    resizeSnowCanvas();
    if (enabled) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
    }
  });

  resizeSnowCanvas();
  applyState();
})();
