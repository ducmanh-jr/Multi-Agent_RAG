/**
 * Antigravity Winter Frost & Snowfall Effect for MaX2 Input Dock
 * - 4-state cycle button: 1 (Light) -> 2 (Faster) -> 3 (Heavy Blizzard) -> 0 (Off)
 * - Organic rolling snowdrifts with 1D avalanche relaxation & side spill-off clumps
 * - Interactive mouse snow-plow: moving cursor across the ridge sweeps snow sideways/down & clears it
 * - Zero impact on pointer/keyboard events (pointer-events: none)
 */
(function () {
  const STORAGE_KEY = "researchdesk_winter_frost_level";
  const snowCanvas = document.getElementById("winter-snow-canvas");
  const snowCapCanvas = document.getElementById("winterSnowCap");
  const frostCanvas = document.getElementById("winterFrostCrystals");
  const toggleBtn = document.getElementById("winterFrostToggleBtn");
  const levelBadge = document.getElementById("winterLevelBadge");
  const dockEl = document.querySelector(".input-dock-mono");

  if (!snowCanvas || !snowCapCanvas || !frostCanvas || !dockEl) return;

  const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const SNOW_LEVELS = {
    0: { label: "Tắt hiệu ứng tuyết", count: 0, speedMul: 0, gain: 0, vyBase: 0 },
    1: { label: "Tuyết rơi nhẹ (Mức 1)", count: 24, speedMul: 1.0, gain: 0.22, vyBase: 0.36 },
    2: { label: "Tuyết rơi nhanh (Mức 2)", count: 56, speedMul: 1.85, gain: 0.48, vyBase: 0.68 },
    3: { label: "Tuyết dày & nhanh (Mức 3)", count: 118, speedMul: 2.85, gain: 0.96, vyBase: 1.15 },
  };

  let rawSaved = localStorage.getItem(STORAGE_KEY);
  let level = rawSaved !== null && ["0", "1", "2", "3"].includes(rawSaved) ? parseInt(rawSaved, 10) : 1;
  let rafId = null;

  const STEP_PX = 6;
  const MAX_MOUND_HEIGHT = 20.0;
  let snowCapWidth = 0;
  let snowCapHeight = 24;
  let snowHeights = [];
  let targetSnowHeights = [];
  let capNeedsRedraw = true;

  // Tumbling snow clumps from edge avalanches or mouse snow-plow
  const spillClumps = [];
  const MAX_SPILL_CLUMPS = 90;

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
      const edgeT = Math.min(x / 32, (w - x) / 32, 1);
      const hill =
        Math.sin(x * 0.022 + 0.5) * 1.15 +
        Math.sin(x * 0.058 + 1.9) * 0.85 +
        Math.sin(x * 0.135 + 0.3) * 0.45 +
        (rand() - 0.5) * 0.45;
      const baseH = Math.max(1.2, (3.2 + hill) * edgeT);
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

  function spawnSpillClump(x, y, vx, vy, r) {
    if (spillClumps.length >= MAX_SPILL_CLUMPS) spillClumps.shift();
    spillClumps.push({
      x,
      y,
      vx,
      vy,
      r: r || (0.65 + Math.random() * 0.65),
      alpha: 0.38 + Math.random() * 0.28,
      life: 1.0,
    });
  }

  function addSnowDepositAt(clientX, dockRect) {
    if (!snowHeights.length || snowCapWidth <= 0) return;
    const cfg = SNOW_LEVELS[level] || SNOW_LEVELS[1];
    const capLeft = dockRect.left + 16;
    const relX = Math.max(0, Math.min(snowCapWidth, clientX - capLeft));
    const centerIdx = Math.round(relX / STEP_PX);
    const radius = 5;
    const peakGain = cfg.gain;
    for (let d = -radius; d <= radius; d++) {
      const idx = centerIdx + d;
      if (idx <= 0 || idx >= targetSnowHeights.length - 1) continue;
      const x = idx * STEP_PX;
      const edgeT = Math.min(x / 28, (snowCapWidth - x) / 28, 1);
      const weight = Math.exp(-(d * d) / (2 * 2.2 * 2.2));
      const nextVal = targetSnowHeights[idx] + peakGain * weight * Math.max(0.25, edgeT);
      targetSnowHeights[idx] = Math.min(MAX_MOUND_HEIGHT, nextVal);
    }
    capNeedsRedraw = true;
  }

  // Cellular 1D avalanche relaxation + side spill-off when full
  function relaxAvalanches(dockRect) {
    const n = targetSnowHeights.length;
    if (n < 6) return;
    const slopeLimit = 1.05;
    let changed = false;

    for (let i = 1; i < n - 1; i++) {
      const diffRight = targetSnowHeights[i] - targetSnowHeights[i + 1];
      if (diffRight > slopeLimit) {
        const flow = (diffRight - slopeLimit) * 0.22;
        targetSnowHeights[i] -= flow;
        targetSnowHeights[i + 1] += flow;
        changed = true;
      } else if (diffRight < -slopeLimit) {
        const flow = (-diffRight - slopeLimit) * 0.22;
        targetSnowHeights[i + 1] -= flow;
        targetSnowHeights[i] += flow;
        changed = true;
      }
    }

    // Gentle, sparse slide-off at the left & right rounded edges only when snow actually builds up
    const edgeLimit = 5.5;
    for (let edgeIdx = 0; edgeIdx <= 2; edgeIdx++) {
      if (targetSnowHeights[edgeIdx] > edgeLimit) {
        const spill = (targetSnowHeights[edgeIdx] - edgeLimit) * 0.12;
        targetSnowHeights[edgeIdx] -= spill;
        changed = true;
        if (Math.random() < 0.045) {
          spawnSpillClump(
            dockRect.left + 12 + edgeIdx * 4,
            dockRect.top + 3 + Math.random() * 4,
            -0.18 - Math.random() * 0.22,
            0.18 + Math.random() * 0.25,
            0.65 + Math.random() * 0.6
          );
        }
      }
      const rIdx = n - 1 - edgeIdx;
      if (targetSnowHeights[rIdx] > edgeLimit) {
        const spill = (targetSnowHeights[rIdx] - edgeLimit) * 0.12;
        targetSnowHeights[rIdx] -= spill;
        changed = true;
        if (Math.random() < 0.045) {
          spawnSpillClump(
            dockRect.right - 12 - edgeIdx * 4,
            dockRect.top + 3 + Math.random() * 4,
            0.18 + Math.random() * 0.22,
            0.18 + Math.random() * 0.25,
            0.65 + Math.random() * 0.6
          );
        }
      }
    }

    if (changed) capNeedsRedraw = true;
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

    const fillGrad = ctx.createLinearGradient(0, 0, 0, baselineY);
    fillGrad.addColorStop(0, "rgba(191, 219, 254, 0.64)");
    fillGrad.addColorStop(0.65, "rgba(210, 231, 254, 0.6)");
    fillGrad.addColorStop(1, "rgba(224, 240, 255, 0.68)");
    ctx.fillStyle = fillGrad;
    ctx.fill();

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
  const ZONE_HEIGHT = 165;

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
    const cfg = SNOW_LEVELS[level] || SNOW_LEVELS[1];
    const dockRect = dockEl.getBoundingClientRect();
    const left = dockRect.width > 0 ? dockRect.left + 18 : vw * 0.25;
    const span = dockRect.width > 36 ? dockRect.width - 36 : vw * 0.5;
    const topBase = dockRect.width > 0 ? dockRect.top - ZONE_HEIGHT : vh - 260;
    const yStart = randomY ? topBase + Math.random() * (ZONE_HEIGHT - 12) : topBase - Math.random() * 25;

    return {
      x: left + Math.random() * span,
      y: yStart,
      r: 1.2 + Math.random() * (level === 3 ? 2.1 : 1.65),
      vy: (cfg.vyBase || 0.36) + Math.random() * (0.42 * (cfg.speedMul || 1)),
      vx: (Math.random() - 0.5) * 0.24 * (cfg.speedMul || 1),
      swayOffset: Math.random() * Math.PI * 2,
      baseAlpha: 0.48 + Math.random() * 0.36,
      alpha: 0.6,
      phase: "falling",
      holdTimer: 0,
      meltTimer: 0,
    };
  }

  function syncFlakePool() {
    const targetCount = (SNOW_LEVELS[level] || SNOW_LEVELS[0]).count;
    while (flakes.length < targetCount) {
      flakes.push(spawnFlake(true));
    }
    if (flakes.length > targetCount) {
      flakes.length = targetCount;
    }
  }

  // Interactive mouse snow-plow over the snowdrift ridge
  let lastMouseX = null;
  let lastMouseY = null;
  window.addEventListener("mousemove", (e) => {
    if (level === 0 || !snowHeights.length) return;
    const dockRect = dockEl.getBoundingClientRect();
    if (dockRect.width <= 0) return;

    const mx = e.clientX;
    const my = e.clientY;
    const dx = lastMouseX !== null ? mx - lastMouseX : 0;
    lastMouseX = mx;
    lastMouseY = my;

    if (
      mx >= dockRect.left + 8 &&
      mx <= dockRect.right - 8 &&
      my >= dockRect.top - 26 &&
      my <= dockRect.top + 14
    ) {
      const capLeft = dockRect.left + 16;
      const relX = Math.max(0, Math.min(snowCapWidth, mx - capLeft));
      const centerIdx = Math.round(relX / STEP_PX);
      const pushDir = dx === 0 ? (Math.random() > 0.5 ? 1 : -1) : Math.sign(dx);
      const sweepSpeed = Math.min(18, Math.abs(dx));
      const radius = 4;

      for (let d = -radius; d <= radius; d++) {
        const idx = centerIdx + d;
        if (idx < 0 || idx >= targetSnowHeights.length) continue;
        const current = targetSnowHeights[idx];
        if (current <= 0.6) continue;
        const factor = 1 - Math.abs(d) / (radius + 1);
        const removed = Math.min(current - 0.4, (0.9 + sweepSpeed * 0.14) * factor);
        if (removed <= 0) continue;

        targetSnowHeights[idx] -= removed;
        snowHeights[idx] = Math.max(0.4, snowHeights[idx] - removed * 0.65);

        // Push some snow sideways along the sweep direction
        const pushIdx = idx + pushDir * 4;
        if (pushIdx > 1 && pushIdx < targetSnowHeights.length - 2) {
          targetSnowHeights[pushIdx] = Math.min(MAX_MOUND_HEIGHT, targetSnowHeights[pushIdx] + removed * 0.42);
        }

        // Spawn ultra-fine, delicate snow dust specks that drift softly and vanish
        if (Math.random() < 0.16) {
          const clumpX = capLeft + idx * STEP_PX;
          const clumpY = getRidgeClientY(clumpX, dockRect);
          spawnSpillClump(
            clumpX,
            clumpY,
            pushDir * (0.28 + Math.random() * 0.42) + dx * 0.025,
            0.12 + Math.random() * 0.35,
            0.6 + Math.random() * 0.6
          );
        }
      }
      capNeedsRedraw = true;
    }
  }, { passive: true });

  let lastTs = performance.now();
  let tick = 0;

  function animateSnow(now) {
    if (level === 0 || prefersReduced) return;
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

    relaxAvalanches(dockRect);

    let anyMoved = false;
    for (let j = 0; j < snowHeights.length; j++) {
      const diff = targetSnowHeights[j] - snowHeights[j];
      if (Math.abs(diff) > 0.005) {
        snowHeights[j] += diff * Math.min(1, dt * 3.0);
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
          f.holdTimer = level === 3 ? 0.55 + Math.random() * 0.55 : 1.0 + Math.random() * 1.1;
        } else if (f.x < dockRect.left + 8 || f.x > dockRect.right - 8 || f.y > dockRect.bottom) {
          Object.assign(f, spawnFlake(false));
          continue;
        }
      } else if (f.phase === "resting") {
        f.holdTimer -= dt;
        f.y = getRidgeClientY(f.x, dockRect);
        if (f.holdTimer <= 0) {
          f.phase = "melting";
          f.meltTimer = level === 3 ? 0.45 : 0.65;
          addSnowDepositAt(f.x, dockRect);
        }
      } else if (f.phase === "melting") {
        f.meltTimer -= dt;
        const maxMelt = level === 3 ? 0.45 : 0.65;
        f.y = getRidgeClientY(f.x, dockRect) + (maxMelt - Math.max(0, f.meltTimer)) * 1.2;
        f.alpha = Math.max(0, f.baseAlpha * (f.meltTimer / maxMelt));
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

    // Animate & draw ultra-fine avalanche / mouse-swept wisps drifting gently down & fading
    for (let k = spillClumps.length - 1; k >= 0; k--) {
      const c = spillClumps[k];
      c.vy = Math.min(1.05, c.vy + 0.018 * (dt * 60)); // Very gentle fall
      c.vx *= 0.975;
      c.x += c.vx * (dt * 60);
      c.y += c.vy * (dt * 60);

      // Gently hug outer curved border if near left/right edge
      if (c.y >= dockRect.top && c.y <= dockRect.bottom) {
        if (c.x > dockRect.left + 2 && c.x < dockRect.left + 26) {
          c.vx = Math.min(c.vx, -0.18);
        } else if (c.x < dockRect.right - 2 && c.x > dockRect.right - 26) {
          c.vx = Math.max(c.vx, 0.18);
        }
      }

      if (c.y > dockRect.bottom - 14) {
        c.life -= dt * 2.1;
      } else {
        c.life -= dt * 0.55;
      }

      if (c.life <= 0 || c.y > dockRect.bottom + 40) {
        spillClumps.splice(k, 1);
        continue;
      }

      const drawAlpha = Math.max(0, c.alpha * c.life);
      ctx.beginPath();
      ctx.arc(c.x, c.y, c.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(147, 197, 253, ${drawAlpha.toFixed(3)})`;
      ctx.fill();
    }

    rafId = requestAnimationFrame(animateSnow);
  }

  function applyState() {
    const isOff = level === 0;
    document.body.classList.toggle("winter-frost-off", isOff);
    if (toggleBtn) {
      toggleBtn.classList.toggle("active", !isOff);
      toggleBtn.title = `${(SNOW_LEVELS[level] || SNOW_LEVELS[0]).label} — Bấm để chuyển mức`;
    }
    if (levelBadge) {
      levelBadge.textContent = isOff ? "" : String(level);
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (!isOff) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
      syncFlakePool();
      if (!prefersReduced) {
        lastTs = performance.now();
        rafId = requestAnimationFrame(animateSnow);
      }
    } else {
      flakes.length = 0;
      spillClumps.length = 0;
      const ctx = snowCanvas.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, vw, vh);
    }
  }

  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      // Cycle: 1 -> 2 -> 3 -> 0 (Off) -> 1
      level = (level + 1) % 4;
      try { localStorage.setItem(STORAGE_KEY, String(level)); } catch (_) {}
      applyState();
    });
  }

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (level > 0) {
        resizeSnowCap();
        drawSnowCap();
        drawFrostCrystals();
      }
    });
    ro.observe(dockEl);
  }

  window.addEventListener("resize", () => {
    resizeSnowCanvas();
    if (level > 0) {
      resizeSnowCap();
      drawSnowCap();
      drawFrostCrystals();
    }
  });

  resizeSnowCanvas();
  applyState();
})();
