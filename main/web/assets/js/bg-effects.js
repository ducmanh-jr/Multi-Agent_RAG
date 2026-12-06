/**
 * Top-Right Sliding Train & Background Effect Switcher
 * Modes: "classic" (Antigravity + Winter Frost), "snow" (Full-screen Diagonal Snow + Bottom Hills), "rain" (Full-screen Rain + Dock Splash), "none"
 * Left-click on an effect icon: turns it on or cycles speed (1: Ít/Chậm -> 2: Vừa -> 3: Nhiều/Nhanh -> Tắt).
 * Right-click on an effect icon: opens 3-mode menu (Ít / Vừa / Nhiều).
 */
(function () {
  const MODE_KEY = "researchdesk_bg_effect";
  const LEVEL_KEY = "researchdesk_bg_effect_level";

  const moreBtn = document.getElementById("topRightMoreBtn");
  const trainEl = document.getElementById("topRightTrain");
  const btnClassic = document.getElementById("bgModeClassicBtn");
  const btnSnow = document.getElementById("bgModeSnowBtn");
  const btnRain = document.getElementById("bgModeRainBtn");

  const ctxMenu = document.getElementById("weatherContextMenu");
  const canvas = document.getElementById("fullscreen-weather-canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  const bottomCapCanvas = document.getElementById("bottomSnowCap");
  const dockEl = document.querySelector(".input-dock-mono");

  if (!moreBtn || !trainEl) return;

  moreBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpen = trainEl.classList.toggle("open");
    moreBtn.classList.toggle("active", isOpen);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest("#canvasTopRightBar") && !e.target.closest("#weatherContextMenu")) {
      trainEl.classList.remove("open");
      moreBtn.classList.remove("active");
    }
  });

  let activeMode = localStorage.getItem(MODE_KEY) || "classic";
  let effectLevel = parseInt(localStorage.getItem(LEVEL_KEY) || "1", 10);
  if (![1, 2, 3].includes(effectLevel)) effectLevel = 1;

  let width = 0;
  let height = 0;
  let dpr = 1;
  let rafId = null;
  let lastTs = performance.now();
  let tick = 0;
  let cachedDockRect = dockEl ? dockEl.getBoundingClientRect() : null;
  const mouse = { x: -9999, y: -9999 };

  // Snow & Rain particle pools
  let drops = [];
  let splashes = [];
  let snowflakes = [];

  // Bottom Snow Hills
  const BOTTOM_STEP = 8;
  const BOTTOM_CAP_H = 40;
  let bottomHeights = [];
  let bottomTargetHeights = [];
  let bottomMaxCap = [];
  let bottomNeedsRedraw = true;
  let lastBottomDrawTs = 0;

  const SNOW_COUNTS = { 1: 320, 2: 580, 3: 950 };
  const RAIN_COUNTS = { 1: 75, 2: 145, 3: 240 };

  function resizeBottomCap() {
    if (!bottomCapCanvas) return;
    const capDpr = Math.min(window.devicePixelRatio || 1, 2);
    bottomCapCanvas.width = Math.round(width * capDpr);
    bottomCapCanvas.height = Math.round(BOTTOM_CAP_H * capDpr);

    const cols = Math.ceil(width / BOTTOM_STEP) + 2;
    if (bottomHeights.length !== cols) {
      bottomHeights = new Array(cols).fill(0);
      bottomTargetHeights = new Array(cols).fill(0);
      bottomMaxCap = new Array(cols).fill(14);
      const dockRect = dockEl ? dockEl.getBoundingClientRect() : null;
      const underL = dockRect && dockRect.width > 0 ? dockRect.left + 20 : width * 0.3;
      const underR = dockRect && dockRect.width > 0 ? dockRect.right - 20 : width * 0.7;

      for (let i = 0; i < cols; i++) {
        const x = i * BOTTOM_STEP;
        const n1 = Math.sin(i * 0.11 + 0.5) * 5.5;
        const n2 = Math.cos(i * 0.27 + 2.1) * 3.5;
        const n3 = Math.sin(i * 0.53 + 0.8) * 2.0;
        const rawCap = Math.max(6, Math.min(24, 14 + n1 + n2 + n3));
        const inShelter = x > underL && x < underR;
        bottomMaxCap[i] = inShelter ? 5 : rawCap;
        bottomHeights[i] = inShelter ? 1 : 2 + Math.sin(i * 0.2) * 0.8;
        bottomTargetHeights[i] = bottomHeights[i];
      }
      bottomNeedsRedraw = true;
    }
  }

  function addBottomDepositAt(clientX) {
    if (!bottomTargetHeights.length) return;
    const centerIdx = Math.round(clientX / BOTTOM_STEP);
    const gain = (effectLevel === 1 ? 0.25 : effectLevel === 2 ? 0.45 : 0.75) * 0.25;
    for (let d = -2; d <= 2; d++) {
      const idx = centerIdx + d;
      if (idx < 0 || idx >= bottomTargetHeights.length) continue;
      const w = Math.exp(-(d * d) / (2 * 1.4 * 1.4));
      const cap = bottomMaxCap[idx] || 14;
      bottomTargetHeights[idx] = Math.min(cap, bottomTargetHeights[idx] + gain * w);
    }
    bottomNeedsRedraw = true;
  }

  function relaxBottomMounds(dockRect) {
    const n = bottomTargetHeights.length;
    if (n < 4) return;
    const slopeLimit = 2.1;
    let changed = false;
    const underLeft = dockRect && dockRect.width > 0 ? dockRect.left + 18 : width;
    const underRight = dockRect && dockRect.width > 0 ? dockRect.right - 18 : 0;

    for (let i = 0; i < n - 1; i++) {
      const x = i * BOTTOM_STEP;
      const inShelter = x > underLeft && x < underRight;
      const effLimit = inShelter ? 0.9 : slopeLimit;
      const flowRate = inShelter ? 0.035 : 0.09;
      const diff = bottomTargetHeights[i] - bottomTargetHeights[i + 1];
      if (diff > effLimit) {
        const flow = (diff - effLimit) * flowRate;
        bottomTargetHeights[i] -= flow;
        bottomTargetHeights[i + 1] += flow;
        changed = true;
      } else if (diff < -effLimit) {
        const flow = (-diff - effLimit) * flowRate;
        bottomTargetHeights[i + 1] -= flow;
        bottomTargetHeights[i] += flow;
        changed = true;
      }
    }
    if (changed) bottomNeedsRedraw = true;
  }

  function drawBottomSnowCap() {
    if (!bottomCapCanvas || !bottomHeights.length) return;
    const capDpr = Math.min(window.devicePixelRatio || 1, 2);
    const bCtx = bottomCapCanvas.getContext("2d");
    if (!bCtx) return;
    bCtx.setTransform(capDpr, 0, 0, capDpr, 0, 0);
    bCtx.clearRect(0, 0, width, BOTTOM_CAP_H);

    bCtx.beginPath();
    bCtx.moveTo(0, BOTTOM_CAP_H);
    bCtx.lineTo(0, BOTTOM_CAP_H - bottomHeights[0]);
    for (let i = 1; i < bottomHeights.length; i++) {
      const px = (i - 1) * BOTTOM_STEP;
      const py = BOTTOM_CAP_H - bottomHeights[i - 1];
      const cx = i * BOTTOM_STEP;
      const cy = BOTTOM_CAP_H - bottomHeights[i];
      bCtx.quadraticCurveTo(px, py, (px + cx) * 0.5, (py + cy) * 0.5);
    }
    bCtx.lineTo(width, BOTTOM_CAP_H - bottomHeights[bottomHeights.length - 1]);
    bCtx.lineTo(width, BOTTOM_CAP_H);
    bCtx.closePath();

    const grad = bCtx.createLinearGradient(0, BOTTOM_CAP_H - 28, 0, BOTTOM_CAP_H);
    grad.addColorStop(0, "rgba(219, 234, 254, 0.72)");
    grad.addColorStop(1, "rgba(191, 219, 254, 0.85)");
    bCtx.fillStyle = grad;
    bCtx.fill();

    bCtx.beginPath();
    bCtx.moveTo(0, BOTTOM_CAP_H - bottomHeights[0]);
    for (let i = 1; i < bottomHeights.length; i++) {
      const px = (i - 1) * BOTTOM_STEP;
      const py = BOTTOM_CAP_H - bottomHeights[i - 1];
      const cx = i * BOTTOM_STEP;
      const cy = BOTTOM_CAP_H - bottomHeights[i];
      bCtx.quadraticCurveTo(px, py, (px + cx) * 0.5, (py + cy) * 0.5);
    }
    bCtx.strokeStyle = "rgba(147, 197, 253, 0.85)";
    bCtx.lineWidth = 1.1;
    bCtx.stroke();
  }

  function resize() {
    if (!canvas || !ctx) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cachedDockRect = dockEl ? dockEl.getBoundingClientRect() : null;
    if (activeMode === "snow") {
      resizeBottomCap();
      drawBottomSnowCap();
    }
    initParticles();
  }

  function getSnowSpeedMul() {
    const cnt = SNOW_COUNTS[effectLevel] || 320;
    return Math.max(0.85, Math.min(2.8, cnt / 320));
  }

  function spawnDrop(randomY) {
    const depth = Math.random();
    const speedMul = effectLevel === 1 ? 1 : effectLevel === 2 ? 1.4 : 1.85;
    return {
      x: Math.random() * (width + 120) - 60,
      y: randomY ? Math.random() * height : -20 - Math.random() * 60,
      len: 12 + depth * 16,
      vy: (5.2 + depth * 4.2) * speedMul,
      vx: -0.85 * speedMul,
      alpha: 0.08 + depth * 0.14,
      w: 0.6 + depth * 0.6
    };
  }

  function spawnSnow(randomY) {
    const speedMul = getSnowSpeedMul();
    return {
      x: Math.random() * (width + 160) - 40,
      y: randomY ? Math.random() * height : -10 - Math.random() * 40,
      r: 0.65 + Math.random() * 0.95,
      vy: (0.52 + Math.random() * 0.55) * speedMul,
      vx: -(0.45 + Math.random() * 0.42) * speedMul,
      swayOffset: Math.random() * Math.PI * 2,
      baseAlpha: 0.52 + Math.random() * 0.38,
      alpha: 0.68,
      phase: "falling",
      holdTimer: 0
    };
  }

  function spawnSplash(x, y) {
    const n = 2 + Math.floor(Math.random() * 2);
    for (let i = 0; i < n; i++) {
      splashes.push({
        x,
        y,
        vx: (Math.random() - 0.5) * 2.2,
        vy: -(Math.random() * 1.8 + 0.8),
        life: 1,
        r: Math.random() * 1.1 + 0.6
      });
    }
  }

  function initParticles() {
    const rainCount = RAIN_COUNTS[effectLevel] || 75;
    const snowCount = SNOW_COUNTS[effectLevel] || 320;
    drops = Array.from({ length: rainCount }, () => spawnDrop(true));
    snowflakes = Array.from({ length: snowCount }, () => spawnSnow(true));
    splashes = [];
  }

  function drawRain(dt) {
    const frameScale = dt * 60;
    const dockRect = cachedDockRect;
    for (let i = 0; i < drops.length; i++) {
      const d = drops[i];
      const dx = d.x - mouse.x;
      const dy = d.y - mouse.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 85 && dist > 0) d.x += (dx / dist) * 1.6;

      d.x += d.vx * frameScale;
      d.y += d.vy * frameScale;

      if (
        dockRect &&
        d.x >= dockRect.left + 14 &&
        d.x <= dockRect.right - 14 &&
        d.y >= dockRect.top &&
        d.y - d.vy * frameScale < dockRect.top + 8
      ) {
        spawnSplash(d.x, dockRect.top);
        drops[i] = spawnDrop(false);
        continue;
      }

      if (d.y > height + 20) {
        drops[i] = spawnDrop(false);
        continue;
      }

      ctx.strokeStyle = `rgba(10, 10, 10, ${d.alpha})`;
      ctx.lineWidth = d.w;
      ctx.beginPath();
      ctx.moveTo(d.x, d.y);
      ctx.lineTo(d.x - d.vx * 1.4, d.y - d.len);
      ctx.stroke();
    }

    for (let i = splashes.length - 1; i >= 0; i--) {
      const s = splashes[i];
      s.x += s.vx * frameScale;
      s.y += s.vy * frameScale;
      s.vy += 0.14 * frameScale;
      s.life -= 0.06 * frameScale;
      if (s.life <= 0) {
        splashes.splice(i, 1);
        continue;
      }
      ctx.fillStyle = `rgba(10, 10, 10, ${s.life * 0.22})`;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawSnow(dt, now) {
    const frameScale = dt * 60;
    const dockRect = cachedDockRect;

    relaxBottomMounds(dockRect);
    let bottomMoved = false;
    for (let j = 0; j < bottomHeights.length; j++) {
      const diff = bottomTargetHeights[j] - bottomHeights[j];
      if (Math.abs(diff) > 0.005) {
        bottomHeights[j] += diff * Math.min(1, dt * 0.65);
        bottomMoved = true;
      }
    }
    if ((bottomMoved || bottomNeedsRedraw) && (now - lastBottomDrawTs > 50)) {
      bottomNeedsRedraw = false;
      lastBottomDrawTs = now;
      drawBottomSnowCap();
    }

    const buckets = [[], [], []];
    for (let i = 0; i < snowflakes.length; i++) {
      const s = snowflakes[i];
      if (s.phase === "falling") {
        s.y += s.vy * frameScale;
        s.x += (s.vx + Math.sin(tick + s.swayOffset) * 0.16) * frameScale;
        s.alpha = s.baseAlpha;

        const overDock = dockRect && dockRect.width > 0 && s.x >= dockRect.left + 10 && s.x <= dockRect.right - 10;
        if (overDock && s.y >= dockRect.top - 4 && s.y <= dockRect.top + 14) {
          s.y = dockRect.top - 2;
          s.phase = "dock_resting";
          s.alpha = Math.min(0.9, s.baseAlpha + 0.15);
          s.holdTimer = 0.45 + Math.random() * 0.55;
          continue;
        }

        const inShelter = dockRect && dockRect.width > 0 && s.x >= dockRect.left + 6 && s.x <= dockRect.right - 6 && s.y > dockRect.top + 8;
        if (inShelter) {
          snowflakes[i] = spawnSnow(false);
          continue;
        }

        const bIdx = Math.max(0, Math.min(bottomHeights.length - 1, Math.round(s.x / BOTTOM_STEP)));
        const bottomSurfaceY = height - (bottomHeights[bIdx] || 0);
        if (s.y >= bottomSurfaceY) {
          s.y = bottomSurfaceY;
          s.phase = "bottom_resting";
          s.alpha = Math.min(0.9, s.baseAlpha + 0.15);
          s.holdTimer = 0.35 + Math.random() * 0.45;
        } else {
          if (s.x < -30) s.x = width + 20;
          if (s.x > width + 30) s.x = -20;
        }
      } else if (s.phase === "dock_resting") {
        s.holdTimer -= dt;
        if (dockRect) s.y = dockRect.top - 2;
        if (s.holdTimer <= 0) {
          snowflakes[i] = spawnSnow(false);
          continue;
        }
      } else if (s.phase === "bottom_resting") {
        s.holdTimer -= dt;
        const bIdx = Math.max(0, Math.min(bottomHeights.length - 1, Math.round(s.x / BOTTOM_STEP)));
        s.y = height - (bottomHeights[bIdx] || 0);
        if (s.holdTimer <= 0) {
          addBottomDepositAt(s.x);
          snowflakes[i] = spawnSnow(false);
          continue;
        }
      }

      const bi = s.alpha < 0.45 ? 0 : s.alpha < 0.72 ? 1 : 2;
      buckets[bi].push(s);
    }

    const bucketColors = ["rgba(147, 197, 253, 0.38)", "rgba(147, 197, 253, 0.62)", "rgba(147, 197, 253, 0.86)"];
    for (let bi = 0; bi < 3; bi++) {
      const list = buckets[bi];
      if (!list.length) continue;
      ctx.beginPath();
      for (let i = 0; i < list.length; i++) {
        const f = list[i];
        ctx.moveTo(f.x + f.r, f.y);
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
      }
      ctx.fillStyle = bucketColors[bi];
      ctx.fill();
    }
  }

  function loop(now) {
    if (!ctx) return;
    const dt = Math.min(0.033, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    tick += dt * 1.2;

    ctx.clearRect(0, 0, width, height);
    if (activeMode === "snow") drawSnow(dt, now);
    else if (activeMode === "rain") drawRain(dt);

    if (activeMode === "snow" || activeMode === "rain") {
      rafId = requestAnimationFrame(loop);
    } else {
      rafId = null;
    }
  }

  function applyMode(nextMode, nextLevel) {
    activeMode = nextMode;
    if (nextLevel !== undefined) effectLevel = nextLevel;
    try {
      localStorage.setItem(MODE_KEY, activeMode);
      localStorage.setItem(LEVEL_KEY, String(effectLevel));
    } catch (_) {}

    [
      [btnClassic, "classic"],
      [btnSnow, "snow"],
      [btnRain, "rain"]
    ].forEach(([btn, modeName]) => {
      if (!btn) return;
      const isActive = activeMode === modeName;
      btn.classList.toggle("active", isActive);
      const badge = btn.querySelector(".bg-level-badge");
      if (badge) badge.textContent = isActive ? String(effectLevel) : "";
    });

    document.body.classList.toggle("bg-classic-off", activeMode !== "classic");
    document.body.classList.toggle("bg-snow-on", activeMode === "snow");

    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (ctx) ctx.clearRect(0, 0, width, height);

    if (activeMode === "snow") {
      resizeBottomCap();
      drawBottomSnowCap();
    }
    if (activeMode === "snow" || activeMode === "rain") {
      initParticles();
      lastTs = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  }

  // Left-click: cycle speed (1 -> 2 -> 3 -> off) when already active, or turn on
  function handleEffectClick(targetMode) {
    if (activeMode !== targetMode) {
      applyMode(targetMode, effectLevel || 1);
    } else if (effectLevel < 3) {
      applyMode(targetMode, effectLevel + 1);
    } else {
      applyMode("none", 1);
    }
  }

  if (btnClassic) btnClassic.addEventListener("click", () => handleEffectClick("classic"));
  if (btnSnow) btnSnow.addEventListener("click", () => handleEffectClick("snow"));
  if (btnRain) btnRain.addEventListener("click", () => handleEffectClick("rain"));

  // Right-click: open 3-mode menu (Ít / Vừa / Nhiều)
  let contextTargetMode = null;
  function bindContextMenu(btn, modeName) {
    if (!btn || !ctxMenu) return;
    btn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      contextTargetMode = modeName;
      ctxMenu.style.left = `${Math.min(window.innerWidth - 150, e.clientX)}px`;
      ctxMenu.style.top = `${e.clientY + 6}px`;
      ctxMenu.classList.add("open");
    });
  }

  bindContextMenu(btnClassic, "classic");
  bindContextMenu(btnSnow, "snow");
  bindContextMenu(btnRain, "rain");

  if (ctxMenu) {
    ctxMenu.querySelectorAll("[data-weather-level]").forEach((item) => {
      item.addEventListener("click", () => {
        const lvl = parseInt(item.dataset.weatherLevel, 10) || 1;
        if (contextTargetMode) applyMode(contextTargetMode, lvl);
        ctxMenu.classList.remove("open");
      });
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#weatherContextMenu")) {
        ctxMenu.classList.remove("open");
      }
    });
  }

  window.addEventListener("resize", resize);
  window.addEventListener("mousemove", (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
  });
  window.addEventListener("mouseleave", () => {
    mouse.x = -9999;
    mouse.y = -9999;
  });

  resize();
  applyMode(activeMode, effectLevel);
})();
