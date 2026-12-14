// Exercise the actual UI and PDF.js offline, with the motion contract fixtures.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const { makeCrosswalkReferenceRun, SESSION_META_R1 } = require("../main/tests/motion/fixtures.cjs");

async function run() {
  const web = path.resolve(__dirname, "../main/web");
  const browser = await chromium.launch({ channel: process.env.RD_BROWSER || "chrome", headless: true });
  const page = await browser.newPage({ viewport: { width: 1536, height: 730 } });
  const errors = [];
  const shot = async name => {
    if (process.env.RD_SHOTS) await page.screenshot({ path: path.join(process.env.RD_SHOTS, name + ".png") });
  };
  page.on("pageerror", e => { errors.push(e.message); console.error(e.stack); });
  page.on("console", msg => { if (msg.text().includes("[ResearchDesk]") || msg.text().includes("[Theatre]")) console.log(msg.text()); });
  page.setDefaultTimeout(5000);
  try {
    await page.route("**/*", async route => {
      const url = new URL(route.request().url());
      if (url.origin !== "https://rag.test") return route.abort();
      const pdf = /^\/api\/documents\/doc_([ab])\/file$/.exec(url.pathname);
      if (pdf) return route.fulfill({ path: path.join(web, "../tests/fixtures/motion/paper_" + pdf[1] + ".pdf") });
      if (url.pathname.startsWith("/api/")) {
        const value = url.pathname === "/api/auth/status" ? {authenticated:true} : url.pathname === "/api/documents" ? {documents:SESSION_META_R1.documents} : [];
        return route.fulfill({ json: value });
      }
      const file = path.resolve(web, "." + (url.pathname === "/" ? "/index.html" : url.pathname));
      if (!file.startsWith(web + path.sep) || !fs.existsSync(file)) return route.abort();
      return route.fulfill({ path: file });
    });
    await page.goto("https://rag.test/?motion_ui=v2", { waitUntil:"networkidle" });
    await page.waitForFunction(() => window.ResearchDeskMotionUI?.isV2());
    const record = makeCrosswalkReferenceRun();
    record.live_progress.motion_events.forEach((ev,i) => {
      ev.sequence = i+1;
      ev.started_at = new Date(1710000000000+i*5000).toISOString();
    });
    record.live_progress.last_sequence = record.live_progress.motion_events.length;
    await page.evaluate(({record,meta}) => {
      const session = window.ResearchDeskActiveMotionSession;
      session.beginRun({sessionId:record.session_id, runId:record.id, documents:meta.documents});
      session.ingestRun(record,meta,{isViewingOnly:true});
    }, {record,meta:SESSION_META_R1});
    await page.locator('[data-workspace-view="theatre"]').first().click();
    await page.waitForSelector("#rdMotionWorkspace");
    await page.waitForSelector("#theatrePdfStack canvas");
    await page.waitForFunction(() => document.querySelectorAll(".rdm-agent-card").length === 7);
    await page.evaluate(() => window.ResearchDeskActivePlayback.seek(2));
    await page.waitForSelector("#theatrePdfStack .theatre-pdf-page:nth-child(2) canvas");
    await page.waitForFunction(() => {
      const ribbon = document.querySelector(".theatre-pdf-page:nth-child(2) .theatre-hl-ribbon")?.getBoundingClientRect();
      const scroll = document.querySelector("#theatrePdfScroll").getBoundingClientRect();
      return ribbon && ribbon.top >= scroll.top && ribbon.bottom <= scroll.bottom;
    });
    const pointers = () => page.locator(".theatre-agent-cursor:not(.is-hidden)").evaluateAll(
      els => els.map(el => el.dataset.agent)
    );
    assert.deepEqual(await pointers(), ["retrieval"], "parallel Reader lacks a verified location");
    await shot("rd-pdf");
    const tab = pane => page.click('[data-rdm-pane="' + pane + '"]');
    await tab("map");
    await page.waitForSelector(".rdm-map-node");
    await shot("rd-map");
    await tab("report");
    assert.equal(await page.locator("#rdmReportBody").getByText(/Verified Answer/).count(), 0);
    await shot("rd-report");
    await page.click("#rdmReportBody button");
    await page.waitForFunction(() => document.getElementById("rdmReportBody").textContent.includes("Verified Answer"));
    await page.click("#rdmPrevBtn");
    await page.click("#rdmResetBtn");
    assert(!/Verified Answer/.test(await page.locator("#rdMotionWorkspace").textContent()));
    await tab("pdf");
    await page.click("#rdmNextBtn");
    await page.click("#rdmNextBtn");
    await page.click('[data-rdm-insp="evidence"]');
    assert.equal(await page.locator(".rdm-activity-row").count(),0);
    await page.waitForSelector(".rdm-evidence-card");
    await page.click("#rdmDisplay summary");
    await page.click('[data-rdm-opt="cursors"]');
    assert.equal(await page.locator("#rdMotionWorkspace").getAttribute("data-cursors"), "false");
    await page.click('[data-rdm-opt="reduced"]');
    assert.equal(await page.locator("#rdMotionWorkspace").getAttribute("data-reduced"), "true");
    await page.click('[data-rdm-opt="markers"]');
    assert.equal(await page.locator("#rdMotionWorkspace").getAttribute("data-markers"),"false");
    await shot("rd-opts");
    await page.keyboard.press("Escape");
    for (const [width,height] of [[1920,1080],[1366,768],[1024,768],[950,760],[390,844],[360,720]]) {
      await page.setViewportSize({width,height});
      await tab("map");
      if (width < 760) assert.equal(await page.locator(".rdm-map-flow-pill:visible").count(), 0);
      await shot("rd-" + width);
      assert(await page.evaluate(() => ["#rdMotionWorkspace",".rdm-player",".rdm-topbar"].every(sel => {
        const el = document.querySelector(sel);
        return el.scrollWidth <= el.clientWidth+1;
      })));
    }
    await page.click("#rdmDisplay summary");
    await page.click("#rdmRollbackLegacyBtn");
    assert.equal(await page.evaluate(() => window.ResearchDeskMotionUI.getMode()), "legacy");
    assert.equal(await page.locator("#rdMotionWorkspace #agentTheatreView").count(),0);
    assert.deepEqual(errors,[]);
    console.log("ResearchDesk Chrome passed");
  } catch(e) {
    await shot("rd-fail");
    console.error(await page.locator("body").innerText().then(s=>s.slice(-750)));
    throw e;
  } finally { await browser.close(); }
}
run().catch(e => { console.error(e); process.exitCode=1; });
