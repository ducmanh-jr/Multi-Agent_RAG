// Real Chrome, bundled PDF.js and the two-page review fixture. No external network.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

async function run() {
  const web = path.resolve(__dirname, "../main/web");
  const fixture = fs.readFileSync(path.join(__dirname, "../main/tests/fixtures/review.pdf"));
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();
  await context.tracing.start({ screenshots: true, snapshots: true, sources: true });
  try {
    await page.route("**/*", async route => {
      const url = new URL(route.request().url());
      if (url.origin !== "https://rag.test") return route.abort();
      if (url.pathname.startsWith("/api/")) return route.fulfill({ json: [] });
      const file = path.resolve(web, "." + (url.pathname === "/" ? "/index.html" : url.pathname));
      if (!file.startsWith(web + path.sep) || !fs.existsSync(file)) return route.abort();
      if (file.endsWith("app.js")) {
        const body = fs.readFileSync(file, "utf8").replace("  function applyYellowHighlightOnTextLayer(",
          "  window.reviewMatcher = applyYellowHighlightOnTextLayer;\n  function applyYellowHighlightOnTextLayer(");
        return route.fulfill({ contentType: "text/javascript", body });
      }
      return route.fulfill({ path: file });
    });
    await page.goto("https://rag.test/");
    await page.waitForFunction(() => window.pdfjsLib && window.reviewMatcher, null, { timeout: 10000 });
    const result = await page.evaluate(async data => {
      pdfjsLib.GlobalWorkerOptions.workerSrc = "/assets/vendor/pdf.worker.min.js";
      const doc = await pdfjsLib.getDocument({ data: new Uint8Array(data) }).promise;
      const page = await doc.getPage(1);
      const viewport = page.getViewport({ scale: 1 });
      const canvas = document.querySelector("#pdfCanvas");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      await page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise;
      const textContent = await page.getTextContent();
      const highlightLayer = document.querySelector("#pdfHighlightLayer");
      const textLayer = document.querySelector("#pdfTextLayer");
      const options = { textContent, viewport, scale: 1, highlightLayer };
      const quote = textContent.items.find(it => it.str.includes("92%")).str;
      const exact = window.reviewMatcher(textLayer, quote, options);
      const drawn = highlightLayer.childElementCount;
      highlightLayer.replaceChildren();
      const wrong = window.reviewMatcher(textLayer, "A different page about information extraction.", options);
      const rejected = [quote.replace("92%", "99%"), quote.replace("training", "test"), textContent.items.filter(i=>i.str)[1].str]
        .map(text => window.reviewMatcher(textLayer, text, options).matchedCount);
      await doc.destroy();
      return { exact: exact.matchedCount, drawn, rejected, wrong: wrong.matchedCount };
    }, Array.from(fixture));
    assert.equal(result.exact, 1);
    assert.ok(result.drawn > 0);
    assert.equal(result.wrong, 0);
    assert.deepEqual(result.rejected, [0,0,0]);
    console.log(result);
    await context.tracing.stop();
  } catch (err) {
    await page.screenshot({ path: "artifacts/chrome-failure.png" });
    await context.tracing.stop({ path: "artifacts/chrome-trace.zip" });
    throw err;
  } finally {
    await browser.close();
  }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
