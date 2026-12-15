// Run with PLAYWRIGHT_MODULE pointing to an installed Playwright module if needed.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const path = require('path');
const fs = require('fs');
const os = require('os');
const { execFileSync } = require('child_process');
const { pathToFileURL } = require('url');
(async () => {
  const root = __dirname, output = path.resolve(root, '../../output/Deck2.pdf');
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'deck2-capture-'));
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH || '/usr/bin/google-chrome', args: ['--no-sandbox', '--disable-gpu', '--disable-features=PaintHolding']  });
  try {
    const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
    const slideCount = (html.match(/<section\b[^>]*class="[^"]*\bslide\b/g) || []).length;
    if (!slideCount) throw new Error('No slides found in index.html');
    const pages = [];
    for (let i = 0; i < slideCount; i++) {
      // A fresh page avoids leftover print/compositor state between captures.
      const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
      await page.goto(pathToFileURL(path.join(root, 'index.html')).href + '#' + (i + 1), { waitUntil: 'load' });
      await page.evaluate(async () => { await document.fonts.ready; await Promise.all([...document.images].map(img => img.decode())); await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))); });
      const result = await page.evaluate(() => {
        const stage = document.querySelector('.stage'), slide = document.querySelector('.slide.active');
        const r = stage.getBoundingClientRect();
        const labels = [...slide.querySelectorAll('.top > *, .foot > *')].map(el => {
          const b = el.getBoundingClientRect();
          return { text: el.textContent.trim(), left: b.left, right: b.right, top: b.top, bottom: b.bottom };
        });
        const outside = [...slide.querySelectorAll('*')].filter(el => { const b = el.getBoundingClientRect(); return b.width && b.height && (b.left < r.left - .5 || b.top < r.top - .5 || b.right > r.right + .5 || b.bottom > r.bottom + .5); }).map(el => el.tagName);
        return { x: r.x, y: r.y, width: r.width, height: r.height, scrollX, scrollY, scrollWidth: document.documentElement.scrollWidth, labels, outside };
      });
      if (result.x !== 0 || result.y !== 0 || result.width !== 1280 || result.height !== 720 || result.scrollX || result.scrollY || result.scrollWidth !== 1280 || result.outside.length || result.labels.some(b => b.left < 20 || b.right > 1260 || b.top < 20 || b.bottom > 700)) throw new Error(`Slide ${i + 1} has invalid geometry: ${JSON.stringify(result)}`);
      await page.screenshot({ path: path.join(root, 'preview', `slide-${String(i + 1).padStart(2, '0')}.png`), animations: 'disabled' });
      const pdf = path.join(temp, `${i + 1}.pdf`); pages.push(pdf);
      await page.pdf({ path: pdf, printBackground: true, preferCSSPageSize: true });
      await page.close();
    }
    execFileSync('pdfunite', [...pages, output]);
    console.log(`Saved ${slideCount} previews and ` + output);
  } finally { await browser.close(); fs.rmSync(temp, { recursive: true, force: true }); }
})().catch(error => { console.error(error); process.exitCode = 1; });
