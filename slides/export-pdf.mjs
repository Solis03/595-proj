// Export the reveal.js deck to the upload file (default 3-slides.pdf), one 1280x720 page per slide.
// Usage: node export-pdf.mjs [out.pdf]   (uses the system Chrome; set CHROME=/path to override)
import { chromium } from "playwright-core";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { existsSync } from "node:fs";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, process.argv[2] || "3-slides.pdf");
const candidates = [process.env.CHROME, "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "C:/Program Files/Google/Chrome/Application/chrome.exe"].filter(Boolean);
const executablePath = candidates.find((p) => existsSync(p));
if (!executablePath) throw new Error("Chrome not found; set CHROME=/path/to/chrome");

const browser = await chromium.launch({ executablePath });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
await page.goto(pathToFileURL(join(here, "index.html")).href + "?print-pdf", { waitUntil: "load" });
await page.waitForFunction(() => window.Reveal && Reveal.isReady() && document.querySelectorAll(".pdf-page").length > 0);
await page.waitForTimeout(500);
await page.pdf({ path: out, width: "1280px", height: "720px", printBackground: true, preferCSSPageSize: true });
await browser.close();
console.log("wrote", out);
