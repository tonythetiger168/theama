// Answers a comparison page in a real browser, for tests/test_p1a_vjepa.py.
// node compare_page.cjs <profile dir> <page> <labels out> [choice...]
const { chromium } = require("playwright");
const { pathToFileURL } = require("url");

(async () => {
  const [profile, file, labels, ...choices] = process.argv.slice(2);
  const context = await chromium.launchPersistentContext(profile, { acceptDownloads: true });
  try {
    const page = await context.newPage();
    const answered = async () => Number((await page.textContent("#n")).match(/完成 (\d+)/)[1]);
    await page.goto(pathToFileURL(file).href);
    const answered_before = await answered();
    await page.waitForFunction(
      () => document.getElementById("a").videoWidth && document.getElementById("b").videoWidth,
      null, { timeout: 10000 });
    for (const choice of choices) await page.click(`[data-c=${choice}]`);
    await page.reload();
    const answered_after_reload = await answered();
    const [download] = await Promise.all([page.waitForEvent("download"), page.click("#save")]);
    await download.saveAs(labels);
    console.log(JSON.stringify({ answered_before, played: true, answered_after_reload }));
  } finally {
    await context.close();
  }
})().catch((error) => { console.error(error); process.exit(1); });
