// End-to-end test of the page's Updates card and banner (headless Chromium).
//
//   node update_e2e.js URL [--screenshots DIR]
//
// Run by python/tests/test_play_gui.py::test_update_ui_end_to_end, which
// serves the page with an UpdateManager on a temporary git origin that has
// one new commit ("Sharper engine") and a slow fake installer. The page:
// checks, turns automatic updates off, starts a game, installs (banner
// "Updating…"), gets "Update installed — Restart" because a game is in
// progress, restarts (with the confirm click), and reloads by itself once the
// test has started the "new version" on the same port and token.
"use strict";
const { chromium } = require("playwright");
const assert = require("assert");
const path = require("path");

const args = process.argv.slice(2);
const URL_ARG = args[0];
const shotIdx = args.indexOf("--screenshots");
const SHOTS = shotIdx >= 0 ? args[shotIdx + 1] : null;
const log = (...a) => console.log("[update-e2e]", ...a);

async function main() {
  assert(URL_ARG, "usage: node update_e2e.js URL");
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 820 }, colorScheme: "light" });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    // While the app restarts its server is briefly gone: those failed requests are expected.
    if (m.type() === "error" && !/Failed to load resource|ERR_CONNECTION|Failed to fetch/.test(m.text())) errors.push(m.text());
  });
  const shot = async (name) => { if (SHOTS) await page.screenshot({ path: path.join(SHOTS, name) }); };
  const text = (sel) => page.textContent(sel).then((t) => t.trim());
  try {
    await page.goto(URL_ARG);
    await page.waitForSelector("#update-card:not([hidden])");
    assert.strictEqual(await text("#u-btn"), "Check now");
    assert.match(await text("#u-hint"), /Follows the stable branch/);

    await page.click("#u-btn");
    await page.waitForFunction(() => document.querySelector("#u-text").textContent.startsWith("Update available"));
    assert.match(await text("#u-commits"), /Sharper engine/);
    assert.strictEqual(await text("#u-btn"), "Update now");
    assert(await page.isHidden("#update-banner"));
    await shot("update-available.png");
    log("check: available");

    await page.uncheck("#u-auto");
    await page.waitForFunction(() => window.FOG.update && window.FOG.update.auto === false);
    log("auto-update toggled off");

    await page.selectOption("#opp-select", "engine:random");
    await page.click('#color-seg button[data-color="white"]');
    await page.click("#start-btn");
    await page.waitForFunction(() => window.FOG.state && window.FOG.state.status === "your_turn");

    await page.click("#u-btn");
    await page.waitForFunction(() => !document.querySelector("#update-banner").hidden
      && document.querySelector("#ub-text").textContent.startsWith("Updating"));
    assert(await page.isDisabled("#u-btn"));
    await shot("update-updating.png");
    log("banner:", await text("#ub-text"));

    await page.waitForFunction(() => window.FOG.update.state === "installed", null, { timeout: 60000 });
    assert.match(await text("#ub-text"), /Update installed/);
    assert.strictEqual(await text("#ub-btn"), "Restart");
    await shot("update-installed.png");
    const boot = await page.evaluate(() => window.FOG.update.boot);
    await page.click("#ub-btn");
    assert.match(await text("#ub-btn"), /Click again/); // the game in progress would be lost
    await page.click("#ub-btn");
    await page.waitForSelector("#restart-cover.on");
    log("restarting");

    await page.waitForFunction((b) => window.FOG && window.FOG.update && window.FOG.update.boot && window.FOG.update.boot !== b,
      boot, { timeout: 90000, polling: 250 });
    assert(!(await page.isVisible("#restart-cover")));
    assert.strictEqual(await page.evaluate(() => window.FOG.update.auto), false); // the preference was kept
    log("reloaded into the new server");
    assert.deepStrictEqual(errors, []);
    log("OK");
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
