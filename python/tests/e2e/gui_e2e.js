// End-to-end test of the fogchess.play page in headless Chromium (Playwright).
//
//   node gui_e2e.js URL [--screenshots DIR] [--quick]
//
// URL is the page URL printed by `python -m fogchess.play --no-open` (with
// its token). Run by python/tests/test_play_gui.py; with --screenshots it
// also writes the documentation screenshots (deviceScaleFactor 2).
// Exits non-zero on the first failed check.
"use strict";
const { chromium } = require("playwright");
const assert = require("assert");
const fs = require("fs");
const path = require("path");

const args = process.argv.slice(2);
const URL_ARG = args[0];
const shotIdx = args.indexOf("--screenshots");
const SHOTS = shotIdx >= 0 ? args[shotIdx + 1] : null;
const QUICK = args.includes("--quick");
const log = (...a) => console.log("[e2e]", ...a);
const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 100 };

async function main() {
  assert(URL_ARG, "usage: node gui_e2e.js URL [--screenshots DIR]");
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 820 }, deviceScaleFactor: SHOTS ? 2 : 1, colorScheme: "light" });
  const page = await ctx.newPage();
  const errors = [], external = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  page.on("request", (r) => { const u = new URL(r.url()); if (!["data:", "about:"].includes(u.protocol) && u.hostname !== "127.0.0.1") external.push(r.url()); });

  const st = () => page.evaluate(() => window.FOG.state);
  const sq = (s, board = "#board") => `${board} .sq[data-sq="${s}"]`;
  async function waitIdle(minPly) {
    await page.waitForFunction((p) => { const s = window.FOG.state; return s && s.session && s.status !== "thinking" && (s.ply >= p || s.status === "over"); }, minPly, { timeout: 60000 });
    return st();
  }
  async function resignNow() {
    await page.click("#resign-btn"); await page.click("#resign-btn");
    await page.waitForFunction(() => window.FOG.state.status === "over");
    return st();
  }
  async function center(sel) { const b = await page.locator(sel).boundingBox(); return { x: b.x + b.width / 2, y: b.y + b.height / 2 }; }
  async function drag(from, to) {
    const a = await center(sq(from)), b = await center(sq(to));
    await page.mouse.move(a.x, a.y); await page.mouse.down();
    await page.mouse.move((a.x + b.x) / 2, (a.y + b.y) / 2, { steps: 4 });
    await page.mouse.move(b.x, b.y, { steps: 4 }); await page.mouse.up();
  }
  async function clickMove(uci) {
    await page.keyboard.press("Escape"); // clear any selection (clicking the selected piece deselects it)
    await page.click(sq(uci.slice(0, 2)));
    await page.click(sq(uci.slice(2, 4)));
    if (uci.length === 5) await page.click(`.promo [data-promo="${uci[4]}"]`);
  }
  // The board shows exactly the player's view: fog on every non-visible
  // square, no piece in the fog, own + visible enemy pieces elsewhere.
  async function checkFog() {
    const r = await page.evaluate(() => {
      const s = window.FOG.state, vis = new Set(s.view.visible), bad = [];
      for (const el of document.querySelectorAll("#board .sq")) {
        const q = el.dataset.sq, fog = el.classList.contains("fog");
        if (fog === vis.has(q)) bad.push(`fog class wrong on ${q}`);
        const pcs = el.querySelectorAll(".pc:not(.ghostpiece)");
        const want = s.view.own[q] || s.view.enemy[q];
        if (fog && pcs.length) bad.push(`piece drawn in the fog on ${q}`);
        if (!!want !== (pcs.length === 1)) bad.push(`piece mismatch on ${q}`);
      }
      for (const q of Object.keys(s.view.enemy)) if (!vis.has(q)) bad.push(`enemy piece on non-visible ${q} in state`);
      return bad;
    });
    assert.deepStrictEqual(r, []);
  }
  // Squares the visible enemy pieces attack (with the known occupancy).
  function attacked(s) {
    const occ = Object.assign({}, s.view.own, s.view.enemy), out = new Set();
    const at = (f, r) => (f >= 0 && f < 8 && r >= 0 && r < 8 ? "abcdefgh"[f] + (r + 1) : null);
    for (const [q, p] of Object.entries(s.view.enemy)) {
      const f = q.charCodeAt(0) - 97, r = +q[1] - 1, k = p.toLowerCase(), dir = p === "p" ? -1 : 1;
      const add = (x) => { if (x) out.add(x); };
      if (k === "p") { add(at(f - 1, r + dir)); add(at(f + 1, r + dir)); continue; }
      if (k === "n") { for (const [a, b] of [[1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]]) add(at(f + a, r + b)); continue; }
      if (k === "k") { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) if (a || b) add(at(f + a, r + b)); continue; }
      const dirs = { b: [[1, 1], [1, -1], [-1, 1], [-1, -1]], r: [[1, 0], [-1, 0], [0, 1], [0, -1]] };
      const ds = k === "q" ? dirs.b.concat(dirs.r) : dirs[k];
      for (const [a, b] of ds) for (let i = 1; i < 8; i++) { const x = at(f + a * i, r + b * i); if (!x) break; out.add(x); if (occ[x]) break; }
    }
    return out;
  }
  function chooseMove(s, opening) {
    const legal = s.view.legal_moves, hot = attacked(s);
    // 1. good captures (king first), 2. the scripted opening, 3. a safe quiet
    // move, preferring pawns and minor pieces (keeps the screenshots plausible).
    let best = null, bestV = 0;
    for (const u of legal) {
      const t = s.view.enemy[u.slice(2, 4)]; if (!t) continue;
      const v = VALUE[t.toLowerCase()], mover = VALUE[s.view.own[u.slice(0, 2)].toLowerCase()];
      if ((v >= mover || v === 100 || !hot.has(u.slice(2, 4))) && v > bestV) { best = u; bestV = v; }
    }
    if (best) return best;
    for (const m of opening || []) if (legal.includes(m) && !hot.has(m.slice(2, 4)) && !s.moves.some((e) => e.uci === m)) return m;
    const quiet = legal.filter((u) => (u.length === 4 || u.endsWith("q")) && !s.view.enemy[u.slice(2, 4)]);
    const safe = quiet.filter((u) => !hot.has(u.slice(2, 4)) && s.view.own[u.slice(0, 2)].toLowerCase() !== "k");
    const calm = safe.filter((u) => "pnb".includes(s.view.own[u.slice(0, 2)].toLowerCase()));
    const pool = calm.length ? calm : safe.length ? safe : quiet.length ? quiet : legal;
    return pool[Math.floor(Math.random() * pool.length)];
  }
  async function newGameViaUI(opp, color) {
    const old = await page.evaluate(() => (window.FOG.state && window.FOG.state.session) || null);
    const active = await page.evaluate(() => { const s = window.FOG.state; return !!(s && s.session && s.status !== "over"); });
    if (active) await page.click("#setup-head");
    await page.selectOption("#opp-select", opp);
    await page.click(`#color-seg button[data-color="${color}"]`);
    await page.click("#start-btn");
    if (active) await page.click("#start-btn"); // confirm abandoning
    await page.waitForFunction((o) => window.FOG.state && window.FOG.state.session && window.FOG.state.session !== o, old, { timeout: 60000 });
  }
  async function playOut(maxPlies, opening, onPly) {
    let s = await waitIdle(0);
    while (s.status !== "over" && s.ply < maxPlies) {
      const m = chooseMove(s, opening);
      const before = s.ply;
      if (Math.random() < 0.5 && m.length === 4) await drag(m.slice(0, 2), m.slice(2, 4)); else await clickMove(m);
      s = await waitIdle(before + 2);
      if (s.status !== "over") await checkFog();
      if (onPly && (await onPly(s))) break;
    }
    return s;
  }

  // ---------------------------------------------------------------- load
  await page.goto(URL_ARG);
  await page.waitForFunction(() => window.FOG.catalog);
  const catalog = await page.evaluate(() => window.FOG.catalog);
  log("engines:", catalog.engines.map((e) => e.name).join(", "), "| networks:", catalog.networks.map((n) => n.name).join(", "));
  assert(catalog.engines.length >= 4);
  const optionCount = await page.locator("#opp-select option:not([disabled])").count();
  assert.strictEqual(optionCount, catalog.engines.length + catalog.networks.length);
  if (SHOTS) fs.mkdirSync(SHOTS, { recursive: true });
  const shot = async (name) => { if (SHOTS) { await page.waitForTimeout(250); await page.screenshot({ path: path.join(SHOTS, name) }); log("screenshot", name); } };

  // ------------------------------------------- game 1: vs random, as White
  await newGameViaUI("engine:random", "white");
  let s = await waitIdle(0);
  assert.strictEqual(s.you, "white"); assert.strictEqual(s.status, "your_turn");
  await checkFog();
  assert.strictEqual(await page.locator("#board .sq.fog").count(), 64 - s.view.visible.length);
  // click-click with highlighted destinations
  await page.click(sq("e2"));
  const dests = await page.$$eval("#board .sq.dest", (els) => els.map((e) => e.dataset.sq).sort());
  assert.deepStrictEqual(dests, ["e3", "e4"]);
  assert(await page.locator(sq("e2") + ".sel").count() === 1);
  await page.click(sq("e4"));
  s = await waitIdle(2);
  assert.strictEqual(s.moves[0].san, "e4"); assert.strictEqual(s.moves[1].by, "opponent"); assert(!("uci" in s.moves[1]));
  const lastSq = await page.$$eval("#board .sq.last", (els) => els.map((e) => e.dataset.sq).sort());
  assert.deepStrictEqual(lastSq, ["e2", "e4"]);
  const moveText = await page.textContent("#moves");
  assert(moveText.includes("e4") && moveText.includes("?"), moveText);
  // drag and drop
  await drag("g1", "f3");
  s = await waitIdle(4);
  assert.strictEqual(s.moves[2].san, "Nf3");
  assert.deepStrictEqual(await page.$$eval("#board .sq.last", (els) => els.map((e) => e.dataset.sq).sort()), ["f3", "g1"]);
  // an illegal drop leaves the position unchanged
  await drag("f3", "f6");
  await page.waitForTimeout(200);
  assert.strictEqual((await st()).ply, 4);
  // play to the end, through the UI
  s = await playOut(600);
  if (s.status !== "over") s = await resignNow();
  assert.strictEqual(s.status, "over");
  log("game 1 over:", s.result.text, "-", s.result.detail, "after", s.ply, "plies");
  await page.waitForSelector("#result:not([hidden])");
  assert.strictEqual(await page.locator("#board .sq.fog").count(), 0, "fog lifts after the game");
  const revealed = await page.evaluate(() => window.FOG.state.reveal.moves.length);
  assert.strictEqual(revealed, s.ply);
  assert(!(await page.textContent("#moves")).includes("?"), "all moves revealed");
  // replay with keyboard
  await page.click("#replay-btn");
  await page.waitForSelector("#replay-view.on");
  assert.strictEqual(await page.locator("#rb-true .sq").count(), 64);
  assert.strictEqual(await page.locator("#rb-true .sq.fog").count(), 0);
  const label0 = await page.textContent("#rp-label");
  await page.keyboard.press("ArrowLeft");
  assert.notStrictEqual(await page.textContent("#rp-label"), label0);
  await page.keyboard.press("Home");
  assert((await page.textContent("#rp-label")).includes("Start position"));
  assert.strictEqual(await page.locator("#rb-true .pc").count(), 32);
  await page.keyboard.press("ArrowRight");
  assert((await page.textContent("#rp-label")).includes("ply 1 /"));
  const viewFog = await page.locator("#rb-view .sq.fog").count();
  assert(viewFog > 0, "the 'what you saw' board is foggy");
  await page.keyboard.press("Escape");
  assert.strictEqual(await page.locator("#replay-view.on").count(), 0);

  // ------------------------- game 2: promotion picker and castling (FEN start)
  await page.evaluate(async () => {
    const t = new URLSearchParams(location.search).get("token");
    const r = await fetch("/api/new", { method: "POST", headers: { "X-Fogchess-Token": t, "Content-Type": "application/json" },
      body: JSON.stringify({ opponent: { kind: "engine", name: "random" }, color: "white", fen: "4k3/6P1/8/8/8/8/8/4K2R w K - 0 1" }) });
    if (!r.ok) throw new Error(await r.text());
  });
  await page.reload();
  await page.waitForFunction(() => window.FOG.state && window.FOG.state.session);
  s = await waitIdle(0);
  await page.click(sq("g7")); await page.click(sq("g8"));
  await page.waitForSelector(".promo");
  assert.strictEqual(await page.locator(".promo [data-promo]").count(), 5); // Q R B N + cancel
  await page.click('.promo [data-promo="n"]');
  s = await waitIdle(2);
  assert.strictEqual(s.moves[0].san, "g8=N");
  if (s.status !== "over" && s.view.legal_moves.includes("e1g1")) {
    await page.click(sq("e1"));
    assert(await page.locator(sq("g1") + ".dest").count() === 1, "castling destination highlighted");
    await page.click(sq("e1")); // deselect
    await drag("e1", "g1");
    s = await waitIdle(4);
    const own = s.status === "over" ? null : s.view.own;
    assert.strictEqual(s.moves[2].san, "O-O");
    if (own) { assert.strictEqual(own.g1, "K"); assert.strictEqual(own.f1, "R"); }
  } else log("castling skipped (the random opponent interfered)");
  if (s.status !== "over") {
    s = await resignNow();
    assert.strictEqual(s.result.detail, "You resigned");
  }

  // ------------------------------------- screenshots for the documentation
  if (SHOTS && !QUICK) {
    await page.reload();
    await page.waitForFunction(() => window.FOG.catalog);
    const opening = ["e2e4", "g1f3", "f1c4", "b1c3", "d2d3", "e1g1", "c1e3", "a2a3", "h2h3", "d1e2"];
    for (let attempt = 0; attempt < 8; attempt++) {
      await newGameViaUI("engine:guardian", "white");
      await waitIdle(0);
      if (attempt === 0) { await page.click(sq("e2")); await shot("01-start-white.png"); await page.click(sq("e2")); }
      s = await playOut(400, opening, async (x) => x.ply >= 16 && Object.keys(x.view.enemy).length >= 3 && x.just_lost.length === 0);
      if (s.status !== "over") break;
    }
    if (s.status !== "over") {
      await shot("02-midgame-fog.png");
      await page.check("#belief-toggle");
      await page.waitForSelector("#board .heat", { timeout: 60000 });
      await shot("03-belief-assist.png");
      await page.uncheck("#belief-toggle");
    }
    s = await playOut(600, []);
    if (s.status !== "over") s = await resignNow();
    await page.waitForSelector("#result:not([hidden])");
    await shot("04-game-over.png");
    await page.click("#replay-btn");
    await page.waitForSelector("#replay-view.on");
    const n = s.ply;
    await page.evaluate((i) => { const sl = document.getElementById("rp-slider"); sl.value = i; sl.dispatchEvent(new Event("input")); }, Math.max(1, n - 7 + ((n - 7) % 2 === 0 ? 1 : 0)));
    await shot("05-replay.png");
    await page.keyboard.press("Escape");
    // dark mode, playing Black (against a network if one is installed)
    while ((await page.evaluate(() => document.documentElement.dataset.theme)) !== "dark") await page.click("#theme-btn");
    const nn = catalog.networks.find((x) => x.name === "starter-imitation-6x64") || catalog.networks[0];
    for (let attempt = 0; attempt < 6; attempt++) {
      await newGameViaUI(nn ? `nn:${nn.id}` : "engine:scout", "black");
      s = await playOut(400, ["e7e6", "d7d5", "g8f6", "f8e7", "e8g8", "b8c6"], async (x) => x.ply >= 14 && Object.keys(x.view.enemy).length >= 2 && x.just_lost.length === 0);
      if (s.status !== "over") break;
    }
    await page.mouse.move(5, 5);
    await shot("06-dark-mode-black.png");
    await page.click("#theme-btn"); // back to auto
  }

  assert.deepStrictEqual(external, [], "no external requests");
  assert.deepStrictEqual(errors, [], "no page errors");
  await browser.close();
  log("OK");
}

main().catch((e) => { console.error("[e2e] FAILED:", e && e.stack || e); process.exit(1); });
