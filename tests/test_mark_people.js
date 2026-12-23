#!/usr/bin/env node
/* Tests tools/mark_people.html in a real browser (Playwright Chromium) with real mouse and keyboard events.

  node tests/test_mark_people.js                    # everything, about 3 minutes
  node tests/test_mark_people.js zoom people        # only the tests with these words in their name
  MARK_PEOPLE_CLIP=class.webm node tests/test_mark_people.js    # also walk through your own clip (WebM: Playwright's
                                                    # Chromium has no H.264); without it a clip is made with ffmpeg
  MARK_PEOPLE_SHOTS=folder                          # keep the screenshots there

Needs node, ffmpeg and Playwright. The test clips carry their own truth: coloured squares at known places, and the frame
number as black and white blocks. The test finds the squares in a screenshot (not with the page's own arithmetic),
clicks them, and compares the saved CSV with where ffmpeg drew them. */
'use strict';
const {execFileSync, execSync} = require('child_process');
const fs = require('fs'), http = require('http'), os = require('os'), path = require('path');
let playwright;
try { playwright = require('playwright'); } catch (e) {     // installed for the whole computer
  playwright = require(path.join(execSync('npm root -g').toString().trim(), 'playwright'));
}

const PAGE = 'file://' + path.resolve(__dirname, '..', 'tools', 'mark_people.html');
const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'mark_people_')), SHOTS = process.env.MARK_PEOPLE_SHOTS || path.join(TMP, 'shots');
fs.mkdirSync(SHOTS, {recursive: true});
let browser, tool, failed = 0, passed = 0;
function check(ok, what, seen) {
  if (ok) return passed++;
  failed++;
  console.log(`   FAIL ${what}${seen === undefined ? '' : ': ' + JSON.stringify(seen)}`);
}
const same = (a, b, what) => check(JSON.stringify(a) === JSON.stringify(b), what, {got: a, expected: b});

// ---------------------------------------------------------------- clips with a known truth
const FPS = 25, COLORS = ['magenta', 'cyan', 'yellow'];
const SQUARES = {magenta: [.2, .7, 0, 0], cyan: [.15, .45, .06, 0], yellow: [.85, .3, -.02, .04]};     // x, y, speed per second
const even = v => 2 * Math.floor(v / 2 + 1e-6);
const ffmpeg = (...a) => execFileSync('ffmpeg', ['-v', 'error', '-y', ...a.map(String)], {stdio: ['ignore', 'inherit', 'inherit']});
const VP9 = ['-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', 8, '-row-mt', 1, '-crf', 24, '-b:v', 0];
const side = (w, h) => even(Math.min(w, h) / 40);
function place(color, w, h, n) {              // centre of a square in frame n
  const [x, y, vx, vy] = SQUARES[color], q = side(w, h);
  return [even(w * (x + vx * n / FPS)) + q / 2, even(h * (y + vy * n / FPS)) + q / 2];
}
function codedClip(name, w, h, sec, {filter = '', args = [], gop = 125} = {}) {
  const out = path.join(TMP, name), q = side(w, h), bw = Math.floor(w / 12), bh = Math.floor(h / 12);
  const blocks = [...Array(10).keys()].map(k =>
    `drawbox=x=${bw * (k + 1)}:y=0:w=${bw}:h=${bh}:color=white:t=fill:enable='mod(floor(n/${2 ** k}),2)'`);
  const inputs = [], layers = [];
  Object.entries(SQUARES).forEach(([color, [x, y, vx, vy]], i) => {
    inputs.push('-f', 'lavfi', '-i', `color=c=${color}:s=${q}x${q}:r=${FPS}:d=${sec}`);
    const X = `2*floor(${w}*(${x}+${vx}*t)/2+1e-6)`, Y = `2*floor(${h}*(${y}+${vy}*t)/2+1e-6)`;
    layers.push(`[l${i}][${i + 1}]overlay=x='${X}':y='${Y}'[l${i + 1}]`);
  });
  ffmpeg('-f', 'lavfi', '-i', `color=c=0x505050:s=${w}x${h}:r=${FPS}:d=${sec}`, ...inputs, '-filter_complex',
    `[0]${blocks.join(',')}[l0];${layers.join(';')};[l3]format=yuv420p${filter}[v]`, '-map', '[v]', ...VP9, '-g', gop, ...args, out);
  return {file: out, w, h, sec};
}
const made = {};
const clip = (name, make) => made[name] ||= make();
const wide = () => clip('wide', () => codedClip('class one.webm', 1280, 720, 12));
const big = () => clip('4K', () => codedClip('big.webm', 3840, 2160, 4));
function csvFile(name, rows) {
  fs.writeFileSync(path.join(TMP, name), rows.map(r => [r].flat().join(',')).join('\n') + '\n');
  return path.join(TMP, name);
}

// ---------------------------------------------------------------- driving the page
async function visit({dpr = 1, width = 1366, height = 768, context} = {}) {
  context ||= await browser.newContext({viewport: {width, height}, deviceScaleFactor: dpr, acceptDownloads: true});
  const page = await context.newPage();
  page.errors = []; page.requests = [];
  page.on('pageerror', e => page.errors.push(e.stack));
  page.on('request', r => { if (!/^(file|blob|data):/.test(r.url())) page.requests.push(r.url()); });
  await page.goto(PAGE);
  return page;
}
const ready = page => page.waitForFunction(() => ready && !busy && want === null, null, {timeout: 20000});
async function choose(page, video, {csv, fields = {}} = {}) {
  await page.setInputFiles('#pickVideo', video);
  await page.waitForSelector('#start:enabled', {timeout: 20000});
  if (csv) {
    await page.setInputFiles('#pickCsv', csv);
    await page.waitForFunction(() => !/Reading|before \(/.test($('csvInfo').textContent));
  }
  for (const [id, v] of Object.entries(fields)) await page.fill('#' + id, v);
}
async function begin(video, {csv, fields, ...view} = {}) {
  const page = await visit(view);
  await choose(page, video, {csv, fields});
  await page.click('#start');
  await ready(page);
  return page;
}
async function key(page, ...keys) { for (const k of keys) { await page.keyboard.press(k); await page.waitForTimeout(20); await ready(page); } }
async function save(page, answer = 'Yes, save it too') {
  const got = page.waitForEvent('download', {timeout: 8000});
  await page.click('#save');
  const button = page.locator('dialog button', {hasText: answer});
  if (await page.locator('dialog[open]').count()) await button.click();
  const d = await got, text = fs.readFileSync(await d.path(), 'utf8');
  const num = v => v === '' ? null : +v, rows = text.trim().split('\n').slice(1).map(l => l.split(','));
  return {name: d.suggestedFilename(), text, rows: rows.map(([t, person, x, y, state]) => ({t: +t, person, x: num(x), y: num(y), state}))};
}
const shot = (page, name) => page.screenshot({path: path.join(SHOTS, name + '.png')});
const at = async page => page.inputValue('#at');
const note = async page => page.textContent('#note');

async function look(page) {                   // finds the squares and the frame number in a screenshot of the picture
  const box = await page.locator('#stage').boundingBox(), dpr = await page.evaluate(() => devicePixelRatio);
  const png = (await page.screenshot()).toString('base64'), film = await page.locator('#vid').boundingBox();
  const seen = await tool.evaluate(async ({png, box, film, dpr}) => {
    const img = new Image(), c = document.createElement('canvas'), g = c.getContext('2d', {willReadFrequently: true});
    img.src = 'data:image/png;base64,' + png; await img.decode();
    c.width = img.width; c.height = img.height; g.drawImage(img, 0, 0);
    const {data} = g.getImageData(0, 0, c.width, c.height), sum = {magenta: [0, 0, 0], cyan: [0, 0, 0], yellow: [0, 0, 0]};
    for (let i = 0; i < data.length; i += 4) {
      const [r, gr, b] = [data[i] > 150, data[i + 1] > 150, data[i + 2] > 150], dark = Math.min(data[i], data[i + 1], data[i + 2]) < 60;
      const name = dark && (r && !gr && b ? 'magenta' : !r && gr && b ? 'cyan' : r && gr && !b ? 'yellow' : null);
      const k = i / 4, x = (k % c.width + .5) / dpr, y = (Math.floor(k / c.width) + .5) / dpr;
      if (name && x > box.x && y > box.y && x < box.x + box.width && y < box.y + box.height) [1, x, y].forEach((v, k) => { sum[name][k] += v; });
    }
    let frame = 0;
    for (let k = 0; k < 10; k++) {
      const x = (film.x + film.width * (k + 1.5) / 12) * dpr, y = (film.y + film.height / 24) * dpr;
      if (x >= 0 && y >= 0 && x < c.width && y < c.height && g.getImageData(x, y, 1, 1).data[0] > 160) frame += 2 ** k;
    }
    const spots = {};
    for (const n in sum) if (sum[n][0] > 8) spots[n] = [sum[n][1] / sum[n][0], sum[n][2] / sum[n][0]];
    return {frame, spots};
  }, {png, box, film, dpr});
  return seen;
}
const onScreen = (page, x, y) => page.evaluate(([x, y]) => {
  const r = ink.getBoundingClientRect();
  return [r.left + x * V.s + V.x, r.top + y * V.s + V.y];
}, [x, y]);
const click = async (page, x, y) => page.mouse.click(...await onScreen(page, x, y));
async function drag(page, a, b) {
  const [x, y] = await onScreen(page, ...a), [X, Y] = await onScreen(page, ...b);
  await page.mouse.move(x, y); await page.mouse.down();
  await page.mouse.move((x + X) / 2, (y + Y) / 2, {steps: 3}); await page.mouse.move(X, Y, {steps: 3});
  await page.mouse.up();
}
const people = page => page.evaluate(() => Object.fromEntries(Object.entries(view(S.cur)).map(([n, v]) => ['P' + n, v])));
const near = (a, b, d) => Math.abs(a[0] - b[0]) <= d && Math.abs(a[1] - b[1]) <= d;

// ---------------------------------------------------------------- the tests
const TESTS = {
  async 'privacy: nothing can leave the page'() {
    const page = await visit(), said = await page.textContent('#lock');
    check(/stays on this computer/.test(said), 'the page says that the video stays here');
    let hits = 0;
    const server = http.createServer((_, res) => { hits++; res.setHeader('Access-Control-Allow-Origin', '*'); res.end('1'); });
    await new Promise(r => server.listen(0, '127.0.0.1', r));
    const url = `http://127.0.0.1:${server.address().port}/`, attack = async url => {
      const add = (tag, o) => document.head.append(Object.assign(document.createElement(tag), o)), seen = [];
      document.addEventListener('securitypolicyviolation', e => seen.push(e.effectiveDirective));
      fetch(url).catch(() => {}); navigator.sendBeacon(url, 'x'); new Image().src = url;
      add('script', {src: url}); add('link', {rel: 'stylesheet', href: url}); add('iframe', {src: url});
      await new Promise(r => setTimeout(r, 500));
      return seen.length;
    };
    const blocked = await page.evaluate(attack, url);
    same([blocked, hits], [6, 0], 'the browser blocks every request');
    await tool.evaluate(attack, url);
    check(hits > 0, 'the same requests do arrive from a page without the lock', hits);
    server.close(); page.requests = [];
    check(!/https?:\/\//.test(fs.readFileSync(PAGE.slice(7), 'utf8')), 'no web address in the file');
    await shot(page, 'setup_empty');
    return page;
  },

  async 'flow: click, copy, drag, hide, away, undo, save, load again'() {
    const c = wide(), page = await begin(c.file, {fields: {t1: '8'}}), P = n => place(n, c.w, c.h, 0);
    same(await page.textContent('#count'), '0 of 9 checked', 'nine moments from 0 to 8');
    check(/Click on every head/.test(await note(page)), 'a hint for the first moment', await note(page));
    for (const color of COLORS) await page.mouse.click(...(await look(page)).spots[color]);
    await shot(page, 'flow_first');
    let now = await people(page);
    check(/other heads/.test(await note(page)), 'the hint goes on', await note(page));
    check(!await page.isChecked('#ok'), 'clicking alone does not make a moment "checked"');
    COLORS.forEach((k, i) => check(near(now[`P${i + 1}`], P(k), 2), `${k} within 2 px`, [now[`P${i + 1}`], P(k)]));
    await key(page, 'ArrowRight');
    same(await people(page), now, 'the next moment is a copy');
    same(await at(page), '0:01', 'the time moves on');
    await drag(page, now.P2, place('cyan', c.w, c.h, 25));
    check(near((await people(page)).P2, place('cyan', c.w, c.h, 25), 2), 'dragging moves a dot', await people(page));
    await key(page, 'ArrowRight', 'h');       // P2 is still the chosen person
    same((await people(page)).P2[2], 'h', 'H hides');
    await key(page, 'ArrowRight', 'v', 'a');
    same((await people(page)).P2, [null, null, 'a'], 'A means away, without a position');
    await key(page, 'ArrowRight');
    same((await people(page)).P2, [null, null, 'a'], 'away is copied too');
    await page.click('#list [data-n="2"]');   // back again, somewhere else
    check(/Click where P2 is now/.test(await note(page)), 'asks where P2 is', await note(page));
    await click(page, 640, 400);
    const before = await people(page);
    check(near(before.P2, [640, 400], 1) && before.P2[2] === 'v', 'P2 is back, with the same number', before);

    await click(page, 900, 600);
    same(Object.keys(await people(page)), ['P1', 'P2', 'P3', 'P4'], 'a new person gets a new number');
    await key(page, 'Control+z');
    same(await people(page), before, 'undo removes the new person');
    await key(page, 'Control+y');
    same(Object.keys(await people(page)).length, 4, 'redo brings the person back');
    await key(page, 'Control+z', 'Control+z', 'Control+z', 'Control+z');     // the new person, P2 back, Next, P2 away
    same([await at(page), (await people(page)).P2[2]], ['0:03', 'v'], 'undo goes to the moment of the change');
    await key(page, 'Control+Shift+z', 'Control+y', 'Control+y');
    same([await at(page), (await people(page)).P2[2]], ['0:04', 'v'], 'redo too');
    await key(page, 'Delete');
    same(Object.keys(await people(page)), ['P1', 'P3'], 'Delete removes the person here');
    await key(page, 'Control+z');

    await key(page, 'ArrowRight', 'ArrowRight', 'Control+z');
    same([await at(page), await page.isChecked('#ok')], ['0:05', false], 'undo also takes back "all correct, next"');
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight');
    await key(page, 'ArrowRight');            // the last moment: asks to save
    await page.waitForSelector('dialog[open]');
    check(/Every moment is checked/.test(await page.textContent('dialog')), 'says that all is done', await page.textContent('dialog'));
    await shot(page, 'flow_done');
    await page.click('dialog button:has-text("Close")');
    const first = await save(page);
    same(first.name, 'class one_truth.csv', 'the file name');
    same(first.text.split('\n')[0], 't,person,x,y,state', 'the header');
    same([...new Set(first.rows.map(r => r.t))], [0, 1, 2, 3, 4, 5, 6, 7, 8], 'one block per second');
    check(/^\d+\.\d{3},P\d+,[\d.]*,[\d.]*,(visible|hidden|away)$/m.test(first.text), 'line format');
    same(first.rows.filter(r => r.person === 'P2').map(r => r.state).join(' '),
      'visible visible hidden away visible visible visible visible visible', 'states of P2');
    same(first.rows.filter(r => r.state === 'away').map(r => [r.x, r.y]), [[null, null]], 'away has no position');

    const again = await begin(c.file, {csv: csvFile('again_truth.csv', [first.text.trim()])});
    same(await again.textContent('#count'), '9 of 12 checked', 'loading the file restores the marks, the rest is open');
    same((await save(again)).text, first.text, 'saving again gives the same file');
    await again.close();
    return page;
  },

  async 'zoom: clicks land within 2 px at every zoom, screen and picture size'() {
    const up = () => codedClip('phone.webm', 720, 1280, 4);
    const turned = () => {                    // recorded sideways with a "turn me" note, like a phone does
      const flat = codedClip('flat.mp4', 720, 1280, 4, {filter: ',transpose=1'}), file = path.join(TMP, 'turned.mp4');
      ffmpeg('-display_rotation', 90, '-i', flat.file, '-c', 'copy', file);
      return {...flat, file};
    };
    const clips = {wide: wide(), phone: clip('phone', up), turned: clip('turned', turned), '4K': big()};
    let worst = 0;
    const screens = [[1, 1366, 768], [1.5, 1280, 720], [2, 1440, 900], [1.25, 1920, 1080]];
    for (const [name, c] of Object.entries(clips)) for (const [dpr, width, height] of name === '4K' ? screens : screens.slice(0, 3)) {
      const page = await begin(c.file, {dpr, width, height, fields: {t0: '2', t1: '3'}});
      same(await page.evaluate(() => [S.W, S.H]), [c.w, c.h], `${name}: size as displayed`);
      for (const wheel of [0, -120, -480, -1200]) {
        const target = ['yellow', 'magenta', 'cyan'][-wheel / 120 % 3], [tx, ty] = (await look(page)).spots[target];
        await page.mouse.move(tx, ty);
        for (let k = 0; k < -wheel; k += 120) await page.mouse.wheel(0, -120);
        await page.waitForTimeout(80);
        let spot = (await look(page)).spots[target];
        check(near(spot, [tx, ty], 3) || wheel < -500, `${name}: zoom keeps the point under the pointer`, [spot, [tx, ty]]);
        if (wheel === -480) {                 // move the picture by dragging an empty place, then zoom out a little with a pinch
          await page.mouse.move(spot[0] + 60, spot[1] + 60); await page.mouse.down();
          await page.mouse.move(spot[0] + 90, spot[1] + 40, {steps: 4}); await page.mouse.up();
          await page.keyboard.down('Control'); await page.mouse.wheel(0, 15); await page.keyboard.up('Control');
          await page.waitForTimeout(80);
          const moved = (await look(page)).spots[target];
          check(moved[0] > spot[0] + 15 && moved[1] < spot[1] - 5, `${name}: dragging moves the picture`, [spot, moved]);
          spot = moved;
        }
        await page.mouse.click(...spot);
        const got = Object.values(await people(page)).at(-1), truth = place(target, c.w, c.h, 2 * FPS);
        const off = Math.max(Math.abs(got[0] - truth[0]), Math.abs(got[1] - truth[1]));
        worst = Math.max(worst, off);
        check(off <= 2, `${name}, screen x${dpr}, ${width} wide, wheel ${wheel}`, {got, truth, scale: await page.evaluate(() => V.s)});
        if (wheel === -480 && dpr === 2) await shot(page, `zoom_${name}`);
        await key(page, 'Control+z', '0');
      }
      if (name !== 'wide' && dpr === 1 && width === 1366) await shot(page, `size_${name}`);
      check(!page.errors.length, `${name}: no errors`, page.errors);
      await page.context().close();
    }
    console.log(`   largest error: ${worst.toFixed(2)} px`);
  },

  async 'seek: the picture shown is exactly the one of that time'() {
    const vfr = () => codedClip('uneven.webm', 640, 360, 12,
      {filter: `,select='not(mod(n,11))+lt(mod(n,60),20)'`, args: ['-fps_mode', 'vfr'], gop: 999});
    const kept = n => { while (n % 11 && n % 60 >= 20) n--; return n; };
    for (const [name, c, expected] of [['even', wide(), n => n], ['uneven', clip('uneven', vfr), kept]]) {
      const page = await begin(c.file, {fields: {step: '0.52', t1: '11'}}), seen = [], right = [];
      const frame = async () => {
        seen.push((await look(page)).frame);
        right.push(expected(Math.floor(await page.evaluate(() => S.T[S.cur]) * FPS / 1000 + 1e-6)));
      };
      for (let i = 0; i < 21; i++) { await frame(); await key(page, 'ArrowRight'); }
      for (const k of ['Home', 'End', 'ArrowLeft', 'ArrowLeft']) { await key(page, k); await frame(); }
      for (const f of [.7, .2, .5]) {
        const b = await page.locator('#time').boundingBox();
        await page.mouse.click(b.x + f * b.width, b.y + 12); await ready(page); await frame();
      }
      await page.keyboard.press(' '); await page.waitForTimeout(500);
      check(await page.evaluate(() => playing), `${name}: Space plays`);
      await page.waitForFunction(() => !playing, null, {timeout: 9000}); await ready(page);
      await frame();                          // after playing: back on exactly the same picture
      await page.click('#slow'); await page.waitForTimeout(400); await key(page, 'ArrowLeft'); await frame();        // stop halfway
      same(seen, right, `${name}: frame numbers`);
      check(!page.errors.length, 'no errors', page.errors);
      await page.context().close();
    }
  },

  async 'impatient: fast keys never confirm a picture that was not shown'() {
    const c = wide(), page = await begin(c.file);
    await click(page, 300, 300);
    for (let i = 0; i < 12; i++) page.keyboard.press('ArrowRight');
    await page.waitForTimeout(1500); await ready(page);
    const [cur, done] = await page.evaluate(() => [S.cur, S.T.filter((_, i) => isOk(i)).length]);
    same(done, Math.max(1, cur), 'every checked moment was on the screen');
    await page.keyboard.down('ArrowRight');
    for (let i = 0; i < 15; i++) { await page.waitForTimeout(40); await page.keyboard.down('ArrowRight'); }        // held down
    await page.keyboard.up('ArrowRight'); await ready(page);
    check(await page.evaluate(() => S.cur) <= cur + 1, 'holding the key stops at an unchecked moment');
    return page;
  },

  async 'tracker file: heads, numbers, joining, swapping, times'() {
    const c = wide(), kp = f => ['x', 'y', 'conf'].map(k => `${f}_${k}`), faces = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear'];
    const rows = [['frame', 't', 'stable_id', 'raw_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'behavior', ...faces.flatMap(kp)].join(',')];
    const add = (n, id, x, y, good) => rows.push([n, (n / FPS).toFixed(3), id, id, x - 50, y - 30, x + 50, y + 220, .9, '"sits, reads"',
      ...faces.flatMap((_, i) => [x + 7 + i - 2, y + 9, good ? .9 : .1])].join(','));
    for (let n = 1; n < 300; n++) {           // id 1 becomes id 4 after 5 s (one person); 2 and 3 swap at 8 s; 9 is a chair
      add(n, n < 125 ? 1 : 4, 300, 300, true);
      add(n, n < 200 ? 2 : 3, 600, 350, false);
      if (n < 100 || n > 160) add(n, n < 200 ? 3 : 2, 900, 320, true);     // id 3 is lost for a while
      add(n, 9, 1100, 600, false);
    }
    const page = await visit();
    await choose(page, c.file, {csv: csvFile('class one_tracks.csv', rows)});
    check(/only a start/.test(await page.textContent('#csvInfo')), 'says that a tracker file must be checked');
    await shot(page, 'setup_filled');
    await page.click('#start'); await ready(page);
    let now = await people(page);
    same(Object.keys(now), ['P1', 'P2', 'P3', 'P9'], 'tracker numbers become P numbers');
    same(now.P1, [307, 309, 'v'], 'good face points give the head');
    check(near(now.P2, [600, 348], 1), 'bad face points: top-middle of the box', now.P2);
    same((await page.textContent('#count')), '0 of 12 checked', 'nothing from the tracker counts as checked');
    await click(page, ...now.P9); await key(page, 'Delete');
    await page.click('#note button:has-text("at all times")');
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight');
    same(Object.keys(await people(page)), ['P1', 'P2', 'P3'], 'the chair is gone everywhere; the lost person stays as a copy');
    await key(page, 'ArrowRight');
    check(/P1 and P4 are in the same place/.test(await note(page)), 'notices the second number of one person', await note(page));
    await shot(page, 'tracker_same_place');
    await click(page, 200, 620);              // an edit first, so that this moment is already marked
    await key(page, 'Control+z');
    await page.click('#list [data-n="4"]'); await key(page, 'm'); await page.click('#list [data-n="1"]');
    same(Object.keys(await people(page)), ['P1', 'P2', 'P3'], '"same person as" joins them');
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight');
    same([Object.keys(await people(page)), (await people(page)).P1], [['P1', 'P2', 'P3'], [307, 309, 'v']], 'and at the later times');
    same(await at(page), '0:08', 'at the swap');
    check(/P2 and P3 changed places/.test(await note(page)), 'notices the swap', await note(page));
    await shot(page, 'tracker_swap');
    await page.click('#note button:has-text("swap them back")');
    await page.click('dialog button:has-text("to the end")');
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight');
    const {rows: out} = await save(page), track = n => out.filter(r => r.person === n).map(r => Math.round(r.x / 100));
    same([...new Set(out.map(r => r.person))], ['P1', 'P2', 'P3'], 'three people in the file');
    same([track('P1'), track('P2'), track('P3')], [Array(12).fill(3), Array(12).fill(6), Array(12).fill(9)], 'everybody keeps one place');
    check(!page.errors.length, 'no errors', page.errors);

    // engine table with parts, an id 0, and no face points
    const table = ['t,frame,id,x1,y1,x2,y2,score,area'];
    for (const a of [2, 8]) for (let f = 0; f <= 20; f++) for (const id of [0, 12])
      table.push([(a + f / 10).toFixed(3), f, id, 100 + 40 * id, 100, 200 + 40 * id, 350, .9, ''].join(','));
    const two = await visit();
    await choose(two, c.file, {csv: csvFile('sam_table.csv', table)});
    same(await two.inputValue('#parts'), '0:02-0:04, 0:08-0:10', 'the parts are filled in');
    await two.click('#start'); await ready(two);
    same(Object.keys(await people(two)), ['P1', 'P2'], 'ids that start at 0 are numbered from P1');
    await two.context().close();
    return page;
  },

  async 'numbers: join, swap, split, change, all with undo'() {
    const c = wide(), page = await begin(c.file, {fields: {t1: '5'}});
    const text = () => page.evaluate(() => JSON.stringify([S.marks, S.ops]));
    for (const x of [200, 500, 800]) await click(page, x, 300);
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowLeft', 'ArrowLeft', 'ArrowLeft');
    same(await at(page), '0:02', 'at 2 s');
    const start = await text();
    const xs = i => page.evaluate(i => Object.entries(view(i)).map(([n, v]) => n + '@' + Math.round(v[0])).join(' '), i);
    await click(page, 200, 300); await key(page, 's'); await click(page, 500, 300);
    await page.click('dialog button:has-text("Only at")');
    same([await xs(1), await xs(2), await xs(3)], ['1@200 2@500 3@800', '1@500 2@200 3@800', '1@200 2@500 3@800'], 'swap at one moment');
    await key(page, 'Control+z'); same(await text(), start, 'undone');
    await click(page, 200, 300); await key(page, 's'); await click(page, 500, 300);
    await page.click('dialog button:has-text("to the end")');
    same([await xs(1), await xs(2), await xs(4)], ['1@200 2@500 3@800', '1@500 2@200 3@800', '1@500 2@200 3@800'], 'swap from here on');
    await key(page, 'Control+z'); same(await text(), start, 'undone');
    await click(page, 800, 300); await key(page, 'n');
    same([await xs(1), await xs(2), await xs(4)], ['1@200 2@500 3@800', '1@200 2@500 4@800', '1@200 2@500 4@800'], 'somebody else from here on');
    await key(page, 'Control+z'); same(await text(), start, 'undone');
    await click(page, 800, 300); await key(page, 'r');
    await page.keyboard.type('Anna'); await page.keyboard.press('Enter'); await page.waitForTimeout(50);
    check(/Names are not stored/.test(await note(page)), 'no names', await note(page)); same(await text(), start, 'nothing changed');
    await key(page, 'r'); await page.keyboard.type('7'); await page.keyboard.press('Enter'); await page.waitForTimeout(50);
    same([await xs(0), await xs(5)], ['1@200 2@500 7@800', '1@200 2@500 7@800'], 'a new number at all times');
    await key(page, 'r'); await page.keyboard.type('P1'); await page.keyboard.press('Enter');
    await page.click('dialog button:has-text("Swap")'); await page.waitForTimeout(50);
    same(await xs(0), '1@800 2@500 7@200', 'a used number can be swapped');
    await key(page, 'Control+z', 'Control+z'); same(await text(), start, 'undone');
    await click(page, 800, 300); await key(page, 'm'); await click(page, 500, 300);
    check(/look like two people/.test(await page.textContent('dialog')), 'asks before joining two people in different places');
    await shot(page, 'join_question');
    await page.click('dialog button:has-text("Cancel")'); same(await text(), start, 'cancel changes nothing');
    await key(page, 'm'); await click(page, 500, 300); await page.click('dialog button:has-text("Join them as P2")'); await page.waitForTimeout(50);
    same([await xs(0), await xs(3)], ['1@200 2@500', '1@200 2@500'], 'joined at all times');
    await key(page, 'Control+z'); same(await text(), start, 'undone');
    const x = (await people(page)).P3[0], scale = await page.evaluate(() => V.s);
    await key(page, 'Shift+ArrowRight', 'Shift+ArrowRight', 'Shift+ArrowDown');
    check(Math.abs((await people(page)).P3[0] - x - 2 / scale) < .2, 'Shift + arrow moves the chosen dot by one screen pixel');
    await key(page, 'Control+z'); same(await text(), start, 'and is taken back as one step');
    return page;
  },

  async 'warnings: a mix-up by the person marking is visible'() {
    const c = wide(), page = await begin(c.file);
    for (const x of [300, 420, 900]) await click(page, x, 400);
    for (let i = 0; i < 4; i++) { await drag(page, (await people(page)).P3, [900 + 3 * i, 402]); await key(page, 'ArrowRight'); }
    same(await page.getAttribute('#note', 'class'), '', 'small movements are fine');
    await drag(page, [300, 400], [421, 405]); await drag(page, [420, 400], [300, 398]);        // P1 and P2 mixed up
    check(/P1 and P2 changed places/.test(await note(page)), 'warns about a mix-up', await note(page));
    await shot(page, 'warn_swap');
    await page.click('#note button:has-text("swap them back")'); await page.waitForTimeout(8300);
    same(await page.getAttribute('#note', 'class'), '', 'fixed with one click');
    await key(page, 'ArrowRight'); await drag(page, (await people(page)).P3, [640, 200]);
    check(/P3 moved much more than usual/.test(await note(page)), 'warns about a jump', await note(page));
    await shot(page, 'warn_jump');
    await key(page, 'ArrowRight');
    check(await page.evaluate(() => allWarnings()[S.cur - 1]), 'the bar below shows it');
    check(!await page.evaluate(() => allWarnings()[S.cur - 3]), 'and only there');
    await key(page, 'ArrowLeft'); await page.keyboard.press('Shift+Space'); await page.waitForTimeout(2600);        // slowly, from 1 s before
    const slide = await page.evaluate(() => [playing, between(S.cur, vid.currentTime * 1000)[3][0], vid.currentTime]);
    check(slide[0] && slide[1] > 645 && slide[1] < 905, 'while playing, a dot slides from the old to the new place', slide);
    await shot(page, 'playing'); await page.keyboard.press('Space'); await ready(page);
    same([await page.evaluate(() => playing), Math.round((await people(page)).P3[0])], [false, 640], 'Space stops it');
    await key(page, 'ArrowRight');
    await drag(page, (await people(page)).P1, (await people(page)).P2);
    check(/in the same place/.test(await note(page)), 'warns about two dots on one head', await note(page));
    await click(page, ...(await people(page)).P2); await key(page, 'h');
    check(!/in the same place/.test(await note(page)), 'not when one is hidden behind the other', await note(page));
    return page;
  },

  async 'autosave: closing the page loses nothing'() {
    const c = wide(), page = await begin(c.file, {fields: {parts: '1-3, 6 to 7'}});
    same(await page.evaluate(() => S.T), [1000, 2000, 3000, 6000, 7000], 'parts');
    await click(page, 300, 300); await click(page, 700, 300); await key(page, 'ArrowRight', 'h', 'ArrowRight', 'ArrowRight');
    check(/new part/.test(await note(page)), 'says that a new part starts', await note(page));
    await shot(page, 'new_part');
    await drag(page, [300, 300], [350, 320]); await key(page, 'ArrowRight', 'a');         // the last change is not checked
    const state = () => page.evaluate(() => JSON.stringify([S.T, S.marks, S.cur, S.step])), before = await state();
    await page.reload();                      // at once: the copy is also written when the page closes
    await page.setInputFiles('#pickVideo', c.file); await page.waitForSelector('#again', {state: 'visible'});
    check(/4 moments checked/.test(await page.textContent('#again')), 'offers to continue', await page.textContent('#again'));
    await shot(page, 'continue');
    await page.click('#start'); await page.waitForSelector('dialog[open]');       // starting anew would replace them: asks
    await page.click('dialog button:has-text("Continue")'); await ready(page);
    same(await state(), before, 'everything is back');
    await page.click('#times'); await page.fill('#parts', '1-4, 6-7'); await page.click('#start'); await ready(page);
    same([await page.evaluate(() => S.T), await page.textContent('#count')],
      [[1000, 2000, 3000, 4000, 6000, 7000], '4 of 6 checked'], 'the times can be changed later');
    const other = await page.context().newPage();         // a browser that stores nothing must still work
    await other.addInitScript(() => { Object.defineProperty(window, 'localStorage', {get() { throw new Error('off'); }}); });
    await other.goto(PAGE); await choose(other, c.file); await other.click('#start'); await ready(other);
    await click(other, 300, 300); await other.waitForTimeout(600);
    check(/cannot keep a copy/.test(await other.textContent('#kept') + await note(other)), 'says so when no copy can be kept');
    same((await save(other)).rows.length, 1, 'and saving works');
    return page;
  },

  async 'mouse: a question opened with a click takes the keyboard'() {
    const page = await begin(wide().file, {fields: {t1: '2'}});
    await click(page, 300, 300);
    await page.click('[data-do="rename"]'); await page.keyboard.type('7'); await page.keyboard.press('Enter'); await page.waitForTimeout(50);
    same([await page.locator('dialog[open]').count(), Object.keys(await people(page))], [0, ['P7']], 'click "Change the number", type, Enter');
    await page.keyboard.press(' '); await page.waitForTimeout(100);
    check(await page.evaluate(() => playing) && !await page.locator('dialog[open]').count(), 'then Space plays, and does not press the button again');
    await page.keyboard.press(' '); await ready(page);
    const got = page.waitForEvent('download', {timeout: 4000}).then(() => true, () => false);
    await page.click('#save'); await page.waitForSelector('dialog[open]'); await page.keyboard.press('Enter');
    check(await got, 'click "Save file", Enter saves');
    return page;
  },

  async 'times changed halfway: undo, redo and numbers still fit'() {
    const c = wide(), again = async (page, parts) => { await page.click('#times'); await page.fill('#parts', parts); await page.click('#start'); await ready(page); };
    const to = async (page, t) => { await page.fill('#at', t); await page.keyboard.press('Enter'); await page.waitForTimeout(50); await ready(page); };
    const page = await begin(c.file, {fields: {parts: '5-8'}});
    await click(page, 300, 300); await key(page, 'ArrowRight', 'ArrowRight'); await click(page, 900, 300);        // P2 at 7 s
    await again(page, '1-8'); await key(page, 'End', 'Control+z');
    same([await at(page), /at 0:07$/.test(await note(page))], ['0:07', true], 'undo goes to the moment of the change');
    await key(page, 'Control+y'); await key(page, 'ArrowRight');         // confirms 0:07
    await key(page, 'Control+z', 'Control+z', 'Control+z');              // back to before 0:06 was confirmed
    await again(page, '5-5.5');
    await key(page, 'Control+y', 'Control+y', 'Control+y');
    same(await page.evaluate(() => Object.keys(S.marks).map(Number).filter(ms => !S.T.includes(ms))), [], 'marks that come back have their moment');
    check(!/NaN/.test(await note(page)), 'a readable message', await note(page));
    same((await save(page, 'leave it out')).rows.map(r => r.t + r.person).join(' '), '5P1 6P1 7P1 7P2', 'and they are saved');
    await page.context().close();

    const table = (name, ids) => csvFile(name, ['t,frame,id,x1,y1,x2,y2,score,area', ...ids.flatMap(([id, x, from]) => [...Array(60).keys()]
      .map(k => k / 5).filter(t => t >= from).map(t => [t.toFixed(3), 0, id, x - 50, 100, x + 50, 350, .9, ''].join(',')))]);
    const zero = await begin(c.file, {csv: table('zero.csv', [[0, 300, 0], [12, 700, 0], [5, 1100, 6]]), fields: {parts: '0-3'}});
    const xs = async page => Object.fromEntries(Object.entries(await people(page)).map(([n, v]) => [n, Math.round(v[0])]));
    same(await xs(zero), {P1: 300, P2: 700}, 'ids 0 and 12');
    await key(zero, 'ArrowRight'); await again(zero, '0-9'); await to(zero, '5');
    same(await xs(zero), {P1: 300, P2: 700}, 'more times: everybody keeps the number');
    await to(zero, '8'); same(await xs(zero), {P1: 300, P2: 700, P5: 1100}, 'and somebody new gets a new one');
    await zero.context().close();
    const late = await begin(c.file, {csv: table('late.csv', [[1, 300, 0], [2, 700, 0], [3, 1100, 6]]), fields: {parts: '0-3'}});
    await click(late, 500, 600); await key(late, 'ArrowRight');          // added by hand: P3
    await again(late, '0-9'); await to(late, '8');
    same(await xs(late), {P1: 300, P2: 700, P3: 500, P4: 1100}, 'the tracker\'s 3 is not the P3 that was added by hand');
    return late;
  },

  async 'tracker file: swap with somebody the tracker lost, file changed on disk'() {
    const c = wide(), rows = ['t,frame,id,x1,y1,x2,y2,score,area'], add = (t, id, x) => rows.push([t.toFixed(3), 0, id, x - 50, 100, x + 50, 350, .9, ''].join(','));
    for (let k = 0; k < 60; k++) { add(k / 5, 1, k < 18 ? 300 : 320); if (k < 18) add(k / 5, 2, 900); }
    const file = csvFile('lost.csv', rows), page = await begin(c.file, {csv: file, fields: {parts: '0-6'}});
    await key(page, 'ArrowRight', 'ArrowRight', 'ArrowRight', 'ArrowRight');
    const xs = async () => Object.entries(await people(page)).map(([n, v]) => n + '@' + Math.round(v[0])).join(' ');
    same(await xs(), 'P1@320 P2@900', 'P2 is lost and stays as a copy');
    await page.click('#list [data-n="1"]'); await key(page, 's'); await page.click('#list [data-n="2"]');
    await page.click('dialog button:has-text("to the end")'); await page.waitForTimeout(50);
    same(await xs(), 'P1@900 P2@320', 'the two on the screen trade places');
    await key(page, 'ArrowRight'); same(await xs(), 'P1@900 P2@320', 'and stay so');
    await page.click('#times');
    fs.writeFileSync(file, rows.slice(0, 30).join('\n') + '\n'); fs.utimesSync(file, 1e9, 1e9);          // the tracker ran again
    await page.fill('#parts', '0-8'); await page.click('#start');
    await page.waitForFunction(() => /cannot be read any more/.test($('csvInfo').textContent), null, {timeout: 5000});
    await page.click('#start', {timeout: 5000}); await ready(page);
    same([await xs(), await page.textContent('#count')], ['P1@900 P2@320', '5 of 9 checked'], 'going on without it keeps the work');
    return page;
  },

  async 'files: another video, odd start times, Excel with quotes'() {
    const c = wide(), other = path.join(TMP, 'other.webm'); fs.copyFileSync(c.file, other);
    const context = await browser.newContext({viewport: {width: 1366, height: 768}, acceptDownloads: true});
    await context.addInitScript(() => { Object.defineProperty(window, 'localStorage', {get() { throw new Error('off'); }}); });
    const poor = await visit({context});
    await choose(poor, c.file); await poor.click('#start'); await ready(poor); await click(poor, 300, 300); await key(poor, 'ArrowRight');
    await poor.click('#times'); await poor.setInputFiles('#pickVideo', other);
    await poor.waitForSelector('dialog[open]', {timeout: 4000}); await poor.keyboard.press('Enter');          // the safe answer
    await poor.click('#start'); await ready(poor);
    same(await poor.textContent('#count'), '1 of 12 checked', 'no copy can be kept: asks before another video replaces the marks');
    await context.close();

    for (const [fields, times, count] of [[{t0: '0.5'}, [500, 1500, 2500], '3 of 12'], [{t0: '1', step: '2'}, [1000, 3000, 5000], '3 of 6']]) {
      const page = await begin(c.file, {fields});
      await click(page, 300, 300); await key(page, 'ArrowRight', 'ArrowRight');
      const first = await save(page); await page.context().close();
      const next = await begin(c.file, {csv: csvFile('odd_truth.csv', [first.text.trim()])});
      same([await next.evaluate(() => S.T.slice(0, 3)), await next.textContent('#count')], [times, count + ' checked'], 'loading goes on with the same moments');
      await next.context().close();
    }

    const comma = v => String(v).replace('.', ','), rows = ['frame;t;stable_id;x1;y1;x2;y2;appearance'];
    for (let k = 0; k < 40; k++) rows.push([k, comma(k / 5), 1, '250,5', '300,5', '350,5', '600,5', k % 2 ? '"blue; striped"' : 'blue, plain'].join(';'));
    const page = await begin(c.file, {csv: csvFile('excel_tracks.csv', rows), fields: {parts: '0-5', step: '0.2'}});
    same(await page.evaluate(() => [...new Set(S.T.map((_, i) => JSON.stringify(view(i))))]), ['{"1":[300.5,328.5,"v"]}'], 'quoted words do not move the columns');
    return page;
  },

  async 'files: strange input gives plain messages'() {
    const c = wide(), page = await visit(), info = () => page.textContent('#csvInfo');
    await choose(page, c.file);
    for (const [parts, message] of [['5-', /Not clear: "5-"/], ['9-5', /Not clear/], ['50-60', /after the end/], ['1-2, 11-99', /video ends at 0:12/]]) {
      await page.fill('#parts', parts);
      check(message.test(await page.textContent('#planInfo')), `parts "${parts}"`, await page.textContent('#planInfo'));
    }
    await page.fill('#parts', '');
    await page.setInputFiles('#pickCsv', csvFile('other.csv', ['a,b', '1,2']));
    await page.waitForFunction(() => /cannot/.test($('csvInfo').textContent));
    check(/cannot be used/.test(await info()), 'unknown file', await info());
    await page.setInputFiles('#pickCsv', csvFile('excel_truth.csv',
      ['t;person;x;y;state', '0;P1;100,5;200;visible', '1;P1;101;200,2;hidden', '1;P3;;;away', 'x;;;;']));
    await page.waitForFunction(() => /marked moment/.test(document.getElementById('csvInfo').textContent));
    check(/2 marked moments and 2 people/.test(await info()) && /1 line could not/.test(await info()), 'a file saved again by Excel', await info());
    await page.setInputFiles('#pickCsv', csvFile('4k_truth.csv', ['t,person,x,y,state', '0,P1,3000,1900,visible']));
    await page.waitForFunction(() => /1 marked moment /.test(document.getElementById('csvInfo').textContent));
    check(/another size/.test(await info()), 'positions of another picture size', await info());
    return page;
  },

  async 'formats: a video that cannot be played gives advice'() {
    const src = ['-f', 'lavfi', '-i', 'testsrc2=size=320x240:rate=25:d=2'], page = await visit();
    const film = path.join(TMP, 'iphone.mov'), loud = path.join(TMP, 'sound.mp4');
    const hevc = ['-c:v', 'libx265', '-x265-params', 'log-level=error', '-tag:v', 'hvc1'];
    try {
      ffmpeg(...src, ...hevc, film);
      ffmpeg(...src, '-f', 'lavfi', '-i', 'sine=d=2', ...hevc, '-c:a', 'libopus', loud);
    } catch (e) { console.log('   skipped: this ffmpeg cannot write HEVC'); return page; }
    for (const f of [film, loud]) {           // the second one plays its sound only
      await page.setInputFiles('#pickVideo', f); await page.waitForSelector('#videoBad', {state: 'visible'});
      const said = await page.textContent('#videoBad');
      check(/HEVC/.test(said) && /QuickTime/.test(said) && /HandBrake/.test(said), 'names the format and what to do', said);
      check(await page.isDisabled('#start'), 'cannot start');
    }
    await shot(page, 'hevc');
    const junk = path.join(TMP, 'junk.mp4'); fs.writeFileSync(junk, 'not a video');
    await page.setInputFiles('#pickVideo', junk); await page.waitForFunction(() => /damaged/.test($('videoBad').textContent));
    const live = path.join(TMP, 'recorder.webm');          // no length in the file, like some screen recorders
    ffmpeg(...src, ...VP9, '-live', 1, live);
    await page.setInputFiles('#pickVideo', live); await page.waitForSelector('#start:enabled');
    check(Math.abs(await page.evaluate(() => S.dur) - 2) < .1, 'finds the length itself', await page.evaluate(() => S.dur));
    check(await page.isHidden('#videoBad'), 'the message is gone');
    return page;
  },

  async 'crowd: 35 people in 4K'() {
    const c = big(), rows = ['t,frame,id,x1,y1,x2,y2,score,area'], spots = [];
    for (let i = 0; i < 35; i++) spots.push([300 + 520 * (i % 7) + 90 * (i / 7 | 0), 500 + 330 * (i / 7 | 0)]);
    for (let f = 0; f <= 40; f++) spots.forEach(([x, y], i) =>
      rows.push([(f / 10).toFixed(3), f, i + 1, x - 80, y - 50, x + 80, y + 260, .9, ''].join(',')));
    const page = await begin(c.file, {csv: csvFile('crowd.csv', rows)});
    same(await page.locator('#list button').count(), 35, '35 people in the list');
    await shot(page, 'crowd');
    const hidden = await page.evaluate(() => $('list').scrollHeight - $('list').clientHeight);
    check(hidden < 40, 'the whole list fits on a laptop screen', hidden);
    for (let i = 1; i <= 35; i++) {
      await click(page, ...(await people(page))['P' + i]);
      same(await page.evaluate(() => S.sel), i, `P${i} can be picked`);
    }
    const [x, y] = await onScreen(page, ...(await people(page)).P20);
    await page.mouse.move(x, y); for (let i = 0; i < 5; i++) await page.mouse.wheel(0, -120);
    await page.waitForTimeout(100); await shot(page, 'crowd_zoomed');
    const ms = await page.evaluate(() => {
      const t = performance.now();
      for (let i = 0; i < 50; i++) refresh();
      return (performance.now() - t) / 50;
    });
    check(ms < 16, 'redrawing is quick', ms); console.log(`   one redraw with 35 people: ${ms.toFixed(1)} ms`);
    return page;
  },

  async 'long: one hour with 35 people'() {
    const file = path.join(TMP, 'hour.webm');
    ffmpeg('-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=2:d=3600', ...VP9, '-g', 60, file);
    const page = await begin(file);
    same([await page.textContent('#count'), await page.evaluate(() => S.T.length)], ['0 of 3600 checked', 3600], '3600 moments');
    await page.fill('#at', '59:58'); await page.keyboard.press('Enter'); await page.waitForTimeout(50); await ready(page);
    same([await page.evaluate(() => S.cur), await at(page)], [3598, '59:58'], 'typing a time goes there');
    const cost = await page.evaluate(() => { // everybody marked everywhere and moving, the worst case for memory and storage
      const marks = {};
      S.T.forEach((ms, i) => {
        marks[ms] = {ok: 1, p: {}};
        for (let n = 1; n <= 35; n++) marks[ms].p[n] = [r1(9 * n + 2 * Math.sin(i * n)), r1(90 + 40 * Math.cos(i / 9 + n)), 'v'];
      });
      const time = f => { const t = performance.now(); f(); return Math.round(performance.now() - t); };
      const edit = time(() => commit('test', {marks})), again = time(() => put(3, [50, 50, 'v'], 'move')), kept = time(keep);
      return {edit, again, kept, size: localStorage.getItem(slot())?.length, state: S.kept};
    });
    console.log('   ' + JSON.stringify(cost));
    check(cost.again < 400, 'an edit stays quick', cost); same(cost.state, 'yes', 'the copy fits in the browser');
    await shot(page, 'hour');
    const {rows} = await save(page);
    same(rows.length, 3600 * 35, 'every row is in the file');
    return page;
  },

  async 'windows: narrow, wide, low, resized'() {
    const c = wide();
    for (const [width, height] of [[390, 760], [820, 1000], [1024, 640], [1366, 640], [2560, 1300]]) {
      const page = await begin(c.file, {width, height});
      for (const color of COLORS) await page.mouse.click(...(await look(page)).spots[color]);
      const now = await people(page), limit = Math.max(2, .6 / await page.evaluate(() => V.s));
      COLORS.forEach((k, i) => {
        const got = now[`P${i + 1}`], truth = place(k, c.w, c.h, 0);
        check(near(got, truth, limit), `${width}: ${k}`, [got, truth]);
      });
      same(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, `${width}: no sideways scrolling`);
      const stage = await page.locator('#stage').boundingBox();
      check(stage.height >= .38 * height, `${width}x${height}: the picture is large enough`, stage);
      await shot(page, `window_${width}x${height}`);
      await page.setViewportSize({width: width + 100, height: height - 40}); await page.waitForTimeout(100);
      const film = await page.locator('#vid').boundingBox(), dot = await onScreen(page, ...now.P1);
      const right = [film.x + now.P1[0] / c.w * film.width, film.y + now.P1[1] / c.h * film.height];
      check(near(dot, right, .6), `${width}: dots follow when the window changes`, [dot, right]);
      await page.mouse.click(...dot);
      same([await page.evaluate(() => S.sel), Object.keys(await people(page)).length], [1, 3], `${width}: and can still be picked`);
      await page.click('#help'); await shot(page, `help_${width}`); await page.keyboard.press('Escape');
      check(!page.errors.length, 'no errors', page.errors);
      await page.context().close();
    }
  },

  async 'steady: the picture does not move while somebody is clicking'() {
    const long = path.join(TMP, 'a very long name of a classroom recording from monday morning.webm');
    fs.copyFileSync(wide().file, long);
    for (const [width, height] of [[390, 760], [900, 700], [1024, 640], [1366, 768]]) {
      const page = await begin(long, {width, height}), places = new Set();
      const where = async () => places.add(await page.evaluate(() => {
        const r = ink.getBoundingClientRect();
        return [r.left, r.top + scrollY, r.width, r.height].map(Math.round).join();
      }));
      await where();
      for (const x of [200, 400, 900]) { await click(page, x, 300); await where(); }
      await page.waitForTimeout(500); await where();       // the copy is kept: a new text at the top
      for (const k of ['m', 'Escape', 'h', 'ArrowRight', 'v', 's', 'Escape', 'n', 'Delete', 'Control+z', 'a']) { await key(page, k); await where(); }
      await drag(page, [200, 300], [400, 300]); await where();
      await save(page); await where();
      same(places.size, 1, `${width}: always in the same place`);
      await shot(page, `steady_${width}`);
      await page.context().close();
    }
  },

  async 'your clip: a walk through a real video'() {
    let file = process.env.MARK_PEOPLE_CLIP;
    if (!file) { file = path.join(TMP, 'testsrc.webm'); ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=30:d=8', ...VP9, file); }
    const page = await begin(file), [W, H] = await page.evaluate(() => [S.W, S.H]);
    await click(page, .3 * W, .4 * H); await click(page, .6 * W, .5 * H);
    for (let i = 0; i < 5; i++) await key(page, 'ArrowRight');
    await shot(page, 'your_clip');
    const {rows} = await save(page);
    same(rows.length, 2 * Math.min(6, await page.evaluate(() => S.T.length)), 'two people at every moment so far');
    check(near([rows[0].x, rows[0].y], [.3 * W, .4 * H], 2), 'positions in full-size pixels', rows[0]);
    return page;
  },
};

(async () => {
  const only = process.argv.slice(2);
  browser = await playwright.chromium.launch();
  tool = await browser.newPage();
  for (const [name, test] of Object.entries(TESTS)) {
    if (only.length && !only.some(w => name.includes(w))) continue;
    const bad = failed, t = Date.now();
    try {
      const page = await test();
      if (page) {
        check(!page.errors.length, 'no errors in the page', page.errors);
        check(!page.requests.length, 'no network requests', page.requests);
        await page.context().close();
      }
    } catch (e) { failed++; console.log('   ERROR ' + e.stack.split('\n').slice(0, 6).join('\n   ')); }
    console.log(`${failed === bad ? 'ok  ' : 'FAIL'} ${name} (${((Date.now() - t) / 1000).toFixed(1)} s)`);
  }
  await browser.close();
  console.log(`${passed} checks passed, ${failed} failed. Screenshots: ${process.env.MARK_PEOPLE_SHOTS ? SHOTS : 'set MARK_PEOPLE_SHOTS to keep them'}`);
  fs.rmSync(TMP, {recursive: true, force: true});
  process.exit(failed ? 1 : 0);
})();
