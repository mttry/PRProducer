/* PRProducer project page: animated "how it works" section.
   Act I  AssetCollector: query -> visual concepts -> nested sequence plan -> asset acquisition
   Act II EditPlanner:    goal + captions of all assets -> step-level guidance
   Act III PREditor + ToolExecutor: autoregressive tool-call decoding, bottom-up composition, editable project */
(() => {
'use strict';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const IMG = 'static/flow/';
const ROLE = {background:'#4aa3ff', subject:'#ff7ab6', decoration:'#3ddc97', text:'#ffb547', audio:'#b18cff', sequence:'#8b6cff'};
const ACQ = {retrieve:['🔍','retrieve'], generate:['✨','generate'], text:['T','from plan'], nest:['▣','child seq']};
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const rect = el => el.getBoundingClientRect();
const h = html => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };

/* ---------- cancellable, pausable timing ---------- */
const SPEED = 0.5; // <1 = faster demo
let RID = 0, paused = false, autoPaused = false, curAct = -1;
class Cancel extends Error {}
async function sleep(ms) {
  const id = RID; let left = ms * SPEED;
  while (left > 0) {
    if (id !== RID) throw new Cancel();
    const d = Math.min(50, left);
    await new Promise(r => setTimeout(r, d));
    if (!paused) left -= d;
  }
  if (id !== RID) throw new Cancel();
}
async function type(el, text, ms = 12, per = 1) {
  for (let i = 0; i < text.length; i += per) { el.textContent += text.slice(i, i + per); await sleep(ms); }
}
function prog(f) { const b = $$('.fl-tab .bar b')[curAct]; if (b) b.style.width = Math.min(100, f * 100) + '%'; }

async function flyLabel(from, to, label, color, ms = 620) {
  const a = rect(from), b = rect(to);
  const g = document.createElement('div'); g.className = 'ghost'; g.textContent = label; g.style.setProperty('--rc', color);
  document.body.appendChild(g);
  const w = g.offsetWidth, gh = g.offsetHeight;
  const x0 = a.left + a.width / 2 - w / 2, y0 = a.top + a.height / 2 - gh / 2;
  const dx = b.left + b.width / 2 - w / 2 - x0, dy = b.top + b.height / 2 - gh / 2 - y0;
  g.style.left = x0 + 'px'; g.style.top = y0 + 'px';
  g.animate([{transform:'translate(0,0) scale(1)'},
             {transform:`translate(${dx * .5}px,${dy * .5 - 60}px) scale(1.1)`, offset:.5},
             {transform:`translate(${dx}px,${dy}px) scale(.85)`, opacity:.85}],
            {duration:ms * SPEED, easing:'cubic-bezier(.45,0,.2,1)', fill:'forwards'});
  try { await sleep(ms); } finally { g.remove(); }
}
async function flyImg(from, to, src, ms = 650) {
  const a = rect(from), b = rect(to);
  const g = document.createElement('img'); g.className = 'ghost-img'; g.src = src;
  Object.assign(g.style, {left:a.left + 'px', top:a.top + 'px', width:a.width + 'px', height:a.height + 'px'});
  document.body.appendChild(g);
  g.animate([{transform:'translate(0,0) scale(1,1)'},
             {transform:`translate(${b.left - a.left}px,${b.top - a.top}px) scale(${b.width / a.width},${b.height / a.height})`}],
            {duration:ms * SPEED, easing:'cubic-bezier(.5,0,.2,1)', fill:'forwards'});
  try { await sleep(ms); } finally { g.remove(); }
}

/* =====================================================================
   ACT I  ·  Visual concepts -> sequence plan -> assets
   ===================================================================== */
const SEQ = {s1:['seq_scene_1','content'], s2:['seq_scene_2','content'], fin:['seq_finale','finale'], main:['seq_main','main']};
const CONCEPTS = [
  {id:'c1', seq:'s1', role:'background', acq:'retrieve', label:'couple outdoors', query:'romantic couple outdoors ...', cands:['s1_c0','s1_c1','s1_c2'], scores:[3.00, 8.25, 8.75], pick:2},
  {id:'c2', seq:'s1', role:'text', acq:'text', label:'Our Forever Begins'},
  {id:'c3', seq:'s1', role:'decoration', acq:'retrieve', label:'warm light leak', inferred:true, query:'soft warm light leak ...', css:'leak'},
  {id:'c4', seq:'s2', role:'background', acq:'retrieve', label:'venue & guests', query:'wedding venue reception ...', cands:['s2_c0','s2_c1','s2_c2'], scores:[4.00, 6.50, 7.25], pick:2},
  {id:'c5', seq:'s2', role:'text', acq:'text', label:'With Loved Ones'},
  {id:'c9', seq:'fin', role:'background', acq:'generate', label:'floral wreath', prompt:'... a delicate floral wreath ...', img:'backdrop', score:9.00},
  {id:'c10', seq:'fin', role:'subject', acq:'generate', label:'gold rings emblem', inferred:true, prompt:'... interlocking gold rings ...', img:'emblem_raw', matte:'emblem', score:9.00},
  {id:'c7', seq:'fin', role:'text', acq:'text', label:'A & L', script:true},
  {id:'c8', seq:'fin', role:'text', acq:'text', label:'Together Forever', script:true},
  {id:'c11', seq:'fin', role:'decoration', acq:'retrieve', label:'drifting petals', inferred:true, query:'soft pink petals drifting ...', css:'petals'},
  {id:'c12', seq:'main', role:'audio', acq:'retrieve', label:'wedding piano', inferred:true, query:'gentle romantic wedding piano ...', css:'audio'},
];
const CM = Object.fromEntries(CONCEPTS.map(c => [c.id, c]));
const QUERY = [
  ['Create a gentle, refined wedding commemorative short: '], ['first','s1'], [' show '], ["the couple's outdoor photo",'c1'],
  [' together with the title '], ['"Our Forever Begins"','c2'], [', '], ['then','s2'], [' show '],
  ['the wedding venue setup and guests','c4'], [' with the title '], ['"With Loved Ones"','c5'], [' and floral decorations; '],
  ['finally','fin'], [' close with the name mark '], ['"A & L"','c7'], [' and '], ['"Together Forever"','c8'], [', with '],
  ['a floral wreath in the background','c9'], ['.']];

function chipHTML(c) {
  const [ic, al] = ACQ[c.acq];
  return `<div class="chip" data-id="${c.id}" style="--rc:${ROLE[c.role]}"><div class="th">${ic}</div>
    <div class="cb"><div class="cl">${esc(c.label)}</div><div class="cm"><span class="role">${c.role}</span><span>${al}</span></div></div>
    ${c.inferred ? '<span class="inf">✦ inferred</span>' : ''}</div>`;
}
const chipEl = id => $(`#act0 .chip[data-id="${id}"]`);
function addChip(seq, c) { const el = h(chipHTML(c)); $(`#nd-${seq} .slots`).appendChild(el); return el; }
function setThumbImg(th, src) { th.textContent = ''; th.className = 'th'; th.style.backgroundImage = `url(${src})`; }
function addBars(el) { el.innerHTML = Array.from({length:12}, (_, i) => `<i style="animation-delay:${-i * .13}s"></i>`).join(''); }

function buildA0() {
  const legend = ['background','subject','decoration','text','audio'].map(r => `<span style="--rc:${ROLE[r]}"><i></i>${r}</span>`).join('');
  $('#act0').innerHTML = `
  <div class="a0-left">
    <div class="panel"><div class="ph"><i class="pdot"></i>User query <em>comp_01</em></div><div class="q" id="a0q"></div></div>
    <div class="panel sty" id="a0sty"><div class="ph">✦ Film style <em>shared by every query and prompt</em></div>
      <div class="sty-look" id="a0look"></div>
      <div class="sty-row"><span class="sw" style="background:#f4ede1"></span><span class="sw" style="background:#c9a35e"></span><span class="sw" style="background:#a9b7a0"></span><span class="sw" style="background:#7f9677"></span><span class="sw" style="background:#2d332c"></span><span class="sty-font">Our Forever Begins</span></div>
      <div class="sty-fx">effect family · warm light leaks, drifting petals</div></div>
    <div class="panel insp"><div class="ph" id="a0ih">Asset acquisition</div><div id="a0ib"><div class="idle">waiting for the plan …</div></div></div>
  </div>
  <div class="panel">
    <div class="ph">Nested sequence plan <span class="legend">${legend}</span></div>
    <div class="tree" id="a0tree"><svg class="links" id="a0svg"></svg>
      <div class="node main" id="nd-main"><div class="nh"><b>seq_main</b><span>main</span></div><div class="slots row"></div></div>
      <div class="kids">${['s1','s2','fin'].map(k => `<div class="node" id="nd-${k}"><div class="nh"><b>${SEQ[k][0]}</b><span>${SEQ[k][1]}</span></div><div class="slots"></div></div>`).join('')}</div>
    </div>
  </div>`;
}
let a0kids = [];
function drawLinks() {
  const svg = $('#a0svg'); if (!svg || !$('#act0').classList.contains('on')) return;
  const tr = rect($('#a0tree')), m = rect($('#nd-main'));
  svg.innerHTML = a0kids.map(k => {
    const n = rect($('#nd-' + k));
    const x0 = m.left + m.width / 2 - tr.left, y0 = m.bottom - tr.top, x1 = n.left + n.width / 2 - tr.left, y1 = n.top - tr.top, my = (y0 + y1) / 2;
    return `<path class="lk" d="M${x0},${y0} C${x0},${my} ${x1},${my} ${x1},${y1}"/>`;
  }).join('');
}
function insp(head, body) { $('#a0ih').innerHTML = head; $('#a0ib').innerHTML = body; }

async function acqRetrieve(c) {
  const ch = chipEl(c.id); ch.classList.add('busy');
  insp(`<span class="ib-k">🔍 Retrieve + VLM review</span><em>${SEQ[c.seq][0]} · ${c.role}</em>`,
    `<div class="iq">query: "${esc(c.query)}"</div><div class="cands">${c.cands.map(f => `<div class="cand"><img src="${IMG + f}.jpg" alt=""><div class="sbar"><i></i></div><div class="sc">–</div></div>`).join('')}</div>`);
  const cs = $$('#a0ib .cand');
  for (const x of cs) { x.classList.add('on'); await sleep(140); }
  for (let s = 1; s <= 20; s++) {
    cs.forEach((x, i) => { const v = c.scores[i] * s / 20; x.querySelector('.sc').textContent = 'VLM ' + v.toFixed(2); x.querySelector('.sbar i').style.width = v * 10 + '%'; });
    await sleep(40);
  }
  cs.forEach((x, i) => x.classList.add(i === c.pick ? 'win' : 'lose'));
  cs[c.pick].querySelector('.sc').textContent = `VLM ${c.scores[c.pick].toFixed(2)} ✓ selected`;
  await sleep(650);
  const th = ch.querySelector('.th'), src = IMG + c.cands[c.pick] + '.jpg';
  await flyImg(cs[c.pick].querySelector('img'), th, src);
  setThumbImg(th, src); ch.classList.remove('busy'); ch.classList.add('got');
  await sleep(250);
}
function noise(ctx, cv) {
  const d = ctx.createImageData(cv.width, cv.height);
  for (let i = 0; i < d.data.length; i += 4) { const v = Math.random() * 255; d.data[i] = v; d.data[i + 1] = v * .9; d.data[i + 2] = v; d.data[i + 3] = 255; }
  ctx.putImageData(d, 0, 0);
}
async function acqGenerate(c) {
  const ch = chipEl(c.id); ch.classList.add('busy');
  insp(`<span class="ib-k">✨ Generate</span><em>${SEQ[c.seq][0]} · ${c.role}</em>`,
    `<div class="iq">prompt: "${esc(c.prompt)} no text, no typography"</div><div class="gen ${c.matte ? 'sq' : ''}"><img src="${IMG + c.img}.jpg" alt=""><canvas width="64" height="36"></canvas><div class="gstep">denoising 0/30</div></div>`);
  const g = $('#a0ib .gen'), img = $('img', g), cv = $('canvas', g), lab = $('.gstep', g), ctx = cv.getContext('2d');
  for (let s = 0; s <= 30; s++) {
    const f = s / 30;
    if (s % 2 === 0) noise(ctx, cv);
    cv.style.opacity = (1 - f) * .9;
    img.style.filter = `blur(${(1 - f) * 16}px) saturate(${.15 + .85 * f}) brightness(${.6 + .4 * f})`;
    lab.textContent = `denoising ${s}/30`;
    await sleep(45);
  }
  lab.textContent = `VLM review ${c.score.toFixed(2)} ✓`; lab.classList.add('ok');
  await sleep(650);
  const th = ch.querySelector('.th');
  if (c.matte) {
    $('#a0ih').innerHTML = `<span class="ib-k">✂ Foreground matting</span><em>transparent subject for compositing</em>`;
    g.insertAdjacentHTML('beforeend', `<div class="mtop" style="background-image:url(${IMG + c.matte}.png),repeating-conic-gradient(#3a3a48 0 25%,#262632 0 50%)"></div><div class="scan"></div>`);
    lab.textContent = 'background removal'; lab.classList.remove('ok');
    await sleep(60); g.classList.add('matting'); await sleep(1250 / SPEED);
    lab.textContent = 'transparent foreground ✓'; lab.classList.add('ok'); await sleep(400);
    await flyImg($('.mtop', g), th, IMG + c.matte + '.png');
    th.textContent = ''; th.className = 'th t-matte'; th.style.backgroundImage = `url(${IMG + c.matte}.png),repeating-conic-gradient(#3a3a48 0 25%,#262632 0 50%)`;
  } else {
    await flyImg(img, th, IMG + c.img + '.jpg');
    setThumbImg(th, IMG + c.img + '.jpg');
  }
  ch.classList.remove('busy'); ch.classList.add('got');
  await sleep(250);
}
async function acqQuick(c) {
  const ch = chipEl(c.id); ch.classList.add('busy');
  insp(`<span class="ib-k">🔍 Retrieve + VLM review</span><em>${SEQ[c.seq][0]} · ${c.role}</em>`,
    `<div class="iq">query: "${esc(c.query)}"</div><div class="qk t-${c.css}"></div>`);
  if (c.css === 'audio') addBars($('#a0ib .qk'));
  await sleep(800);
  const th = ch.querySelector('.th'); th.textContent = ''; th.className = 'th t-' + c.css;
  if (c.css === 'audio') addBars(th);
  ch.classList.remove('busy'); ch.classList.add('got');
  await sleep(300);
}

async function playA0() {
  buildA0(); a0kids = []; prog(0);
  const q = $('#a0q'), sp = {};
  q.classList.add('typing');
  for (const [t, k] of QUERY) {
    const s = document.createElement('span');
    if (k) { sp[k] = s; s.className = 'hl ' + (SEQ[k] ? 'struct' : 'concept'); if (CM[k]) s.style.setProperty('--rc', ROLE[CM[k].role]); }
    q.appendChild(s); await type(s, t, 11, 2);
  }
  q.classList.remove('typing'); prog(.1); await sleep(350);

  // 1) structure words -> nested sequence hierarchy
  $('#nd-main').classList.add('on'); await sleep(300);
  for (const k of ['s1','s2','fin']) {
    sp[k].classList.add('on'); await sleep(220);
    $('#nd-' + k).classList.add('on'); a0kids.push(k); drawLinks();
    const el = addChip('main', {id:'q_' + k, role:'sequence', acq:'nest', label:SEQ[k][0]});
    await flyLabel(sp[k], el, SEQ[k][0], ROLE.sequence, 520);
    el.classList.add('on'); el.querySelector('.th').className = 'th t-seq';
    await sleep(160);
  }
  prog(.22);

  // 2) explicit visual concepts -> assets with roles
  for (const id of ['c1','c2','c4','c5','c7','c8','c9']) {
    const c = CM[id]; sp[id].classList.add('on');
    const el = addChip(c.seq, c);
    await flyLabel(sp[id], el, c.label, ROLE[c.role], 600);
    el.classList.add('on'); await sleep(110);
  }
  prog(.38);

  // 3) film style + concepts the user never mentioned
  const sty = $('#a0sty'); sty.classList.add('on');
  await type($('#a0look'), 'soft golden-hour live action · floral, romantic', 12, 2);
  await sleep(450);
  for (const id of ['c3','c10','c11','c12']) {
    const c = CM[id], el = addChip(c.seq, c);
    await flyLabel(sty, el, '✦ ' + c.label, ROLE[c.role], 650);
    el.classList.add('on', 'spark'); await sleep(140);
  }
  prog(.5); await sleep(400);

  // 4) acquisition
  insp(`<span class="ib-k">T Text</span><em>content comes straight from the plan</em>`, `<div class="iq">Rendered in the film-style font, so every title stays editable text.</div>`);
  for (const id of ['c2','c5','c7','c8']) {
    const c = CM[id], th = chipEl(id).querySelector('.th');
    th.className = 'th t-text' + (c.script ? ' script' : ''); th.textContent = c.label; chipEl(id).classList.add('got');
    await sleep(200);
  }
  await sleep(300);
  await acqRetrieve(CM.c1); prog(.6);
  await acqQuick(CM.c3);
  await acqRetrieve(CM.c4); prog(.7);
  await acqGenerate(CM.c9); prog(.8);
  await acqGenerate(CM.c10); prog(.9);
  for (const id of ['c11','c12']) { const c = CM[id], th = chipEl(id).querySelector('.th'); th.textContent = ''; th.className = 'th t-' + c.css; if (c.css === 'audio') addBars(th); chipEl(id).classList.add('got'); }
  insp(`<span class="ib-k">✓ Plan complete</span>`,
    `<div class="done-sum"><div><b>4</b>sequences</div><div><b>11</b>assets</div><div><b>4</b>inferred concepts</div></div>
     <div class="iq">Every prepared asset is captioned. Goals, ordered assets and captions go to EditPlanner →</div>`);
  prog(1);
}

/* =====================================================================
   ACT II  ·  Captions -> guidance (EditPlanner)
   ===================================================================== */
const GOAL = 'An intimate opening: the couple in a golden field, the title appearing gently over the footage, warm light drifting across the frame.';
const A1IN = [
  {name:'couple_outdoors.mp4', role:'background', thumb:'s1_c2', frames:['cap1','cap2','cap3'],
   cap:'A young couple in a green, rolling field during golden hour, ending with a close, affectionate embrace; she holds a small bouquet of wildflowers.'},
  {name:'"Our Forever Begins"', role:'text', text:'Our Forever Begins', cap:'Title text "Our Forever Begins" in a regular serif, warm ivory.'},
  {name:'light_leak.mp4', role:'decoration', css:'leak', cap:'A soft, warm orange light leak drifting in from the upper right over a dark background.'}];
const GUIDE = [
  [['function', [['Background shot that opens the film.']]],
   ['temporal_placement', [['Throughout the sequence, from the very beginning.']]],
   ['spatial_layout', [['Fills the frame.']]],
   ['clip_relations', [['Bottom layer; '], ['the title', 1], [' and '], ['the light leak', 2], [' sit above it.']]],
   ['effect_behavior', [['Fades in from black at the beginning.']]]],
  [['function', [['Opening title of the film.']]],
   ['temporal_placement', [['Enters early, once '], ['the shot', 0], [' has faded in, and holds to the end.']]],
   ['spatial_layout', [['Lower right, small serif, clear of '], ['the couple', 0], ["'s faces."]]],
   ['clip_relations', [['Above '], ['the couple footage', 0], [', below '], ['the light leak', 2], ['.']]],
   ['effect_behavior', [['Soft opacity fade-in.']]]],
  [['function', [['Warm atmosphere overlay.']]],
   ['temporal_placement', [['Throughout the sequence.']]],
   ['spatial_layout', [['Full frame, glow from the upper right.']]],
   ['clip_relations', [['Top layer over '], ['the footage', 0], [' and '], ['the title', 1], ['.']]],
   ['effect_behavior', [['Screen blending at low opacity.']]]]];

function thumbHTML(a, cls = '') {
  const c = ['th', cls, a.css ? 't-' + a.css : '', a.text ? 't-text' : ''].join(' ');
  return `<div class="${c}" style="${a.thumb ? `background-image:url(${IMG + a.thumb}.jpg)` : ''}">${a.text ? esc(a.text) : ''}</div>`;
}
function buildA1() {
  $('#act1').innerHTML = `
  <div class="panel a1-goal" id="a1goalp"><div class="ph">Sequence goal q<sub>s</sub> <em>seq_scene_1 · from the asset plan</em></div><div class="goal" id="a1goal"></div></div>
  <div class="a1-grid" id="a1grid"><svg class="a1svg" id="a1svg"></svg>
    <div class="a1-in"><div class="colh">Prepared assets + captions c<sub>s,i</sub></div>
      ${A1IN.map((a, i) => `<div class="icard" id="ic${i}" style="--rc:${ROLE[a.role]}"><div>${thumbHTML(a)}${a.frames ? `<div class="frames">${a.frames.map(f => `<img src="${IMG + f}.jpg" alt="">`).join('')}</div>` : ''}</div>
        <div><div class="iname"><b>${i + 1}</b>${esc(a.name)}<span>${a.role}</span></div><div class="cap" id="cap${i}"></div></div></div>`).join('')}
    </div>
    <div class="a1-core"><div class="orb" id="orb"><div><div class="orb-t">EditPlanner</div><div class="orb-f">f<sub>guide</sub>(q<sub>s</sub>, c<sub>s,1:n</sub>)</div></div></div>
      <div class="orb-note" id="orbn">reads the goal and <b>every</b> caption together,<br>then plans all assets jointly</div></div>
    <div class="a1-out"><div class="colh">Step-level guidance G<sub>s,i</sub> <em>five fields per asset</em></div>
      ${A1IN.map((a, i) => `<div class="gcard" id="gc${i}" style="--rc:${ROLE[a.role]}"><div class="gh">G<sub>s,${i + 1}</sub> · ${esc(a.name)}</div>
        ${GUIDE[i].map(([f]) => `<div class="gf"><b>${f}</b><span></span></div>`).join('')}</div>`).join('')}
      <div class="gnote" id="gnote">Qualitative by design: no timestamps, no coordinates. PREditor sets the numbers in Act III.</div>
    </div>
  </div>`;
}
function relTo(el, base) { const g = rect(base), r = rect(el); return {l:r.left - g.left, t:r.top - g.top, r:r.right - g.left, b:r.bottom - g.top, cx:r.left - g.left + r.width / 2, cy:r.top - g.top + r.height / 2}; }
const curve = (x0, y0, x1, y1, col, cls) => { const mx = (x0 + x1) / 2; return `<path class="${cls}" style="stroke:${col};color:${col}" d="M${x0},${y0} C${mx},${y0} ${mx},${y1} ${x1},${y1}"/>`; };
function pingRef(span, ref) {
  const ic = $('#ic' + ref); ic.classList.add('ping'); setTimeout(() => ic.classList.remove('ping'), 1100);
  const grid = $('#a1grid'), svg = $('#a1svg'); if (!grid || !svg) return;
  const a = relTo(span, grid), b = relTo(ic, grid), col = ROLE[A1IN[ref].role];
  svg.insertAdjacentHTML('beforeend', `<path class="refp" style="stroke:${col};color:${col}" d="M${a.l},${a.cy} C${a.l - 160},${a.cy} ${b.r + 160},${b.cy} ${b.r},${b.cy}"/>`);
  const p = svg.lastElementChild; setTimeout(() => p.classList.add('fade'), 900); setTimeout(() => p.remove(), 1600);
}
async function playA1() {
  buildA1(); prog(0);
  await type($('#a1goal'), GOAL, 10, 2); prog(.08);
  for (let i = 0; i < 3; i++) {
    const c = $('#ic' + i); c.classList.add('on'); await sleep(250);
    for (const f of $$('.frames img', c)) { f.classList.add('lit'); await sleep(230); f.classList.remove('lit'); }
    await type($('#cap' + i), A1IN[i].cap, 14, 2); prog(.08 + .1 * (i + 1));
  }
  const grid = $('#a1grid'), svg = $('#a1svg'), orb = $('#orb'), o = relTo(orb, grid);
  let p = '';
  for (let i = 0; i < 3; i++) { const a = relTo($('#ic' + i), grid); p += curve(a.r, a.cy, o.l, o.cy, ROLE[A1IN[i].role], 'flowp'); }
  const gq = relTo($('#a1goalp'), grid);
  p += `<path class="flowp" style="stroke:#b9a8ff" d="M${o.cx},${gq.b} L${o.cx},${o.t}"/>`;
  svg.innerHTML = p;
  orb.classList.add('think'); $('#orbn').classList.add('on');
  await sleep(1900); prog(.5);
  for (let i = 0; i < 3; i++) {
    const gc = $('#gc' + i); gc.classList.add('on');
    const gr = relTo(gc, grid);
    svg.insertAdjacentHTML('beforeend', curve(o.r, o.cy, gr.l, gr.t + 14, ROLE[A1IN[i].role], 'flowp'));
    await sleep(200);
    const spans = $$('.gf > span', gc);
    for (let f = 0; f < 5; f++) {
      for (const [t, ref] of GUIDE[i][f][1]) {
        const s = document.createElement('span');
        if (ref !== undefined) { s.className = 'ref'; s.style.setProperty('--rc', ROLE[A1IN[ref].role]); }
        spans[f].appendChild(s);
        if (ref !== undefined) pingRef(s, ref);
        await type(s, t, 16, 2);
      }
    }
    prog(.5 + .15 * (i + 1));
  }
  orb.classList.remove('think'); $('#gnote').classList.add('on'); prog(1);
  await sleep(3500);
}

/* =====================================================================
   ACT III  ·  autoregressive composition + editable project
   ===================================================================== */
const DUR1 = 3.6;
const STEPS1 = [
  {name:'couple_outdoors.mp4', thumb:'s1_c2', role:'background', render:'cap3',
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:0, startTimeSeconds:0, endTimeSeconds:3.6, sourceInSeconds:0, sourceOutSeconds:3.6, name:'couple_outdoors.mp4'}},
          {tool:'set_clip_opacity', args:{opacity:{timeSeconds:[0, 0.75], values:[0, 100], interpolation:'linear'}}}],
   apply:[s => { s.clips.foot = {start:0, end:3.6, src:'cap3', name:'couple_outdoors.mp4'}; }, s => { s.clips.foot.fade = [0, .75]; }]},
  {name:'Our Forever Begins', text:'Our Forever Begins', role:'text', render:'r_2.0',
   calls:[{tool:'insert_text_clip', args:{trackIndex:1, startTimeSeconds:0.8, endTimeSeconds:3.6, sourceInSeconds:0, sourceOutSeconds:2.8, name:'Our Forever Begins'}},
          {tool:'set_clip_motion', args:{position:[0.7, 0.8], anchorPoint:[0.5, 0.5]}},
          {tool:'set_clip_opacity', args:{opacity:{timeSeconds:[0.8, 1.2], values:[0, 100], interpolation:'linear'}}}],
   apply:[s => { s.clips.title = {start:.8, end:3.6, text:'Our Forever Begins', pos:[.5, .5]}; }, s => { s.clips.title.pos = [.7, .8]; }, s => { s.clips.title.fade = .4; }]},
  {name:'light_leak.mp4', css:'leak', role:'decoration', render:'r_2.6',
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:2, startTimeSeconds:0, endTimeSeconds:3.6, sourceInSeconds:0, sourceOutSeconds:3.6, name:'light_leak.mp4'}},
          {tool:'set_clip_opacity', args:{opacity:45, blendMode:'screen'}}],
   apply:[s => { s.clips.leak = {start:0, end:3.6, opacity:100, blend:'normal'}; }, s => { s.clips.leak.opacity = 45; s.clips.leak.blend = 'screen'; }]}];

const FF = [
  {seq:'s2', dur:3.5, render:'r_5.0', tracks:['V2','V1'], steps:[
    {name:'venue_guests.mp4', thumb:'s2_c2', role:'background', clip:{tr:'V1', s:0, e:3.5, kind:'vid', label:'venue_guests.mp4'},
     calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:0, startTimeSeconds:0, sourceInSeconds:0, sourceOutSeconds:3.5, name:'venue_guests.mp4'}}]},
    {name:'With Loved Ones', text:'With Loved Ones', role:'text', clip:{tr:'V2', s:0, e:3.5, kind:'txt', label:'T  With Loved Ones'},
     calls:[{tool:'insert_text_clip', args:{trackIndex:1, startTimeSeconds:0, endTimeSeconds:3.5, sourceInSeconds:0, sourceOutSeconds:3.5, name:'With Loved Ones'}},
            {tool:'set_clip_motion', args:{position:[0.5, 0.82]}}]}]},
  {seq:'fin', dur:4.4, render:'r_9.0', tracks:['V5','V4','V3','V2','V1'], steps:[
    {name:'floral_wreath.png', thumb:'backdrop', role:'background', clip:{tr:'V1', s:0, e:4.4, kind:'img', label:'floral_wreath.png'},
     calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:0, startTimeSeconds:0, sourceInSeconds:0, sourceOutSeconds:4.4, name:'floral_wreath.png'}}]},
    {name:'rings_emblem.png', role:'subject', clip:{tr:'V2', s:0.3, e:4.4, kind:'img', label:'rings_emblem.png ◆◆'},
     calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:1, startTimeSeconds:0.3, sourceInSeconds:0, sourceOutSeconds:4.1, name:'rings_emblem.png'}},
            {tool:'set_clip_motion', args:{position:[0.5, 0.31], size:[0.12, 0.2]}},
            {tool:'set_clip_opacity', args:{opacity:{timeSeconds:[0.3, 0.9], values:[0, 100]}}}]},
    {name:'A & L', text:'A & L', role:'text', clip:{tr:'V3', s:0.6, e:4.4, kind:'txt', label:'T  A & L'},
     calls:[{tool:'insert_text_clip', args:{trackIndex:2, startTimeSeconds:0.6, endTimeSeconds:4.4, sourceInSeconds:0, sourceOutSeconds:3.8, name:'A & L'}},
            {tool:'set_clip_motion', args:{position:[0.5, 0.57]}}]},
    {name:'Together Forever', text:'Together Forever', role:'text', clip:{tr:'V4', s:0.9, e:4.4, kind:'txt', label:'T  Together Forever'},
     calls:[{tool:'insert_text_clip', args:{trackIndex:3, startTimeSeconds:0.9, endTimeSeconds:4.4, sourceInSeconds:0, sourceOutSeconds:3.5, name:'Together Forever'}},
            {tool:'set_clip_motion', args:{position:[0.5, 0.68]}}]},
    {name:'drifting_petals.mp4', css:'petals', role:'decoration', clip:{tr:'V5', s:0, e:4.4, kind:'fx', label:'drifting_petals.mp4 ⊕'},
     calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:4, startTimeSeconds:0, sourceInSeconds:0, sourceOutSeconds:4.4, name:'drifting_petals.mp4'}},
            {tool:'set_clip_opacity', args:{opacity:80, blendMode:'screen'}}]}]}];
const MAIN = [
  {name:'seq_scene_1', thumb:'cap3', role:'sequence', clip:{tr:'V1', s:0, e:3.6, kind:'seq', img:'cap3', label:'▣ seq_scene_1', open:'s1'},
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:0, startTimeSeconds:0, sourceInSeconds:0, sourceOutSeconds:3.6, name:'seq_scene_1'}}]},
  {name:'seq_scene_2', thumb:'r_5.0', role:'sequence', clip:{tr:'V2', s:3.5, e:7.0, kind:'seq', img:'r_5.0', label:'▣ seq_scene_2 · track matte'},
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:1, startTimeSeconds:3.5, sourceInSeconds:0, sourceOutSeconds:3.5, name:'seq_scene_2'}},
          {tool:'apply_track_matte_component', args:{matteClipAlias:'circle_reveal', compositeUsing:'matte_alpha'}}]},
  {name:'seq_finale', thumb:'r_9.0', role:'sequence', clip:{tr:'V3', s:6.6, e:11, kind:'seq', img:'r_9.0', label:'▣ seq_finale · track matte'},
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'video', trackIndex:2, startTimeSeconds:6.6, sourceInSeconds:0, sourceOutSeconds:4.4, name:'seq_finale'}},
          {tool:'apply_track_matte_component', args:{matteClipAlias:'circle_reveal', compositeUsing:'matte_alpha'}}]},
  {name:'wedding_piano.mp3', css:'audio', role:'audio', clip:{tr:'A1', s:0, e:11, kind:'aud', label:'♪ wedding_piano.mp3'},
   calls:[{tool:'create_clip_from_project_item', args:{trackType:'audio', trackIndex:0, startTimeSeconds:0, sourceInSeconds:0, sourceOutSeconds:11, name:'wedding_piano.mp3'}}]}];

/* token stream of a tool-call JSON (sub-word pieces, like an LLM decoder) */
function toks(calls) {
  const out = [], P = (t, c) => out.push([t, c]);
  const word = (s, c) => String(s).match(/[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|\s|[^A-Za-z\d\s]/g).forEach(w => P(w, c));
  const val = v => {
    if (Array.isArray(v)) { P('[', 'p'); v.forEach((x, i) => { if (i) P(', ', 'p'); val(x); }); P(']', 'p'); }
    else if (typeof v === 'object') { P('{', 'p'); Object.entries(v).forEach(([k, x], i) => { if (i) P(', ', 'p'); P('"', 'p'); word(k, 'k'); P('": ', 'p'); val(x); }); P('}', 'p'); }
    else if (typeof v === 'number') word(v, 'n');
    else { P('"', 'p'); word(v, 's'); P('"', 'p'); }
  };
  P('{"', 'p'); word('ToolCalls', 'k'); P('": [', 'p'); P('\n', 'w');
  calls.forEach((c, i) => {
    P(' {"', 'p'); word('tool', 'k'); P('": "', 'p'); word(c.tool, 'f'); P('",', 'p'); P('\n  ', 'w');
    P('"', 'p'); word('args', 'k'); P('": ', 'p'); val(c.args); P('}', 'p'); if (i < calls.length - 1) P(',', 'p'); P('\n', 'w');
  });
  P(']}', 'p');
  return out;
}

let st = null, prevM = [], cpos = {x:30, y:30};
const newState = () => ({mode:'live', t:0, playing:true, clips:{}, vis:{V1:true, V2:true, V3:true}, editable:false, demo:false});
const ramp = (t, a, b) => b <= a ? 1 : Math.max(0, Math.min(1, (t - a) / (b - a)));
const f2 = x => +(+x).toFixed(2);

function buildA2() {
  $('#act2').innerHTML = `
  <div class="a2-top">
    <div class="formula"><span class="fk x" data-k="x">x<sub>s,i</sub></span> ∼ p<sub>θ</sub>( · | <span class="fk" data-k="a">a<sub>s,i</sub></span>, <span class="fk" data-k="M">M<sub>s,i</sub></span>, <span class="fk" data-k="R">R<sub>s,i</sub></span>, <span class="fk" data-k="G">G<sub>s,i</sub></span> )</div>
    <div class="seqbar">${[['s1',3],['s2',2],['fin',5],['main',4]].map(([k, n], j) => `${j ? '<span class="arr">→</span>' : ''}<div class="sq" data-k="${k}">${SEQ[k][0]} ${'<i></i>'.repeat(n)}</div>`).join('')}</div>
  </div>
  <div class="a2-msg" id="a2msg"></div>
  <div class="a2-grid">
    <div class="a2-obs" id="a2obs"><div class="colh">Observation C<sub>s,i</sub> <em id="stepLbl"></em></div>
      <div class="obs" data-k="a"><div class="ol">a<sub>s,i</sub> · asset to insert</div><div class="oa" id="oA"></div></div>
      <div class="obs" data-k="G"><div class="ol">G<sub>s,i</sub> · guidance</div><div class="og" id="oG"></div></div>
      <div class="obs" data-k="R"><div class="ol">R<sub>s,i</sub> · current render</div><div class="or" id="oR"><div class="empty">∅ empty sequence</div></div></div>
      <div class="obs" data-k="M"><div class="ol">M<sub>s,i</sub> · metadata</div><pre class="om" id="oM"></pre></div>
    </div>
    <div>
      <div class="dec-h"><span><b>PREditor</b> · autoregressive decoding</span><span id="tokc"></span></div>
      <pre class="dec" id="dec"></pre>
      <div class="dec-h" style="margin-top:10px"><span><b>ToolExecutor</b> · Premiere Pro</span><span id="exl"></span></div>
      <div class="exe" id="exe"></div>
    </div>
    <div class="a2-mon" id="a2mon">
      <div class="monitor" id="mon">
        <div class="lay"><img id="lFoot" alt=""></div>
        <div class="ttl" id="lTitle" spellcheck="false"></div>
        <div class="lay leak" id="lLeak"></div>
        <div class="lay-h" id="hLeak" title="drag to move the light leak"></div>
        <img class="mon-full" id="mFull" alt="">
        <video class="mon-vid" id="mVid" src="static/video/ours_comp01.mp4" muted playsinline loop preload="auto"></video>
        <div class="mon-badge" id="mBadge">seq_scene_1 · render</div><div class="mon-time" id="mTime"></div>
        <button class="mon-play" id="mPlay" title="play / pause">❚❚</button>
      </div>
      <div class="tl" id="tl"></div>
      <div class="ehint" id="ehint"><span>✎ click the title to retype</span><span>✥ drag any layer to move it</span><span>↔ drag a clip to retime, its edge to trim</span><span>👁 toggle a track</span><span>⇄ swap the footage</span><span>seq_main ‹ go back up</span></div>
    </div>
  </div>
  <div class="gcur" id="gcur"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M3 2l7 19 2.6-7.4L20 11z" fill="#fff" stroke="#111" stroke-width="1.5" stroke-linejoin="round"/></svg></div>`;
  bindA2();
}
function msg(html) { const m = $('#a2msg'); if (!m) return; m.innerHTML = html; m.classList.remove('flash'); void m.offsetWidth; m.classList.add('flash'); }
const seqCur = k => $$('#act2 .sq').forEach(e => e.classList.toggle('cur', e.dataset.k === k));
const seqDot = (k, j) => { const d = $$(`#act2 .sq[data-k="${k}"] i`)[j]; if (d) d.classList.add('d'); };
const seqDone = k => { const e = $(`#act2 .sq[data-k="${k}"]`); e.classList.remove('cur'); e.classList.add('done'); };
function flash() { const m = $('#mon'); m.classList.remove('flash'); void m.offsetWidth; m.classList.add('flash'); }
async function lit(k) {
  const o = $(`#act2 .obs[data-k="${k}"]`), f = $(`#act2 .fk[data-k="${k}"]`);
  o.classList.add('lit'); f.classList.add('lit'); await sleep(380); o.classList.remove('lit'); f.classList.remove('lit');
}
function feed(on) { $('#a2obs').classList.toggle('feed', on); $('#act2 .fk.x').classList.toggle('lit', on); $('#dec').classList.toggle('live', on); }
function setObsA(S) {
  $('#oA').innerHTML = thumbHTML(S) + `<div class="oa-n">${esc(S.name)}<span style="color:${ROLE[S.role]}">${S.role}</span></div>`;
  if (S.css === 'audio') addBars($('#oA .th'));
}

/* timeline */
function buildTL(cfg) {
  const tl = $('#tl');
  tl.innerHTML = `<div class="tl-bc">${cfg.bc}</div><div class="tl-body"><div class="tl-heads"><div class="th-sp"></div>
    ${cfg.tracks.map(id => `<div class="th-row"><span>${id}</span>${cfg.live ? `<span class="eye" data-tr="${id}" title="toggle track">👁</span>${id === 'V1' ? '<span class="swap" title="swap footage">⇄</span>' : ''}` : ''}</div>`).join('')}</div>
    <div class="tl-area"><div class="tl-ruler">${cfg.ticks.map(x => `<span style="left:${x / cfg.dur * 100}%">${x}s</span>`).join('')}</div>
    ${cfg.tracks.map(id => `<div class="lane" data-tr="${id}"></div>`).join('')}<div class="tl-ph"></div></div></div>`;
  tl.dataset.dur = cfg.dur;
}
const TL1 = live => ({dur:DUR1, ticks:[0, 1, 2, 3], tracks:['V3', 'V2', 'V1'], live,
  bc: live ? '<a data-go="main">seq_main</a> › <b>seq_scene_1</b> <em style="color:#62627a">· nested sequence</em>' : '<b>seq_scene_1</b>'});
const TLMAIN = {dur:11, ticks:[0, 2, 4, 6, 8, 10], tracks:['V3', 'V2', 'V1', 'A1'], bc:'<b>seq_main</b> <em style="color:#62627a">· double-click a nested sequence to open it</em>'};
function addClip(c, dur) {
  const lane = $(`#tl .lane[data-tr="${c.tr}"]`); if (!lane) return;
  const e = document.createElement('div'); e.className = 'tclip ' + c.kind;
  e.style.left = c.s / dur * 100 + '%'; e.style.width = (c.e - c.s) / dur * 100 + '%';
  if (c.img) e.style.backgroundImage = `linear-gradient(rgba(107,82,224,.62),rgba(107,82,224,.62)),url(${IMG + c.img}.jpg)`;
  if (c.open) e.dataset.open = c.open;
  e.textContent = c.label; lane.appendChild(e);
}
const KMAP = {foot:['V1', 'vid'], title:['V2', 'txt'], leak:['V3', 'fx']};
function syncTL1() {
  for (const [k, c] of Object.entries(st.clips)) {
    const [tr, kind] = KMAP[k], lane = $(`#tl .lane[data-tr="${tr}"]`); if (!lane) continue;
    let e = lane.querySelector(`[data-c="${k}"]`);
    if (!e) { e = document.createElement('div'); e.className = 'tclip ' + kind; e.dataset.c = k; lane.appendChild(e); }
    e.style.left = c.start / DUR1 * 100 + '%'; e.style.width = (c.end - c.start) / DUR1 * 100 + '%';
    const kf = (c.fade ? ' ◆◆' : '') + (k === 'leak' && c.blend === 'screen' ? ' ⊕ screen' : '');
    e.innerHTML = esc(k === 'title' ? 'T  ' + c.text : k === 'foot' ? c.name : 'light_leak.mp4') + `<span class="kf">${kf}</span>`;
    e.classList.toggle('off', !st.vis[tr]);
  }
  $$('#tl .eye').forEach(e => e.classList.toggle('off', !st.vis[e.dataset.tr]));
}
function meta1() {
  const c = st.clips, it = [], dis = tr => st.vis[tr] ? '' : ', "enabled": false';
  if (c.foot) it.push(` "V1": [{"name": "${c.foot.name}", "start": ${f2(c.foot.start)}, "end": ${f2(c.foot.end)}${dis('V1')},\n   "position": [${f2((c.foot.pos || [0, 0])[0])}, ${f2((c.foot.pos || [0, 0])[1])}]` +
    (c.foot.fade ? `,\n   "opacity": {"t": [${c.foot.fade.join(', ')}], "v": [0, 100]}` : '') + '}]');
  if (c.title) it.push(` "V2": [{"name": "${c.title.text}", "start": ${f2(c.title.start)}, "end": ${f2(c.title.end)}${dis('V2')},\n   "position": [${f2(c.title.pos[0])}, ${f2(c.title.pos[1])}]` +
    (c.title.fade ? `,\n   "opacity": {"t": [${f2(c.title.start)}, ${f2(c.title.start + c.title.fade)}], "v": [0, 100]}` : '') + '}]');
  if (c.leak) it.push(` "V3": [{"name": "light_leak.mp4", "start": ${f2(c.leak.start)}, "end": ${f2(c.leak.end)}${dis('V3')},\n   "position": [${f2((c.leak.pos || [0, 0])[0])}, ${f2((c.leak.pos || [0, 0])[1])}], "opacity": ${c.leak.opacity}, "blendMode": "${c.leak.blend}"}]`);
  return ('{"active_sequence": "seq_scene_1",\n "duration": 3.6, "tracks": {' + (it.length ? '\n' + it.join(',\n') + '\n' : '') + '}}').split('\n');
}
function metaList(seq, dur, clips) {
  const it = clips.map(c => ` "${c.tr}": [{"name": "${c.label.replace(/^[▣♪T]\s+/, '').replace(/ [·◆⊕].*$/, '')}", "start": ${c.s}, "end": ${c.e}}]`);
  return (`{"active_sequence": "${seq}",\n "duration": ${dur}, "tracks": {` + (it.length ? '\n' + it.join(',\n') + '\n' : '') + '}}').split('\n');
}
function showM(lines, plain) {
  const pm = new Set(prevM);
  $('#oM').innerHTML = lines.map(l => plain || pm.has(l) ? esc(l) : `<span class="add">${esc(l)}</span>`).join('\n');
  prevM = lines;
}
function refresh1() { syncTL1(); showM(meta1()); }

/* live renderer: the preview is drawn from the metadata state every frame */
let last = 0;
function loop(ts) {
  requestAnimationFrame(loop);
  const dt = last ? Math.min(.1, (ts - last) / 1000) : 0; last = ts;
  if (!st || curAct !== 2 || !$('#mon')) return;
  if (st.mode === 'live') {
    if (st.playing && !paused) { st.t += dt; if (st.t > DUR1) st.t = 0; }
    renderLive();
  } else if (st.mode === 'video') {
    const v = $('#mVid'); setPH(v.currentTime / 11); $('#mTime').textContent = v.currentTime.toFixed(2) + 's / 11.00s';
  }
}
function setPH(f) { const p = $('#tl .tl-ph'); if (p) p.style.left = f * 100 + '%'; }
function renderLive() {
  const t = st.t, c = st.clips;
  const fe = $('#lFoot'), f = c.foot;
  if (f && st.vis.V1 && t >= f.start && t <= f.end) {
    if (fe.dataset.src !== f.src) { fe.src = IMG + f.src + '.jpg'; fe.dataset.src = f.src; }
    fe.style.opacity = f.fade ? ramp(t, f.fade[0], f.fade[1]) : 1;
    const fp = f.pos || [0, 0];
    fe.style.transform = `translate(${fp[0] * 100}%, ${fp[1] * 100}%) scale(${1.10 + .05 * t / DUR1})`;
  } else fe.style.opacity = 0;
  const te = $('#lTitle'), ti = c.title, editing = document.activeElement === te;
  if (ti && (editing || (st.vis.V2 && t >= ti.start && t <= ti.end))) {
    te.style.display = 'block';
    te.style.opacity = editing ? 1 : ti.fade ? ramp(t, ti.start, ti.start + ti.fade) : 1;
    te.style.left = ti.pos[0] * 100 + '%'; te.style.top = ti.pos[1] * 100 + '%';
    if (!editing && te.textContent !== ti.text) te.textContent = ti.text;
  } else te.style.display = 'none';
  const le = $('#lLeak'), lk = c.leak;
  if (lk && st.vis.V3 && t >= lk.start && t <= lk.end) {
    le.style.opacity = lk.opacity / 100 * (.85 + .15 * Math.sin(t * 2.2));
    le.style.mixBlendMode = lk.blend === 'screen' ? 'screen' : 'normal';
    le.style.backgroundPosition = `${-t * 14}px ${t * 4}px`;
    const lp = lk.pos || [0, 0];
    le.style.transform = `translate(${lp[0] * 100}%, ${lp[1] * 100}%)`;
    const hl = $('#hLeak');
    if (hl) { hl.style.left = (86 + lp[0] * 100) + '%'; hl.style.top = (8 + lp[1] * 100) + '%'; }
  } else le.style.opacity = 0;
  setPH(t / DUR1); $('#mTime').textContent = t.toFixed(2) + 's / 3.60s';
}
function monMode(m, still) {
  st.mode = m;
  const full = $('#mFull'), v = $('#mVid');
  if (m === 'still' && still) full.src = IMG + still + '.jpg';
  full.classList.toggle('show', m === 'still');
  v.classList.toggle('show', m === 'video');
  $$('#mon .lay, #lTitle').forEach(e => e.style.visibility = m === 'live' ? 'visible' : 'hidden');
  if (m === 'video') { v.currentTime = 0; v.play().catch(() => {}); } else v.pause();
  $('#mPlay').textContent = '❚❚';
}

/* decoding + execution */
async function decode(calls, ms) {
  const d = $('#dec'); d.innerHTML = '';
  const tk = toks(calls); let n = 0, prev = null;
  const batch = ms < 6 ? 4 : 1;
  for (const [t, c] of tk) {
    const s = document.createElement('span'); s.className = 'tk ' + c + ' cur'; s.textContent = t; d.appendChild(s);
    if (prev) prev.classList.remove('cur'); prev = s; n++;
    $('#tokc').textContent = `t = ${n}`;
    d.scrollTop = d.scrollHeight;
    if (c !== 'w' && n % batch === 0) await sleep(ms);
  }
  if (prev) prev.classList.remove('cur');
}
async function execute(calls, apply, fast) {
  const ex = $('#exe');
  ex.innerHTML = calls.map(c => `<div class="xr"><span class="st"></span><code>${c.tool}</code></div>`).join('');
  const rows = $$('.xr', ex);
  for (let j = 0; j < calls.length; j++) {
    rows[j].classList.add('on', 'run'); await sleep(fast ? 110 : 420);
    if (apply && apply[j]) { apply[j](st); refresh1(); flash(); }
    rows[j].classList.remove('run'); rows[j].classList.add('ok'); await sleep(fast ? 50 : 220);
  }
}
const guideText = i => GUIDE[i].map(([f, segs]) => `<div><b>${f}</b>${esc(segs.map(x => x[0]).join(''))}</div>`).join('');

async function playA2() {
  buildA2(); st = newState(); prevM = []; prog(0);
  buildTL(TL1(false)); monMode('live'); showM(meta1(), true);
  seqCur('s1');
  msg('Inside <b>seq_scene_1</b>, PREditor inserts one asset per step, each time conditioned on everything built so far.');
  await sleep(1200);
  for (let i = 0; i < 3; i++) {
    const S = STEPS1[i];
    $('#stepLbl').textContent = `seq_scene_1 · step i = ${i + 1} / 3`;
    $('#oG').innerHTML = '';
    setObsA(S); await lit('a');
    $('#oG').innerHTML = guideText(i); await lit('G');
    await lit('R'); await lit('M');
    msg(`Decoding x<sub>s,${i + 1}</sub> one token at a time: each token depends on the observation and on every token before it.`);
    feed(true); await decode(S.calls, 15); feed(false);
    msg('<b>ToolExecutor</b> runs the calls: the clip lands on the timeline, the metadata and the render update.');
    await execute(S.calls, S.apply);
    seqDot('s1', i); await sleep(500);
    const src = IMG + S.render + '.jpg';
    msg(i < 2 ? `The new render R and metadata M are fed back: step i = ${i + 2} starts from the result of step ${i + 1}.` : 'seq_scene_1 is complete.');
    await flyImg($('#mon'), $('#oR'), src, 700);
    $('#oR').innerHTML = `<img src="${src}" alt="">`;
    await sleep(900); prog(.12 * (i + 1));
  }
  seqDone('s1');

  msg('Bottom-up: every child sequence is completed and rendered before its parent uses it.');
  for (const F of FF) {
    seqCur(F.seq); prevM = []; const done = [];
    buildTL({dur:F.dur, ticks:[0, 1, 2, 3, 4].filter(x => x < F.dur), tracks:F.tracks, bc:`<b>${SEQ[F.seq][0]}</b>`});
    showM(metaList(SEQ[F.seq][0], F.dur, []), true);
    monMode('still', F.render); $('#mFull').classList.remove('show');
    $('#oR').innerHTML = '<div class="empty">∅ empty sequence</div>';
    for (let j = 0; j < F.steps.length; j++) {
      const S = F.steps[j];
      $('#stepLbl').textContent = `${SEQ[F.seq][0]} · step i = ${j + 1} / ${F.steps.length}`;
      setObsA(S); $('#oG').innerHTML = '<div class="dim">guidance for this asset from EditPlanner</div>';
      feed(true); await decode(S.calls, 3); feed(false);
      await execute(S.calls, null, true);
      addClip(S.clip, F.dur); done.push(S.clip); showM(metaList(SEQ[F.seq][0], F.dur, done));
      const mf = $('#mFull'); mf.classList.add('show'); mf.style.opacity = .25 + .75 * (j + 1) / F.steps.length;
      mf.style.filter = j + 1 < F.steps.length ? `blur(${(F.steps.length - j - 1) * 1.5}px)` : ''; flash();
      seqDot(F.seq, j);
    }
    $('#mFull').style.opacity = ''; $('#mFull').style.filter = ''; $('#mBadge').textContent = SEQ[F.seq][0] + ' · render'; flash();
    $('#oR').innerHTML = `<img src="${IMG + F.render}.jpg" alt="">`;
    seqDone(F.seq); await sleep(900);
    prog(.36 + (F.seq === 's2' ? .08 : .16));
  }

  seqCur('main'); prevM = []; const mdone = [];
  buildTL(TLMAIN); showM(metaList('seq_main', 11, []), true);
  $('#mFull').classList.remove('show'); $('#oR').innerHTML = '<div class="empty">∅ empty sequence</div>';
  msg('<b>seq_main</b>: the finished child sequences are inserted as nested clips, then the music.');
  for (let j = 0; j < MAIN.length; j++) {
    const S = MAIN[j];
    $('#stepLbl').textContent = `seq_main · step i = ${j + 1} / 4`;
    setObsA(S); $('#oG').innerHTML = '<div class="dim">guidance for this child sequence from EditPlanner</div>';
    feed(true); await decode(S.calls, 7); feed(false);
    await execute(S.calls, null, true);
    addClip(S.clip, 11); mdone.push(S.clip); showM(metaList('seq_main', 11, mdone));
    if (S.thumb) { $('#oR').innerHTML = `<img src="${IMG + S.thumb}.jpg" alt="">`; monMode('still', S.thumb); $('#mBadge').textContent = 'seq_main · render'; flash(); }
    seqDot('main', j); await sleep(200);
  }
  seqDone('main'); $('#stepLbl').textContent = 'done';
  msg('The final render of <b>seq_main</b>: the actual output of PRProducer for this request.');
  monMode('video'); $('#mBadge').textContent = 'seq_main · final render'; prog(.85);
  await sleep(5200 / SPEED);
  await editDemo(); prog(1);
}

/* ---------- editable project: ghost-cursor demo, then hands-on ---------- */
function openS1() {
  st.mode = 'live'; buildTL(TL1(true)); monMode('live'); syncTL1();
  $('#mBadge').textContent = 'seq_scene_1 · live preview'; prevM = []; showM(meta1(), true);
  $('#oA').innerHTML = '<div class="oa-n">editing by hand<span style="color:#3fd0ff">no regeneration</span></div>';
  $('#oG').innerHTML = '<div class="dim">every change below is a property edit in the project</div>';
  $('#oR').innerHTML = '<div class="empty">live preview →</div>';
}
function openMain() {
  buildTL(TLMAIN); MAIN.forEach(S => addClip(S.clip, 11)); monMode('video');
  $('#mBadge').textContent = 'seq_main · final render'; prevM = []; showM(metaList('seq_main', 11, MAIN.map(S => S.clip)), true);
}
function toggleTrack(tr) { st.vis[tr] = !st.vis[tr]; refresh1(); }
function swapFoot() {
  const f = st.clips.foot; if (!f) return;
  if (f.src === 'cap3') { f.src = 's1_c1'; f.name = 'couple_bicycle.mp4'; } else { f.src = 'cap3'; f.name = 'couple_outdoors.mp4'; }
  refresh1(); flash();
}
function curEl() { return $('#gcur'); }
function setCur(x, y) { cpos = {x, y}; curEl().style.transform = `translate(${x}px,${y}px)`; }
async function curTo(el, fx = .5, fy = .5, ms = 650) {
  const A = rect($('#act2')), r = rect(el), x = r.left - A.left + r.width * fx, y = r.top - A.top + r.height * fy, c = curEl();
  c.style.opacity = 1;
  const an = c.animate([{transform:`translate(${cpos.x}px,${cpos.y}px)`}, {transform:`translate(${x}px,${y}px)`}], {duration:ms * SPEED, easing:'cubic-bezier(.5,0,.2,1)'});
  setCur(x, y);
  try { await sleep(ms); } finally { an.cancel(); }
}
async function clickFx() {
  const r = document.createElement('div'); r.className = 'rip'; r.style.left = cpos.x + 'px'; r.style.top = cpos.y + 'px';
  $('#act2').appendChild(r); setTimeout(() => r.remove(), 600); await sleep(180);
}
function hideCur() { const c = curEl(); if (c) c.style.opacity = 0; }
function monXY(px, py) { const A = rect($('#act2')), m = rect($('#mon')); return [m.left - A.left + px * m.width, m.top - A.top + py * m.height]; }
async function dragTitleTo(to, ms) {
  const ti = st.clips.title, from = [...ti.pos], n = Math.round(ms / 30);
  for (let k = 1; k <= n; k++) {
    const e = k / n, q = e < .5 ? 2 * e * e : 1 - Math.pow(-2 * e + 2, 2) / 2;
    ti.pos = [from[0] + (to[0] - from[0]) * q, from[1] + (to[1] - from[1]) * q];
    setCur(...monXY(ti.pos[0], ti.pos[1]));
    if (k % 4 === 0 || k === n) refresh1();
    await sleep(30);
  }
}
async function dragClipTo(start, ms) {
  const ti = st.clips.title, s0 = ti.start, n = Math.round(ms / 30), lane = $('#tl .lane[data-tr="V2"]');
  for (let k = 1; k <= n; k++) {
    ti.start = s0 + (start - s0) * k / n;
    const A = rect($('#act2')), L = rect(lane);
    setCur(L.left - A.left + L.width * ti.start / DUR1 + 8, L.top - A.top + L.height / 2);
    st.t = Math.min(DUR1, ti.start + .5);
    if (k % 3 === 0 || k === n) refresh1();
    await sleep(30);
  }
}
async function editDemo() {
  st.editable = true; st.demo = true; $('#a2mon').classList.add('editable');
  msg('<b>The output is a project, not pixels.</b> Every sequence, clip and keyframe stays editable.');
  setCur(...monXY(.5, .5));
  const nest = $('#tl .tclip[data-open="s1"]');
  await curTo(nest, .35, .5, 800); await clickFx(); await sleep(90); await clickFx();
  openS1(); msg('Open the nested <b>seq_scene_1</b>: its layers are all still there.');
  st.t = 2; st.playing = false; await sleep(1000);
  const te = $('#lTitle');
  await curTo(te, .5, .5); await clickFx(); te.classList.add('edit');
  msg('Retype the title …');
  let txt = st.clips.title.text;
  while (txt.length > 4) { txt = txt.slice(0, -1); st.clips.title.text = txt; te.textContent = txt; refresh1(); await sleep(40); }
  for (const ch of 'Story Begins') { txt += ch; st.clips.title.text = txt; te.textContent = txt; refresh1(); await sleep(75); }
  te.classList.remove('edit'); await sleep(450);
  msg('… move it …');
  await dragTitleTo([.3, .18], 1000); await sleep(400);
  msg('… retime its entrance on the timeline …');
  await curTo($('#tl .tclip[data-c="title"]'), .04, .5);
  await dragClipTo(1.6, 800); st.t = 0; st.playing = true; await sleep(1600);
  handOver();
}
function handOver() {
  st.demo = false; hideCur(); $('#ehint').classList.add('on');
  msg('<b>Your turn.</b> Retype the title, drag it, retime it, toggle tracks or swap the footage. The metadata on the left follows every edit.');
  prog(1);
}
const takeOver = () => { if (st && st.demo) { RID++; handOver(); } };
function bindA2() {
  const A = $('#act2'), te = $('#lTitle');
  te.addEventListener('input', () => { st.clips.title.text = te.textContent || ' '; refresh1(); });
  te.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); te.blur(); } });
  te.addEventListener('blur', () => { te.contentEditable = 'false'; te.classList.remove('edit'); if (st) st.playing = true; });
  if (A.dataset.bound) return; A.dataset.bound = 1;
  A.addEventListener('pointerdown', e => {
    const te = $('#lTitle');
    if (!st || !st.editable) return;
    const t = e.target;
    if (t.closest('#mPlay')) {
      if (st.mode === 'live') st.playing = !st.playing; else { const v = $('#mVid'); v.paused ? v.play() : v.pause(); }
      t.textContent = (st.mode === 'live' ? st.playing : !$('#mVid').paused) ? '❚❚' : '▶'; return;
    }
    if (t.closest('.eye')) { takeOver(); toggleTrack(t.closest('.eye').dataset.tr); return; }
    if (t.closest('.swap')) { takeOver(); swapFoot(); return; }
    if (t.closest('[data-go="main"]')) { takeOver(); openMain(); return; }
    if (st.mode !== 'live') return;
    const tc = t.closest('.tclip[data-c]');
    if (tc) {
      const c = st.clips[tc.dataset.c]; if (!c) return;
      takeOver();
      const lane = tc.parentElement, r0 = rect(tc);
      // Grab the first or last 9 px to trim that edge; anywhere else moves the clip.
      const edge = e.clientX - r0.left < 9 ? 'l' : r0.right - e.clientX < 9 ? 'r' : '';
      const s0 = c.start, e0 = c.end;
      dragPointer(e, x => {
        const dt = (x - e.clientX) / rect(lane).width * DUR1;
        if (edge === 'l') c.start = Math.max(0, Math.min(e0 - .3, s0 + dt));
        else if (edge === 'r') c.end = Math.max(c.start + .3, Math.min(DUR1, e0 + dt));
        else { const d = Math.max(-s0, Math.min(DUR1 - e0, dt)); c.start = s0 + d; c.end = e0 + d; }
        refresh1();
      });
      return;
    }
    if (t.closest('.tl-ruler')) {
      // Scrubbing pauses the clock while the pointer is down, then restores the
      // state it had before: dragging alone must not start playback.
      const resume = st.playing;
      takeOver(); st.playing = false;
      const f = x => { const L = rect($('#tl .tl-ruler')); st.t = Math.max(0, Math.min(DUR1, (x - L.left) / L.width * DUR1)); };
      f(e.clientX); dragPointer(e, f, () => { st.playing = resume; }); return;
    }
    if (t.closest('#hLeak')) {
      const lk = st.clips.leak; if (!lk) return;
      takeOver(); lk.pos = lk.pos || [0, 0];
      const m = rect($('#mon')), p0 = [...lk.pos];
      dragPointer(e, (x, y) => {
        lk.pos = [Math.max(-.16, Math.min(.16, p0[0] + (x - e.clientX) / m.width)),
                  Math.max(-.16, Math.min(.16, p0[1] + (y - e.clientY) / m.height))];
        refresh1();
      });
      return;
    }
    if (t.closest('#mon') && !t.closest('#lTitle')) {
      const f = st.clips.foot; if (!f) return;
      takeOver(); f.pos = f.pos || [0, 0];
      const m = rect($('#mon')), p0 = [...f.pos];
      dragPointer(e, (x, y) => {
        f.pos = [Math.max(-.045, Math.min(.045, p0[0] + (x - e.clientX) / m.width)),
                 Math.max(-.045, Math.min(.045, p0[1] + (y - e.clientY) / m.height))];
        refresh1();
      });
      return;
    }
    if (t === te && document.activeElement !== te) {
      takeOver(); e.preventDefault();
      const sx = e.clientX, sy = e.clientY, p0 = [...st.clips.title.pos]; let moved = false;
      dragPointer(e, (x, y) => {
        if (!moved && Math.hypot(x - sx, y - sy) < 4) return; moved = true;
        const m = rect($('#mon'));
        st.clips.title.pos = [Math.max(.05, Math.min(.95, p0[0] + (x - sx) / m.width)), Math.max(.06, Math.min(.94, p0[1] + (y - sy) / m.height))]; refresh1();
      }, () => {
        if (moved) return;
        te.contentEditable = 'true'; te.classList.add('edit'); te.focus(); st.playing = false;
        const r = document.createRange(); r.selectNodeContents(te); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
      });
    }
  });
  A.addEventListener('dblclick', e => { if (st && st.editable && e.target.closest('.tclip[data-open="s1"]')) { takeOver(); openS1(); st.t = 0; st.playing = true; } });
}
function dragPointer(e, move, up) {
  const mv = ev => move(ev.clientX, ev.clientY);
  const u = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', u); if (up) up(); };
  addEventListener('pointermove', mv); addEventListener('pointerup', u);
}

/* =====================================================================
   controller
   ===================================================================== */
const PLAY = [playA0, playA1, playA2];
function setPaused(p) {
  paused = p; $('#flow').classList.toggle('paused', p); $('#flPause').textContent = p ? '▶ Play' : '❚❚ Pause';
  const v = $('#mVid'); if (v && st && st.mode === 'video') p ? v.pause() : v.play().catch(() => {});
}
async function startAct(i) {
  RID++; const my = RID; setPaused(false);
  $$('.ghost,.ghost-img').forEach(e => e.remove());
  curAct = i;
  $$('.fl-tab').forEach((t, j) => { t.classList.toggle('on', j === i); t.querySelector('.bar b').style.width = j < i ? '100%' : '0%'; });
  $$('#flow .act').forEach((a, j) => a.classList.toggle('on', j === i));
  if (i !== 2) { const v = $('#mVid'); if (v) v.pause(); st = null; }
  try {
    await PLAY[i]();
    if (my === RID && i < 2) { await sleep(1600); startAct(i + 1); }
  } catch (e) { if (!(e instanceof Cancel)) console.error(e); }
}
function init() {
  if (!$('#flow')) return;
  $$('.fl-tab').forEach((t, i) => t.addEventListener('click', () => startAct(i)));
  $('#flReplay').addEventListener('click', () => startAct(Math.max(0, curAct)));
  $('#flNext').addEventListener('click', () => startAct((curAct + 1) % 3));
  $('#flPause').addEventListener('click', () => { autoPaused = false; setPaused(!paused); });
  addEventListener('resize', drawLinks);
  requestAnimationFrame(loop);
  const m = location.hash.match(/^#flow([123])$/);
  const io = new IntersectionObserver(([en]) => {
    if (en.isIntersecting) {
      if (curAct < 0) startAct(m ? +m[1] - 1 : 0);
      else if (autoPaused) { autoPaused = false; setPaused(false); }
    } else if (curAct >= 0 && !paused) { autoPaused = true; setPaused(true); }
  }, {threshold:.25});
  io.observe($('#flow'));
}
document.readyState === 'loading' ? addEventListener('DOMContentLoaded', init) : init();
})();
