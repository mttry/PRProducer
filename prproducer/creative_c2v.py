"""Code-to-video (C2V) overlay components: deterministic HTML canvas -> RGBA ProRes 4444 clip.

Used for *semantic decoration* the query asks for (falling petals, confetti, stardust, bokeh, snow)
that stock retrieval rarely returns with a usable alpha. Each template is a pure function of time
(seeded PRNG, no wall clock), so a re-render reproduces the same pixels. The output is an ordinary
prepared effect asset (path, caption with measured alpha evidence, duration) that the Editor
composites with Normal blend through its alpha, exactly like a retrieved alpha overlay.

Design note (2026-11-02): layout stays simple; C2V only adds sparse, edge-weighted ambient layers
that sit below titles and brand. Templates avoid the title band by weighting spawn positions
toward the left/right thirds and the top of the frame.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CHROME = os.environ.get('C2V_CHROME') or next(iter(sorted(glob.glob(
    os.path.expanduser('~/.cache/ms-playwright/chromium-*/chrome-linux/chrome')))), None)
VERSION = 'c2v-overlay-v1'

# Query words -> template. Order matters: the first match wins for one phrase.
KEYWORDS = [
    ('petals', re.compile(r'花瓣|樱花雨|落英|petals?', re.I)),
    ('confetti', re.compile(r'纸屑|彩带|彩纸|confetti|streamers?', re.I)),
    ('snow', re.compile(r'雪花|飘雪|snowflakes?|snowfall', re.I)),
    ('stardust', re.compile(r'星尘|星光粒子|粒子|火花|余烬|萤火|stardust|sparkles?|embers?|particles?', re.I)),
    ('bokeh', re.compile(r'光斑|光点|散景|bokeh', re.I)),
]
DESCRIPTIONS = {
    'petals': 'soft pink and white flower petals drifting and tumbling down across the frame, denser near '
              'the left and right edges, with a clear centre',
    'confetti': 'small colourful paper confetti pieces fluttering down and spinning, denser near the left and '
                'right edges, with a clear centre',
    'snow': 'soft white snowflakes falling gently with slight sway, sparse, denser near the edges',
    'stardust': 'tiny glowing star-dust particles twinkling and drifting slowly upward, sparse, edge-weighted',
    'bokeh': 'large soft out-of-focus light circles drifting slowly, faint and edge-weighted',
}

HTML = r'''<!doctype html><html><head><style>html,body{margin:0;background:transparent;overflow:hidden}
canvas{display:block}</style></head><body><canvas id="c" width="__W__" height="__H__"></canvas><script>
const W=__W__,H=__H__,KIND="__KIND__",PAL=__PAL__,SEED=__SEED__,DUR=__DUR__;
function rng(s){return function(){s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);
 t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
const R=rng(SEED);
// Edge-weighted x: 80% of particles in the outer thirds, the title band stays light.
function edgeX(){const u=R();if(u<0.4)return R()*W*0.33;if(u<0.8)return W*0.67+R()*W*0.33;return R()*W;}
const N={petals:42,confetti:80,snow:90,stardust:120,bokeh:16}[KIND];
const P=[];for(let i=0;i<N;i++){P.push({x:edgeX(),y:R()*H,z:0.45+R()*0.55,r:R()*6.283,vr:(R()-.5)*2.4,
 ph:R()*6.283,sw:20+R()*60,fl:0.8+R()*2.2,c:PAL[Math.floor(R()*PAL.length)],tw:0.6+R()*2.5});}
const ctx=document.getElementById('c').getContext('2d');
function wrap(v,m){return((v%m)+m)%m;}
function petal(s){ctx.beginPath();ctx.moveTo(0,-s);ctx.bezierCurveTo(s*.9,-s*.6,s*.7,s*.7,0,s);
 ctx.bezierCurveTo(-s*.7,s*.7,-s*.9,-s*.6,0,-s);ctx.fill();}
window.renderAt=function(t){ctx.clearRect(0,0,W,H);
 // global envelope: ease in over 0.4 s so the layer never pops.
 const env=Math.min(1,t/0.4);
 for(const p of P){
  if(KIND==='petals'){const fall=H+120,v=55+90*p.z;
   const y=wrap(p.y+v*t,fall)-60,x=wrap(p.x+Math.sin(t*0.9+p.ph)*p.sw+18*t*p.z,W+120)-60;
   const s=(16+20*p.z);ctx.save();ctx.translate(x,y);ctx.rotate(p.r+p.vr*t);
   ctx.scale(Math.cos(t*p.fl+p.ph),1);ctx.globalAlpha=env*(0.55+0.45*p.z);
   const g=ctx.createLinearGradient(0,-s,0,s);g.addColorStop(0,'#ffffff');g.addColorStop(1,p.c);
   ctx.fillStyle=g;petal(s);ctx.restore();}
  else if(KIND==='confetti'){const fall=H+80,v=120+140*p.z;
   const y=wrap(p.y+v*t,fall)-40,x=wrap(p.x+Math.sin(t*1.6+p.ph)*p.sw*0.5,W+80)-40;
   ctx.save();ctx.translate(x,y);ctx.rotate(p.r+p.vr*2*t);ctx.scale(1,Math.cos(t*p.fl*2+p.ph));
   ctx.globalAlpha=env*(0.7+0.3*p.z);ctx.fillStyle=p.c;const w=12+12*p.z;ctx.fillRect(-w/2,-w*0.3,w,w*0.6);ctx.restore();}
  else if(KIND==='snow'){const fall=H+40,v=40+70*p.z;
   const y=wrap(p.y+v*t,fall)-20,x=wrap(p.x+Math.sin(t*0.7+p.ph)*p.sw*0.6,W+40)-20,r=1.5+3.5*p.z;
   const g=ctx.createRadialGradient(x,y,0,x,y,r*2);g.addColorStop(0,'rgba(255,255,255,'+(env*0.9)+')');
   g.addColorStop(1,'rgba(255,255,255,0)');ctx.fillStyle=g;ctx.beginPath();ctx.arc(x,y,r*2,0,6.283);ctx.fill();}
  else if(KIND==='stardust'){const rise=H+40,v=10+28*p.z;
   const y=H-wrap((H-p.y)+v*t,rise)+20,x=wrap(p.x+Math.sin(t*0.5+p.ph)*p.sw*0.4,W);
   const a=env*(0.35+0.65*Math.pow(0.5+0.5*Math.sin(t*p.tw*2+p.ph),2)),r=1.8+3.4*p.z;
   const g=ctx.createRadialGradient(x,y,0,x,y,r*4);g.addColorStop(0,'rgba(255,255,255,'+a+')');
   g.addColorStop(0.25,p.c);g.addColorStop(1,'rgba(0,0,0,0)');ctx.globalAlpha=a;ctx.fillStyle=g;
   ctx.beginPath();ctx.arc(x,y,r*4,0,6.283);ctx.fill();ctx.globalAlpha=1;}
  else if(KIND==='bokeh'){const x=wrap(p.x+8*t*(p.z-.5)*4,W+200)-100,y=wrap(p.y-6*t*p.z,H+200)-100,r=40+80*p.z;
   const a=env*(0.10+0.12*(0.5+0.5*Math.sin(t*p.tw*0.6+p.ph)));
   const g=ctx.createRadialGradient(x,y,r*0.2,x,y,r);g.addColorStop(0,p.c);g.addColorStop(0.8,p.c);
   g.addColorStop(1,'rgba(0,0,0,0)');ctx.globalAlpha=a;ctx.fillStyle=g;ctx.beginPath();ctx.arc(x,y,r,0,6.283);
   ctx.fill();ctx.globalAlpha=1;}
 }};
</script></body></html>'''

DEFAULT_PALETTES = {
    'petals': ['#F6C1D1', '#F9D9E3', '#F3A9C0', '#FFFFFF'],
    'confetti': ['#F2C14E', '#F78154', '#4D9078', '#5FAD56', '#B4436C', '#3E78B2'],
    'snow': ['#FFFFFF'],
    'stardust': ['rgba(255,214,140,0.9)', 'rgba(200,225,255,0.9)', 'rgba(255,240,200,0.9)'],
    'bokeh': ['rgba(255,236,200,1)', 'rgba(255,214,170,1)', 'rgba(220,235,255,1)'],
}


def hex_rgba(color, alpha):
    color = color.lstrip('#')
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f'rgba({r},{g},{b},{alpha})'


def palette_for(kind, film_palette):
    """Petals/confetti borrow the film palette's light colours; glows keep warm light tints."""
    base = DEFAULT_PALETTES[kind]
    if kind in ('petals', 'confetti') and film_palette:
        light = [c for c in film_palette if re.match(r'^#[0-9A-Fa-f]{6}$', c)]
        if kind == 'petals':
            light = [c for c in light if sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) > 450]
        return (light + base)[:6] if light else base
    if kind == 'stardust' and film_palette:
        return [hex_rgba(c, 0.9) for c in film_palette[:2] if re.match(r'^#[0-9A-Fa-f]{6}$', c)] + base[:2]
    return base


def render(kind, out_path, *, seconds=6.0, fps=24, width=1920, height=1080, palette=None, seed=7):
    """Render one overlay to an RGBA ProRes 4444 .mov; returns the prepared-asset dict."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal = palette or DEFAULT_PALETTES[kind]
    html = (HTML.replace('__W__', str(width)).replace('__H__', str(height)).replace('__KIND__', kind)
            .replace('__PAL__', json.dumps(pal)).replace('__SEED__', str(seed))
            .replace('__DUR__', str(seconds)))
    key = hashlib.sha256(f'{VERSION}|{html}|{fps}'.encode()).hexdigest()[:16]
    receipt = out_path.with_suffix('.c2v.json')
    if out_path.is_file() and receipt.is_file() and json.loads(receipt.read_text()).get('key') == key:
        return json.loads(receipt.read_text())['prepared']
    from playwright.sync_api import sync_playwright  # only needed on a cache miss
    frames = Path(tempfile.mkdtemp(prefix='c2v_'))
    try:
        (frames / 'index.html').write_text(html)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, args=['--disable-gpu'])
            page = browser.new_page(viewport={'width': width, 'height': height})
            page.goto((frames / 'index.html').as_uri())
            for i in range(int(round(seconds * fps))):
                page.evaluate(f'window.renderAt({i / fps})')
                page.screenshot(path=str(frames / f'f{i:05d}.png'), omit_background=True)
            browser.close()
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', str(frames / 'f%05d.png'),
                        '-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le',
                        '-alpha_bits', '16', str(out_path)], check=True)
        transparent = alpha_fraction(frames / f'f{int(seconds * fps) // 2:05d}.png')
    finally:
        shutil.rmtree(frames, ignore_errors=True)
    caption = (f'A {seconds:g}-second, {width}x{height} transparent overlay of {DESCRIPTIONS[kind]}. '
               f'Measured alpha evidence: this RGBA source contains transparent pixels '
               f'({transparent:.1%} of the canvas) and visible particle pixels. Composite using its alpha '
               f'with a Normal blend; RGB colors in fully transparent pixels are not a visible background.')
    prepared = {'path': str(out_path), 'caption': caption, 'duration_seconds': float(seconds),
                'source_metadata': {'width': width, 'height': height, 'c2v': {'template': kind, 'version': VERSION,
                                    'palette': pal, 'seed': seed}}}
    receipt.write_text(json.dumps({'key': key, 'prepared': prepared}, indent=1))
    return prepared


def alpha_fraction(png):
    from PIL import Image
    import numpy as np
    alpha = np.asarray(Image.open(png).convert('RGBA'))[..., 3]
    return float((alpha == 0).mean())


# ----------------------------------------------------------- query parsing --

SCENE_SPLIT = re.compile(r'[，,；;。]?\s*(?:再|然后|接着|随后|之后|依次)')
# A decoration keyword inside a quoted title, or written as an all-caps token, is a name
# the film must show, not atmosphere the user asked for: a coffee brand called EMBER is
# not a request for drifting embers. Blanked out to spaces so clause offsets still line up.
NAMES = re.compile(r'"[^"]*"|“[^”]*”|\'[^\']*\'|《[^》]*》|\b[A-Z][A-Z0-9&.\'-]{2,}\b')


def _without_names(text):
    return NAMES.sub(lambda m: ' ' * len(m.group()), text)


def requested_decorations(query, n_content):
    """{'content': {scene_index(0-based): [kinds]}, 'finale': [kinds]} from the user query."""
    body = re.sub(r'整片时长约?\s*\d+\s*秒。?', '', query)
    marks = [m.start() for m in re.finditer(r'最后|结尾|收尾', body)]
    cut = marks[-1] if marks else -1
    content, finale = (body[:cut], body[cut:]) if cut >= 0 else (body, '')
    clauses = [c for c in SCENE_SPLIT.split(content) if c.strip()]
    # Masking keeps every offset, so clause lookup below still works on the original text.
    searchable, finale_searchable = _without_names(content), _without_names(finale)
    result = {'content': {}, 'finale': []}
    for kind, pattern in KEYWORDS:
        for match in pattern.finditer(searchable):
            # A clause-per-scene query pins the decoration to its scene; otherwise every content scene.
            if len(clauses) == n_content:
                offset, index = 0, None
                for i, clause in enumerate(clauses):
                    pos = content.find(clause, offset)
                    if pos <= match.start() < pos + len(clause):
                        index = i
                        break
                    offset = pos + len(clause)
                targets = [index] if index is not None else range(n_content)
            else:
                targets = range(n_content)
            for i in targets:
                kinds = result['content'].setdefault(i, [])
                if kind not in kinds:
                    kinds.append(kind)
            break
        if pattern.search(finale_searchable) and kind not in result['finale']:
            result['finale'].append(kind)
    return result


def inject_semantic_decorations(plan, prepared_by_item, query, out, *, width, height, fps, scenes):
    """Fulfil requested semantic decoration with C2V overlays; returns a receipt (also saved)."""
    style = plan.get('film_style') or {}
    content = [s for s in scenes if s.get('scene_role') == 'content']
    finale = next((s for s in scenes if s.get('scene_role') == 'finale'), None)
    wanted = requested_decorations(query, len(content))
    targets = [(content[i], kinds) for i, kinds in wanted['content'].items() if i < len(content)]
    if finale is not None and wanted['finale']:
        targets.append((finale, wanted['finale']))
    receipt = []
    for scene, kinds in targets:
        kind = kinds[0]
        effects = [a for a in scene['assets'] if a.get('composition_role') == 'effect']
        if effects:
            item, action = effects[0], 'replaced'
            previous = {'query': item.get('query'), 'fulfillment': (item.get('_fulfillment') or {}).get('mode')}
        else:
            item, action, previous = {
                'asset_order': max(a['asset_order'] for a in scene['assets']) + 1, 'type': 'video',
                'composition_role': 'effect', 'asset_class': 'effect', 'effect_role': 'atmosphere',
                'source_asset_id': None, 'source_sequence_id': None, 'prompt': None, 'query': None,
                'text_content': None, 'usage_scope': 'group'}, 'added', None
            scene['assets'].append(item)
        seed = int(hashlib.sha256(f"{plan.get('case_id')}|{scene['sequence_id']}".encode()).hexdigest(), 16) % 100000
        path = Path(out) / 'c2v' / f"{scene['sequence_id']}_{kind}.mov"
        prepared = render(kind, path, seconds=6.0, fps=fps, width=width, height=height,
                          palette=palette_for(kind, style.get('palette')), seed=seed)
        item['query'] = f'C2V overlay: {DESCRIPTIONS[kind]}'
        item['prompt'] = None
        item['_fulfillment'] = {'mode': 'c2v', 'template': kind, 'version': VERSION}
        prepared_by_item[id(item)] = dict(prepared)
        receipt.append({'sequence_id': scene['sequence_id'], 'template': kind, 'action': action,
                        'asset_order': item['asset_order'], 'previous': previous, 'path': prepared['path']})
    (Path(out) / 'c2v_decorations.json').write_text(json.dumps(
        {'version': VERSION, 'requested': wanted, 'applied': receipt}, ensure_ascii=False, indent=1))
    return receipt


if __name__ == '__main__':
    import sys
    kind = sys.argv[1] if len(sys.argv) > 1 else 'petals'
    print(render(kind, f'/tmp/opencode/c2v_{kind}.mov', seconds=3.0))
