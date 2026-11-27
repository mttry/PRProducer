"""Fact-first review v5 (2026-11-06): refined professional criteria + transition-aware sampling + repeats.

Same videos as frontend_factcheck_qwen_gemini_v4_20261106 (ours v7, ours_v8, skill_deepseek, wan3, minimax_h3) plus
ours_v10 (latest: art finale + hand-offs + Editor-predicted transitions; comp_05 re-rendered with the blend fix). Method identity is not sent. Changes vs v4:
- prompt: prompts/review_v5_professional_20261106.txt (same five dimensions and bands; criteria made more
  specific: type/lockup treatment, designed hand-offs, explicit-requirement query checks, image-artefact checks);
- frames (identical procedure for every video): 24 uniform + 4 around each of the two largest luma changes
  (found automatically) + 4 detail frames at <=720p -> 36 images (frames 1-32 at 480p, 33-36 detail);
- 3 independent repeats per reviewer (temperature 0 is not deterministic on these APIs); mean and SD reported.
"""
from prp_config import api_key
import argparse, base64, bisect, copy, csv, hashlib, json, socket, statistics, subprocess, sys, time
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import score_frontend_factcheck_v4 as v4
import score_frontend_qwen_five_100 as prior

TRAIN = prior.TRAIN
OUT = TRAIN / 'asset_library/outputs/frontend_review_v5_20261106'
CACHE = Path(os.environ.get('PRPRODUCER_EVAL_CACHE', '.cache'))
METRICS = prior.METRICS
PROMPT_BODY = (Path(__file__).parent / 'prompts/review_v5_professional_20261106.txt').read_text()
PROMPT = PROMPT_BODY + v4.FACT_PROMPT.replace('1-32', '1-36').replace('frames 1-32', 'frames 1-36')
SCHEMA = copy.deepcopy(v4.SCHEMA)
def _fix(node):
    if isinstance(node, dict):
        if node.get('type') == 'integer' and node.get('maximum') == 32:
            node['maximum'] = 36
        for v in node.values():
            _fix(v)
    elif isinstance(node, list):
        for v in node:
            _fix(v)
_fix(SCHEMA)
REVIEWERS = v4.REVIEWERS
REPEATS = 3
CASES10 = ('comp_01', 'comp_02', 'comp_03', 'comp_04', 'comp_05', 'comp_09', 'comp_11', 'comp_12', 'comp_14', 'comp_15')
V10 = TRAIN / 'asset_library/outputs/ours_model_transitions_v10_20261105/ours'
V9 = TRAIN / 'asset_library/outputs/ours_transitions_v9_20261105/ours'
ART200 = TRAIN / 'asset_library/outputs/bmk200_artfinale_two_editors_20261107/films'
EXTRA_VIDEOS = {**{(c, 'ours_v10'): V10 / c / 'final.mp4' for c in CASES10},
                **{(c, 'ours_v9'): V9 / c / 'final.mp4' for c in CASES10},
                **{(c, 'ours_art200'): ART200 / 'ours' / c / 'final.mp4' for c in CASES10},
                **{(c, 'ds_art200'): ART200 / 'ours_deepseek' / c / 'final.mp4' for c in CASES10}}
save, read = prior.save, prior.read


def probe_pts(video):
    p = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time:format=duration', '-of', 'json', str(video)], timeout=180))
    return [float(f['best_effort_timestamp_time']) for f in p['frames']], float(p['format']['duration'])


def luma_changes(video, fps=12):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'fps={fps},scale=64:36,format=gray',
                          '-f', 'rawvideo', '-'], capture_output=True, timeout=300).stdout
    n = len(raw) // (64 * 36)
    frames = [raw[i * 2304:(i + 1) * 2304] for i in range(n)]
    diffs = [(sum(abs(a - b) for a, b in zip(frames[i], frames[i + 1])) / 2304, (i + 1) / fps) for i in range(n - 1)]
    return diffs


def sample(job):
    d = CACHE / job['sha256']
    d.mkdir(parents=True, exist_ok=True)
    if (d / 'manifest.json').is_file():
        return read(d / 'manifest.json')
    pts, duration = probe_pts(job['video'])
    t0, t1 = pts[0], pts[-1]
    uniform = [t0 + (t1 - t0) * i / 23 for i in range(24)]
    diffs = luma_changes(job['video'])
    edges = []
    for value, t in sorted(diffs, reverse=True):
        if t < 0.8 or t > duration - 0.5 or any(abs(t - e) < 1.5 for e in edges):
            continue
        edges.append(t)
        if len(edges) == 2:
            break
    while len(edges) < 2:      # fewer than two clear changes: densify evenly (same rule for every video)
        edges.append(duration * (len(edges) + 1) / 3)
    dense = [t0 + e + off for e in sorted(edges) for off in (-0.25, 0.0, 0.25, 0.5)]
    targets = sorted(uniform + dense)
    detail = [t0 + (t1 - t0) * f for f in (0.2, 0.45, 0.7, 0.92)]
    def nearest(t):
        r = bisect.bisect_left(pts, t)
        return min([i for i in (r - 1, r) if 0 <= i < len(pts)], key=lambda i: abs(pts[i] - t))
    rows = []
    for n, t in enumerate(targets + detail, 1):
        i = nearest(t)
        height = 480 if n <= len(targets) else 720
        path = d / f'frame_{n:02d}.jpg'
        seek = min(pts[i], pts[-1] - 0.05)
        for back in (0.0, 0.1, 0.2, 0.4):
            subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, seek - back):.4f}', '-i', str(job['video']),
                            '-frames:v', '1', '-vf', f'scale=-2:min({height}\\,ih)', '-q:v', '3', '-y', str(path)],
                           check=True, timeout=120)
            if path.is_file():
                break
        rows.append({'ordinal': n, 'time_seconds': pts[i] - t0, 'detail': n > len(targets), 'path': str(path),
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    m = {'source': job['video'], 'source_sha256': job['sha256'], 'duration_seconds': duration, 'frames': rows,
         'detected_changes_seconds': sorted(edges),
         'sampling': '24 uniform + 4 around each of the 2 largest luma changes (480p) + 4 detail frames (720p)'}
    save(d / 'manifest.json', m)
    return m


def validate(data, s):
    fake = {'frames': [{'ordinal': r['ordinal'], 'time_seconds': r['time_seconds']} for r in s['frames']]}
    src = v4.validate.__code__
    # v4.validate checks frame ids against 1..32; temporarily allow 1..36 by patching its range check
    return _validate36(data, fake)


def _validate36(data, sample):
    import types
    code = v4.validate.__code__.co_consts
    g = dict(v4.validate.__globals__)
    fn = types.FunctionType(v4.validate.__code__, g)
    # replace the literal 32 bound used in frames_check
    import inspect, textwrap
    source = textwrap.dedent(inspect.getsource(v4.validate)).replace('1<=v<=32', '1<=v<=36')
    ns = dict(v4.__dict__)
    exec(source, ns)
    return ns['validate'](data, sample)


def one(job, reviewer, rep):
    dest = OUT / reviewer / f'rep{rep}' / job['case_id'] / job['method']
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'score.json').exists():
        return read(dest / 'score.json')
    s = sample(job)
    if len(s['frames']) != 36:
        raise ValueError(f"expected 36 frames, got {len(s['frames'])}")
    prompt = PROMPT + '\n\nUser-provided design intention:\n' + job['query']
    note = (f"The following 36 images are chronological observations from ONE finished video (frames 33-36 are "
            f"higher-resolution detail frames, also in time order). Actual duration: {s['duration_seconds']:.6f} seconds.")
    blocks = [{'text': prompt}, {'text': note}]
    for f in s['frames']:
        blocks.append({'text': f"Frame {f['ordinal']:02d} at {f['time_seconds']:.3f} seconds{' (detail)' if f['detail'] else ''}:"})
        blocks.append({'image': base64.b64encode(Path(f['path']).read_bytes()).decode()})
    config = REVIEWERS[reviewer]
    if reviewer == 'qwen27b':
        content = [{'type': 'text', 'text': b['text']} if 'text' in b else
                   {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b['image']}} for b in blocks]
        body = {'model': config['model'], 'messages': [{'role': 'user', 'content': content}], 'temperature': 0,
                'max_tokens': v4.MAX_OUTPUT, 'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'fact_first_video_review',
                                                                           'strict': True, 'schema': SCHEMA}}}
        headers = {'Content-Type': 'application/json'}
    else:
        parts = [{'text': b['text']} if 'text' in b else {'inlineData': {'mimeType': 'image/jpeg', 'data': b['image']}}
                 for b in blocks]
        body = {'contents': [{'role': 'user', 'parts': parts}], 'generationConfig': {
            'temperature': 0, 'maxOutputTokens': v4.MAX_OUTPUT, 'responseMimeType': 'application/json',
            'responseSchema': v4.native_schema(SCHEMA)}}
        key = api_key()
        headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    save(dest / 'request_metadata.json', {'model': config['model'], 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
         'video_sha256': job['sha256'], 'frames': [f['time_seconds'] for f in s['frames']], 'repeat': rep,
         'method_identity_in_request': False})
    payload = json.dumps(body).encode()
    last = None
    for attempt in range(1, 5):
        started = time.time()
        try:
            req = urllib.request.Request(config['endpoint'], data=payload, headers=headers)
            with prior.opener().open(req, timeout=300) as r:
                raw = r.read().decode()
            resp = json.loads(raw)
            if reviewer == 'qwen27b':
                actual, choice = resp.get('model'), resp['choices'][0]
                if choice.get('finish_reason') != 'stop':
                    raise ValueError('finish_reason=' + str(choice.get('finish_reason')))
                text = choice['message']['content']
            else:
                actual, choice = resp.get('modelVersion'), resp['candidates'][0]
                if choice.get('finishReason') != 'STOP':
                    raise ValueError('finishReason=' + str(choice.get('finishReason')))
                text = ''.join(p.get('text', '') for p in choice['content']['parts'] if not p.get('thought'))
            text = text.strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            data = json.loads(text)
            validate(data, s)
            data.update(case_id=job['case_id'], method=job['method'], actual_model=actual, repeat=rep,
                        video_sha256=job['sha256'],
                        average_score=sum(data['scores'][k]['score'] for k in METRICS) / 5, finished_at=time.time())
            save(dest / 'score.json', data)
            print(reviewer, rep, job['case_id'], job['method'], data['average_score'], flush=True)
            return data
        except Exception as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError):
                save(dest / f'attempt_{attempt}.json', {'http_status': exc.code, 'body': exc.read().decode(errors='replace')[:2000]})
                time.sleep((20, 60, 120, 180)[attempt - 1])
            else:
                save(dest / f'attempt_{attempt}.json', {'error': f'{type(exc).__name__}: {str(exc)[:500]}'})
    raise last


def jobs():
    base = read(TRAIN / 'asset_library/outputs/frontend_factcheck_qwen_gemini_v4_20261106/gemini31pro/input_manifest.json')['jobs']
    keep = {'ours', 'ours_v8', 'skill_deepseek', 'wan3', 'minimax_h3'}
    out = [j for j in base if j['method'] in keep]
    for (case, method), video in EXTRA_VIDEOS.items():
        if not Path(video).is_file():
            continue
        template = next(j for j in base if j['case_id'] == case)
        out.append({**template, 'method': method, 'method_label': method, 'video': str(video),
                    'sha256': hashlib.sha256(Path(video).read_bytes()).hexdigest()})
    return out


def summarize():
    rows = []
    for reviewer in REVIEWERS:
        for f in (OUT / reviewer).glob('rep*/*/*/score.json'):
            d = read(f)
            rows.append({'reviewer': reviewer, 'repeat': d['repeat'], 'case': d['case_id'], 'method': d['method'],
                         **{k: d['scores'][k]['score'] for k in METRICS}})
    with (OUT / 'all_scores.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['reviewer', 'repeat', 'case', 'method', *METRICS])
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    if 'worker' not in socket.gethostname():
        raise RuntimeError('Worker only')
    ap = argparse.ArgumentParser()
    ap.add_argument('--reviewers', nargs='+', default=list(REVIEWERS))
    ap.add_argument('--repeats', type=int, default=REPEATS)
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'scoring_prompt.txt').write_text(PROMPT)
    save(OUT / 'manifest.json', {'doc': __doc__, 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
                                 'reviewers': {k: REVIEWERS[k]['model'] for k in a.reviewers}, 'repeats': a.repeats,
                                 'jobs': [{k: j[k] for k in ('case_id', 'method', 'video', 'sha256')} for j in jobs()]})
    todo = [(j, r, rep) for j in jobs() if not a.cases or j['case_id'] in a.cases
            for r in a.reviewers for rep in range(1, a.repeats + 1)]
    for j in {j['sha256']: j for j, _, _ in todo}.values():
        sample(j)
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(one, *t): t for t in todo}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                j, r, rep = futures[f]
                print('FAILED', r, rep, j['case_id'], j['method'], type(exc).__name__, str(exc)[:200], flush=True)
    rows = summarize()
    print('DONE', len(rows), 'of', len(todo), flush=True)


if __name__ == '__main__':
    main()
