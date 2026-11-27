"""Review v6 (2026-11-08): seven dimensions, severity-anchored realism, same blind protocol.

Changes from v5, each with the measurement that motivated it (evidence in metric_audit.json):
- added visual_richness and style_consistency: v5 had no dimension covering layered visual substance or
  cross-scene coherence, which is where the "monotonous" complaint actually lives;
- timing and transition correlated 0.81 under v5 (Gemini, n=267) -> their definitions are now disjoint
  (timing = allocation/holds only; transition = mechanism/continuity/technical);
- realism is severity-anchored to the recorded defect rows. Under v5, Gemini recorded anatomy/physics defects
  in 40% of wan3 judgments vs 17% for ours_v9, yet scored wan3 76.6 and ours_v9 77.3 — the recorded evidence
  did not drive the score. The anchor is the same mapping for every video;
- qwen38-27b-xp recorded ZERO defect rows in 267/267 v5 judgments (realism always ~92): its realism scores
  are reported but not used as the realism evidence; Gemini is primary for that dimension;
- query_relevance is KEPT and unweighted-equal: it has the lowest correlation with the other dimensions
  (0.37-0.62 under v5), i.e. it measures something the others do not. It is not removed and not re-weighted.
Blind: method identity is never sent. Same prompt, frames and conditions for every method.
"""
from prp_config import api_key
import argparse, base64, csv, hashlib, json, socket, statistics, sys, time
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import score_review_v5_20261106 as v5  # noqa: E402
import score_frontend_factcheck_v4 as v4
import score_frontend_qwen_five_100 as prior

TRAIN = v5.TRAIN
OUT = TRAIN / 'asset_library/outputs/frontend_review_v6_20261108'
METRICS = ['timing', 'layout', 'visual_richness', 'transition', 'style_consistency',
           'query_relevance', 'visual_realism']
PROMPT_BODY = (Path(__file__).parent / 'prompts/review_v6_professional_20261108.txt').read_text()
FACT = v4.FACT_PROMPT.replace('1-32', '1-36').replace('frames 1-32', 'frames 1-36')
FACT = FACT.replace("Timing references scenes/elements; layout references layouts;",
                    "Timing references scenes/elements; layout references layouts; visual_richness references "
                    "layouts/scenes; style_consistency references layouts/transitions/scenes;")
PROMPT = PROMPT_BODY + FACT
STR = {'type': 'string'}
def obj(p): return {'type': 'object', 'properties': p, 'required': list(p), 'additionalProperties': False}
SCHEMA = json.loads(json.dumps(v5.SCHEMA))
SCHEMA['properties']['scores'] = obj({k: obj({'score': {'type': 'integer', 'minimum': 1, 'maximum': 100},
                                              'evidence_ids': {'type': 'array', 'items': STR}, 'reason': STR})
                                      for k in METRICS})
REVIEWERS = v5.REVIEWERS
V11 = TRAIN / 'asset_library/outputs/ours_v11_styles_20261108/ours'
V12 = TRAIN / 'asset_library/outputs/ours_v12_layout_20261109/ours'
save, read = prior.save, prior.read


def validate(data, sample):
    facts = data['facts']
    groups = ['scenes', 'elements', 'layouts', 'transitions', 'realism']
    if set(facts) != set(groups):
        raise ValueError('Wrong fact groups')
    ids, by = {}, {}
    for g in groups:
        by[g] = set()
        for row in facts[g]:
            if not row['id'] or row['id'] in ids:
                raise ValueError('Duplicate/empty fact ID')
            ids[row['id']] = row; by[g].add(row['id'])
            for v in row.get('evidence_frames', row.get('visible_frames', [])):
                if type(v) is not int or not 1 <= v <= 36:
                    raise ValueError('Invalid frame reference')
    if not facts['scenes'] or not facts['elements'] or not facts['layouts']:
        raise ValueError('Incomplete fact table')
    if {r['check_type'] for r in facts['realism']} != {'anatomy_geometry', 'physical_interaction',
                                                       'lighting_material', 'temporal_consistency',
                                                       'fake_appearance'}:
        raise ValueError('Missing realism check category')
    allowed = {'timing': by['scenes'] | by['elements'], 'layout': by['layouts'],
               'visual_richness': by['layouts'] | by['scenes'] | by['elements'],
               'transition': by['transitions'] or by['scenes'],
               'style_consistency': by['layouts'] | by['transitions'] | by['scenes'] | by['elements'],
               'query_relevance': by['elements'] | by['scenes'], 'visual_realism': by['realism']}
    for k in METRICS:
        cited = data['scores'][k]['evidence_ids']
        if not cited or any(i not in ids for i in cited):
            raise ValueError('Unknown score evidence: ' + k)
        if not any(i in allowed[k] for i in cited):
            raise ValueError('Missing primary score evidence: ' + k)
    # the realism anchor is checked, not silently trusted
    majors = [r for r in facts['realism'] if r['finding'] == 'observed_defect']
    score = data['scores']['visual_realism']['score']
    if not majors and score < 73:
        raise ValueError('visual_realism below 73 with no recorded defect row')
    return True


def one(job, reviewer, rep):
    dest = OUT / reviewer / f'rep{rep}' / job['case_id'] / job['method']
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'score.json').exists():
        return read(dest / 'score.json')
    s = v5.sample(job)
    prompt = PROMPT + '\n\nUser-provided design intention:\n' + job['query']
    note = (f"The following {len(s['frames'])} images are chronological observations from ONE finished video "
            f"(the last four are higher-resolution detail frames, also in time order). Actual duration: "
            f"{s['duration_seconds']:.6f} seconds.")
    blocks = [{'text': prompt}, {'text': note}]
    for f in s['frames']:
        blocks.append({'text': f"Frame {f['ordinal']:02d} at {f['time_seconds']:.3f} seconds"
                               f"{' (detail)' if f['detail'] else ''}:"})
        blocks.append({'image': base64.b64encode(Path(f['path']).read_bytes()).decode()})
    cfg = REVIEWERS[reviewer]
    if reviewer == 'qwen27b':
        content = [{'type': 'text', 'text': b['text']} if 'text' in b else
                   {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b['image']}} for b in blocks]
        body = {'model': cfg['model'], 'messages': [{'role': 'user', 'content': content}], 'temperature': 0,
                'max_tokens': v4.MAX_OUTPUT, 'chat_template_kwargs': {'enable_thinking': False},
                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'fact_first_video_review',
                                                                           'strict': True, 'schema': SCHEMA}}}
        headers = {'Content-Type': 'application/json'}
    else:
        parts = [{'text': b['text']} if 'text' in b else
                 {'inlineData': {'mimeType': 'image/jpeg', 'data': b['image']}} for b in blocks]
        body = {'contents': [{'role': 'user', 'parts': parts}],
                'generationConfig': {'temperature': 0, 'maxOutputTokens': v4.MAX_OUTPUT,
                                     'responseMimeType': 'application/json',
                                     'responseSchema': v4.native_schema(SCHEMA)}}
        key = api_key()
        headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    save(dest / 'request_metadata.json', {'model': cfg['model'], 'repeat': rep,
         'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(), 'video_sha256': job['sha256'],
         'frames': [f['time_seconds'] for f in s['frames']], 'method_identity_in_request': False})
    payload = json.dumps(body).encode()
    last = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(cfg['endpoint'], data=payload, headers=headers)
            with prior.opener().open(req, timeout=300) as r:
                raw = r.read().decode()
            resp = json.loads(raw)
            if reviewer == 'qwen27b':
                ch = resp['choices'][0]
                if ch.get('finish_reason') != 'stop':
                    raise ValueError('finish_reason=' + str(ch.get('finish_reason')))
                text, actual = ch['message']['content'], resp.get('model')
            else:
                ch = resp['candidates'][0]
                if ch.get('finishReason') != 'STOP':
                    raise ValueError('finishReason=' + str(ch.get('finishReason')))
                text = ''.join(p.get('text', '') for p in ch['content']['parts'] if not p.get('thought'))
                actual = resp.get('modelVersion')
            text = text.strip()
            if text.startswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            data = json.loads(text)
            validate(data, s)
            data.update(case_id=job['case_id'], method=job['method'], actual_model=actual, repeat=rep,
                        video_sha256=job['sha256'],
                        average_score=sum(data['scores'][k]['score'] for k in METRICS) / len(METRICS),
                        finished_at=time.time())
            save(dest / 'score.json', data)
            print(reviewer, rep, job['case_id'], job['method'], round(data['average_score'], 1), flush=True)
            return data
        except Exception as exc:
            last = exc
            save(dest / f'attempt_{attempt}.json', {'error': f'{type(exc).__name__}: {str(exc)[:600]}'})
            time.sleep((15, 45, 90, 150)[attempt - 1])
    raise last


def jobs():
    rows = v5.jobs()
    for c in ('comp_01', 'comp_03', 'comp_04', 'comp_09', 'comp_15'):
        video = V11 / c / 'final.mp4'
        if video.is_file():
            t = next(j for j in rows if j['case_id'] == c)
            rows.append({**t, 'method': 'ours_v11', 'video': str(video),
                         'sha256': hashlib.sha256(video.read_bytes()).hexdigest()})
    for c in ('comp_01', 'comp_02', 'comp_03', 'comp_04', 'comp_05', 'comp_09', 'comp_11', 'comp_12',
              'comp_14', 'comp_15'):
        video = V12 / c / 'final.mp4'
        if video.is_file():
            t = next((j for j in rows if j['case_id'] == c), None)
            if t is not None:
                rows.append({**t, 'method': 'ours_v12', 'video': str(video),
                             'sha256': hashlib.sha256(video.read_bytes()).hexdigest()})
    return rows


def summarize():
    rows = []
    for rv in REVIEWERS:
        for f in (OUT / rv).glob('rep*/*/*/score.json'):
            d = read(f)
            rows.append({'reviewer': rv, 'repeat': d['repeat'], 'case': d['case_id'], 'method': d['method'],
                         **{k: d['scores'][k]['score'] for k in METRICS}})
    with (OUT / 'all_scores.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['reviewer', 'repeat', 'case', 'method', *METRICS])
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    assert 'worker' in socket.gethostname()
    ap = argparse.ArgumentParser()
    ap.add_argument('--reviewers', nargs='+', default=list(REVIEWERS))
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'scoring_prompt.txt').write_text(PROMPT)
    allj = jobs()
    save(OUT / 'manifest.json', {'doc': __doc__, 'metrics': METRICS,
         'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
         'reviewers': {k: REVIEWERS[k]['model'] for k in a.reviewers}, 'repeats': a.repeats,
         'realism_anchor': 'severity bands tied to recorded defect rows; validated on parse',
         'jobs': [{k: j[k] for k in ('case_id', 'method', 'video', 'sha256')} for j in allj]})
    todo = [(j, r, rep) for j in allj
            if (not a.cases or j['case_id'] in a.cases) and (not a.methods or j['method'] in a.methods)
            for r in a.reviewers for rep in range(1, a.repeats + 1)]
    for j in {j['sha256']: j for j, _, _ in todo}.values():
        v5.sample(j)
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(one, *t): t for t in todo}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                j, r, rep = futures[f]
                print('FAILED', r, rep, j['case_id'], j['method'], type(exc).__name__, str(exc)[:200], flush=True)
    print('DONE', len(summarize()), 'of', len(todo), flush=True)


if __name__ == '__main__':
    main()
