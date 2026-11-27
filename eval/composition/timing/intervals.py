"""One opacity-independent interval statistic for every saved method."""
import copy
import math
from collections import defaultdict

METRICS = ('timeline_iou', 'source_iou', 'start_mae_seconds', 'end_mae_seconds',
           'source_in_mae_seconds', 'source_out_mae_seconds')
EPS = 1e-6


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid(a, b):
    return finite(a) and finite(b) and b > a


def iou(a, b, c, d):
    if not valid(a, b) or not finite(c) or not finite(d):
        return None
    if d <= c:
        return 0.0
    intersection = max(0.0, min(b, d) - max(a, c))
    return intersection / (b - a + d - c - intersection)


def coalesce(objects):
    """Merge only provably equivalent contiguous cuts, never fill a gap."""
    result = []
    for raw in sorted(objects, key=lambda x: (str(x.get('identity')), x.get('start') if finite(x.get('start')) else math.inf, str(x.get('id', '')))):
        item = copy.deepcopy(raw)
        item.setdefault('members', [item.get('id')])
        prior = next((p for p in reversed(result)
                      if p.get('identity') and p.get('identity') == item.get('identity')
                      and p.get('kind') == item.get('kind')
                      and valid(p.get('start'), p.get('end')) and valid(item.get('start'), item.get('end'))
                      and abs(p['end'] - item['start']) <= EPS), None)
        merge = prior is not None
        if merge and item.get('kind') != 'static':
            merge = valid(prior.get('source_in'), prior.get('source_out')) and valid(item.get('source_in'), item.get('source_out'))
            if merge:
                a = (prior['source_out'] - prior['source_in']) / (prior['end'] - prior['start'])
                b = (item['source_out'] - item['source_in']) / (item['end'] - item['start'])
                merge = abs(prior['source_out'] - item['source_in']) <= EPS and abs(a - b) <= EPS
        if merge:
            prior['end'] = item['end']
            if item.get('kind') != 'static':
                prior['source_out'] = item['source_out']
            prior['members'].extend(item['members'])
        else:
            result.append(item)
    return result


def compare(reference, prediction):
    reference, prediction = coalesce(reference), coalesce(prediction)
    candidates = []
    for i, a in enumerate(reference):
        for j, b in enumerate(prediction):
            if a.get('identity') and a['identity'] == b.get('identity'):
                t = iou(a.get('start'), a.get('end'), b.get('start'), b.get('end'))
                source = iou(a.get('source_in'), a.get('source_out'), b.get('source_in'), b.get('source_out')) if a.get('kind') == 'dynamic' else None
                candidates.append((-(t if t is not None else -1), -(source if source is not None else -1), i, j))
    pairs = []; used_a = set(); used_b = set()
    for _, _, i, j in sorted(candidates):
        if i not in used_a and j not in used_b:
            pairs.append((i, j)); used_a.add(i); used_b.add(j)
    unknown_a = any(not x.get('identity') for x in reference)
    unknown_b = any(not x.get('identity') for x in prediction)
    missing = [i for i, x in enumerate(reference) if i not in used_a and x.get('identity') and not unknown_b]
    extra = [i for i, x in enumerate(prediction) if i not in used_b and x.get('identity') and not unknown_a]
    values = defaultdict(list); unknown = defaultdict(int); not_applicable = defaultdict(int); undefined = defaultdict(int); evidence = []
    for i, j in pairs:
        a, b = reference[i], prediction[j]
        scores = {k: None for k in METRICS}
        scores['timeline_iou'] = iou(a.get('start'), a.get('end'), b.get('start'), b.get('end'))
        for field in ['start', 'end']:
            if valid(a.get('start'), a.get('end')) and finite(b.get(field)):
                scores[field + '_mae_seconds'] = abs(a[field] - b[field])
        dynamic = a.get('kind') == 'dynamic'
        if dynamic:
            scores['source_iou'] = iou(a.get('source_in'), a.get('source_out'), b.get('source_in'), b.get('source_out'))
            for field in ['source_in', 'source_out']:
                if valid(a.get('source_in'), a.get('source_out')) and finite(b.get(field)):
                    scores[field + '_mae_seconds'] = abs(a[field] - b[field])
        for key, value in scores.items():
            if key.startswith('source') and not dynamic:
                not_applicable[key] += 1
            elif value is None:
                unknown[key] += 1
            else:
                values[key].append(value)
        evidence.append(dict(reference=i, prediction=j, scores=scores))
    for side, objects, indices in [('reference', reference, missing), ('prediction', prediction, extra)]:
        for i in indices:
            a = objects[i]
            if valid(a.get('start'), a.get('end')) or side == 'prediction' and finite(a.get('start')) and finite(a.get('end')):
                values['timeline_iou'].append(0.)
            else:
                unknown['timeline_iou'] += 1
            if a.get('kind') == 'dynamic':
                if valid(a.get('source_in'), a.get('source_out')) or side == 'prediction' and finite(a.get('source_in')) and finite(a.get('source_out')):
                    values['source_iou'].append(0.)
                else:
                    unknown['source_iou'] += 1
            else:
                not_applicable['source_iou'] += 1
            for k in ['start_mae_seconds', 'end_mae_seconds']:
                undefined[k] += 1
            for k in ['source_in_mae_seconds', 'source_out_mae_seconds']:
                if a.get('kind') == 'dynamic':
                    undefined[k] += 1
                else:
                    not_applicable[k] += 1
    for objects, used, known_unmatched in [(reference, used_a, set(missing)), (prediction, used_b, set(extra))]:
        for i, a in enumerate(objects):
            if i in used or i in known_unmatched:
                continue
            for k in METRICS:
                if k.startswith('source') and a.get('kind') == 'static':
                    not_applicable[k] += 1
                else:
                    unknown[k] += 1
    invalid = {}
    for name, objects in [('reference', reference), ('prediction', prediction)]:
        for domain, a, b in [('timeline', 'start', 'end'), ('source', 'source_in', 'source_out')]:
            invalid['invalid_' + name + '_' + domain] = sum(
                finite(o.get(a)) and finite(o.get(b)) and o[b] <= o[a]
                for o in objects if domain == 'timeline' or o.get('kind') == 'dynamic')
    return {'metrics': {k: math.fsum(values[k]) / len(values[k]) if values[k] else None for k in METRICS},
            'coverage': {k: dict(measured=len(values[k]), unknown=unknown[k], not_applicable=not_applicable[k], undefined_missing_extra=undefined[k]) for k in METRICS},
            'counts': dict(reference=len(reference), prediction=len(prediction), matched=len(pairs), missing=len(missing), extra=len(extra),
                           unknown_reference=len(reference) - len(pairs) - len(missing), unknown_prediction=len(prediction) - len(pairs) - len(extra), **invalid),
            'pairs': evidence, 'missing': missing, 'extra': extra, 'reference': reference, 'prediction': prediction}
