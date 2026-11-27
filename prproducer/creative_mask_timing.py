"""Measured timing policy for scene handoff mattes (not decorative effects)."""
from __future__ import annotations

import math

OVERLAP_SECONDS = .6
MIN_REVEAL_SECONDS = .35
MAX_SPEED_FACTOR = None  # complete-source policy; no artificial upper speed cap
CANDIDATE_LIMIT = 8


def choose_candidate(candidates):
    """Select reviewed complete-source reveals; never crop to meet a speed cap."""
    rows=[]
    for candidate in candidates:
        row=dict(candidate);motion=row.get('motion') or {}
        start,end=motion.get('reveal_start_seconds'),motion.get('reveal_end_seconds')
        valid=(row.get('acceptable') is True and not motion.get('static')
               and (motion.get('persists_after_end') or motion.get('normalizable'))
               and isinstance(start,(int,float)) and isinstance(end,(int,float))
               and math.isfinite(start) and math.isfinite(end) and 0<=start<end)
        row.update(eligible=False,retime_feasible=False,crop_seconds=0)
        if valid:
            speed=max(1.,end/OVERLAP_SECONDS)
            feasible=(end-start)/speed>=MIN_REVEAL_SECONDS-1e-4
            row.update(reveal_duration=end-start,reveal_end_rel=end,speed_factor=speed,
                       target_reveal_end_rel=end/speed,retime_feasible=feasible,
                       eligible=feasible and speed==1.)
        rows.append(row)
    report={'H':OVERLAP_SECONDS,'candidates':rows,'selected_index':None,'mode':'crossfade',
            'crop_seconds':0,'reason':'No reviewed complete-source dynamic reveal meets handoff timing'}
    native=[r for r in rows if r['eligible']]
    usable=native or [r for r in rows if r['retime_feasible']]
    if usable:
        chosen=max(usable,key=lambda r:r['overall_score'])
        report.update(selected_index=chosen['candidate_index'],mode='native' if native else 'uniform_full_source',
                      speed_factor=chosen['speed_factor'],target_reveal_end_rel=chosen['target_reveal_end_rel'],
                      reason='Complete-source reveal; uniform acceleration only; zero temporal crop')
    return report



def mask_duration(source_seconds, scene_seconds, reveal_end_rel):
    seconds = min(source_seconds, scene_seconds)
    if not 0 <= reveal_end_rel <= min(OVERLAP_SECONDS, seconds) + 1e-6:
        raise ValueError('Mask reveal must complete before scene1 ends and before the mask clip ends')
    return seconds


def apply_review_policy(decision, evidence):
    """Add measurements to the review receipt and override only its selection."""
    rows = []
    for score in decision['candidates']:
        i = score['candidate_index']
        rows.append({k: score[k] for k in ('candidate_index', 'overall_score', 'acceptable')})
        rows[-1].update(path=evidence[i]['path'], motion=(evidence[i]['metadata'].get(
            'alpha_validation') or {}).get('matte_motion') or {})
    report = choose_candidate(rows)
    decision.update(selected_index=report['selected_index'], mask_timing=report)
    return report
