"""Isolated input-format A/B test; does not change evaluation code or data."""
from prp_config import alias_path
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from self_forcing_dataset_utils import (
    PromptRolloutState, build_self_forced_row, compact_v2_id_map,
    compact_online_state_for_prompt, replace_json_after_label,
    extract_json_after_label, implicit_tool_call_context, row_step_index,
    user_message,
)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def prepare(out):
    source = ROOT / "validation60-cot-think-current-20260926/cases/1070489/train.ms_swift.jsonl"
    rows = {row_step_index(r): r for r in map(json.loads, source.open())}
    history = ROOT / "qwen35_eval_outputs/cot-think-ckpt19127-captioned-online-v2-20260928/multi/rollout/shard_11.jsonl"
    records = {int(r['metadata']['step_index']): r for r in map(json.loads, history.open())
               if str(r['metadata'].get('case_id')) == '1070489'
               and r['metadata'].get('step_index') in (238, 239, 240)}
    state = PromptRolloutState()
    for step in (238, 239, 240):
        record = records[step]
        sf = record['metadata']['self_forcing']
        forced, gt = build_self_forced_row(
            rows[step], state, [], include_rollout_history=False,
            max_history_steps=0,
            omit_current_render=sf['gtCurrentRenderOmitted'],
            current_render_override=sf.get('onlineObservationVideo'),
        )
        if step == 240:
            break
        sequence, asset = implicit_tool_call_context(forced)
        state.apply_tool_calls(record['parsedJson']['ToolCalls'],
            gt_project_state=gt, default_sequence_alias=sequence,
            default_project_item_alias=asset)
    # Worker and workspace see the same shared data under different mount names.
    def remap(v):
        if isinstance(v, str):
            return str(alias_path(v))
        if isinstance(v, list):
            return [remap(x) for x in v]
        if isinstance(v, dict):
            return {k: remap(x) for k, x in v.items()}
        return v
    forced = remap(forced)
    save(out / 'baseline.row.json', forced)
    save(out / 'historical_prediction.json', records[240])
    print('Prepared SFT online input for case 1070489 step 240', flush=True)


def infer(out, url):
    from prproducer.audio_caption_input import replace_audio_inputs
    from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient, openai_messages
    row = json.loads((out / 'baseline.row.json').read_text())
    row = replace_audio_inputs(row)
    messages = openai_messages(row)  # Sample and encode videos once for both arms.
    variant = copy.deepcopy(messages)
    changes = []
    for message in variant:
        if message['role'] != 'user':
            continue
        parts = message['content']
        if isinstance(parts, str):
            parts = [{'type': 'text', 'text': parts}]
            message['content'] = parts
        for part in parts:
            if part.get('type') != 'text' or 'project_state_json:\n' not in part['text']:
                continue
            text = part['text']
            obj, start, end = extract_json_after_label(text, 'project_state_json')
            original = copy.deepcopy(obj)
            for seq in obj['project'].get('sequences', []):
                for track_key in ('video_tracks', 'audio_tracks'):
                    for track in seq.get(track_key, []):
                        for clip in track.get('clips', []):
                            for old, new in (('start', 'startTimeSeconds'), ('end', 'endTimeSeconds')):
                                if old in clip:
                                    value = clip[old]
                                    assert isinstance(value, dict) and set(value) == {'seconds'}, value
                                    assert new not in clip
                                    clip[new] = clip.pop(old)['seconds']
                                    changes.append({'clip': clip.get('name'), 'track': track['index'],
                                                    'from': old, 'to': new, 'value': clip[new]})
            part['text'] = text[:start] + json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + text[end:]
            # Verify nothing other than these clip start/end fields changed.
            reverted = copy.deepcopy(obj)
            for seq in reverted['project'].get('sequences', []):
                for tk in ('video_tracks', 'audio_tracks'):
                    for tr in seq.get(tk, []):
                        for c in tr.get('clips', []):
                            for old, new in (('start', 'startTimeSeconds'), ('end', 'endTimeSeconds')):
                                if new in c and old not in c:
                                    c[old] = {'seconds': c.pop(new)}
            assert reverted == original
    assert changes
    def media_hashes(ms):
        return [hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
                for m in ms if isinstance(m['content'], list) for p in m['content'] if p['type'] != 'text']
    assert media_hashes(messages) == media_hashes(variant)
    client = Qwen35VllmEvalClient(url, 'qwen3.5-9b', 11000, timeout_seconds=300)
    settings = {'model': 'qwen3.5-9b', 'temperature': 0, 'seed': 0, 'max_tokens': 4096}
    save(out / 'experiment_manifest.json', {'case': '1070489', 'step': 240,
        'inputHistory': 'SFT ckpt19127 online state and video',
        'server': url, 'settings': settings, 'thinking': 'unchanged server default',
        'changes': changes, 'mediaHashes': media_hashes(messages),
        'localIdMap': compact_v2_id_map(row)})
    for arm, ms in (('A_original', messages), ('B_flat_time', variant)):
        # Save readable exact text and media hashes without duplicating encoded videos.
        readable = copy.deepcopy(ms)
        for m in readable:
            if isinstance(m['content'], list):
                for p in m['content']:
                    if p['type'] != 'text':
                        for k in list(p):
                            if k != 'type': p[k] = '<identical encoded media; see manifest hash>'
        save(out / f'{arm}.input.json', readable)
    results = []
    for rep in range(2):
        for arm, ms in (('A_original', messages), ('B_flat_time', variant)):
            t = time.monotonic()
            response = client.post('/v1/chat/completions', dict(settings, messages=ms))
            save(out / f'{arm}.repeat{rep + 1}.response.json', response)
            msg = response['choices'][0]['message']
            results.append({'arm': arm, 'repeat': rep + 1, 'elapsed': time.monotonic()-t,
                'reasoning': msg.get('reasoning') or msg.get('reasoning_content'),
                'content': msg.get('content'), 'usage': response.get('usage'),
                'finishReason': response['choices'][0].get('finish_reason')})
            save(out / 'results.json', results)
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)


def verify_fixed(out, url):
    from prproducer.audio_caption_input import replace_audio_inputs
    from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient, openai_messages
    row = json.loads((out / 'baseline.row.json').read_text())
    user = user_message(row)
    state, _, _ = extract_json_after_label(user['content'], 'project_state_json')
    user['content'] = replace_json_after_label(
        user['content'], 'project_state_json', compact_online_state_for_prompt(state))
    save(out / 'fixed.row.json', row)
    messages = openai_messages(replace_audio_inputs(row))
    response = Qwen35VllmEvalClient(url, 'qwen3.5-9b', 11000, 300).post(
        '/v1/chat/completions', {'model': 'qwen3.5-9b', 'messages': messages,
                               'temperature': 0, 'seed': 0, 'max_tokens': 4096})
    save(out / 'fixed.response.json', response)
    print(json.dumps(response['choices'][0], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('prepare', 'infer', 'fixed'), required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:8035')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == 'prepare':
        prepare(args.output_dir)
    elif args.mode == 'infer':
        infer(args.output_dir, args.url)
    else:
        verify_fixed(args.output_dir, args.url)
