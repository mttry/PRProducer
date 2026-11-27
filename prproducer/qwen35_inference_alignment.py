"""Training-compatible serialization for local Qwen3.5 vLLM clients."""
import json
from pathlib import Path


def make_contract(tokenizer, model, generation):
    expected_text = tokenizer['eos_token']
    if isinstance(expected_text, dict):
        expected_text = expected_text['content']
    decoder = {int(key): value['content'] for key, value in tokenizer['added_tokens_decoder'].items()}
    expected = next(key for key, value in decoder.items() if value == expected_text)
    declared = set()
    for source in [model, generation]:
        ids = source.get('eos_token_id', [])
        declared.update([ids] if isinstance(ids, int) else (ids or []))
    blocked = sorted(declared - {expected})
    words = []
    for token in blocked:
        word = decoder[token]
        if not (word.startswith('<|') and word.endswith('|>')):
            raise ValueError('Refusing to suppress a non-control model EOS token')
        words.append(word)
    return {'expected_stop_token_id': expected, 'expected_stop_token': expected_text,
            'blocked_incompatible_model_eos_ids': blocked, 'blocked_control_tokens': words,
            'source': 'training tokenizer EOS; model/generation metadata mismatch'}


def load_contract(model_root):
    root = Path(model_root)
    tokenizer = json.loads((root / 'tokenizer_config.json').read_text())
    if 'added_tokens_decoder' not in tokenizer:
        tokens = json.loads((root / 'tokenizer.json').read_text())['added_tokens']
        tokenizer['added_tokens_decoder'] = {str(token['id']): {'content': token['content']}
                                             for token in tokens}
    return make_contract(tokenizer, json.loads((root/'config.json').read_text()),
                         json.loads((root/'generation_config.json').read_text()))


def apply_contract(payload, contract):
    result = dict(payload)
    result['stop_token_ids'] = [contract['expected_stop_token_id']]
    words = list(dict.fromkeys([*result.get('bad_words', []), *contract['blocked_control_tokens']]))
    if words:
        result['bad_words'] = words
    return result


def validate_completion_stop(prediction):
    """Primary EOS has stop_reason=None; explicit stop IDs have a numeric reason."""
    expected = prediction['eos_alignment']['expected_stop_token_id']
    if prediction.get('finishReason') == 'stop':
        trace = prediction['generation_token_trace']
        ids = trace.get('completion_token_ids') or []
        if not ids or ids[-1] != expected or trace.get('stop_reason') not in (None, expected):
            raise ValueError('Completion stopped on a token inconsistent with training EOS')

import copy


def ordered_media_messages(messages):
    """Place explicit media markers in the training text's original positions."""
    result = copy.deepcopy(messages)
    for message in result:
        if not isinstance(message['content'], list):
            continue
        parts=message['content']
        # A shared client and a recovery wrapper may both apply alignment.
        # Recognize our single-text-plus-attachments form without adding markers twice.
        if parts and parts[0].get('type')=='text' and all(p.get('type') in ['image_url','video_url'] for p in parts[1:]):
            value=parts[0]['text']
            if (value.count('<|vision_start|><|image_pad|><|vision_end|>')==sum(p.get('type')=='image_url' for p in parts[1:])
                    and value.count('<|vision_start|><|video_pad|><|vision_end|>')==sum(p.get('type')=='video_url' for p in parts[1:])):
                continue
        text, media = [], []
        for part in message['content']:
            kind = part['type']
            if kind == 'text':
                text.append(part['text'])
            elif kind == 'image_url':
                text.append('<|vision_start|><|image_pad|><|vision_end|>')
                media.append(part)
            elif kind == 'video_url':
                # Swift retains an outer pair around timestamped frame pairs.
                text.append('<|vision_start|><|vision_start|><|video_pad|><|vision_end|><|vision_end|>')
                media.append(part)
            else:
                raise ValueError('Unsupported media content: ' + kind)
        message['content'] = [{'type': 'text', 'text': ''.join(text)}, *media]
    return result



def discover_alignment(models, model):
    """Resolve only accessible local Qwen3.5 metadata; leave other APIs unchanged."""
    for item in models.get('data', []):
        if model not in [item.get('id'), item.get('root')]:
            continue
        if not item.get('root'):
            return None
        root = Path(item['root'])
        required = ['config.json', 'tokenizer_config.json', 'generation_config.json', 'tokenizer.json']
        if not all((root/name).is_file() for name in required):
            return None
        if json.loads((root/'config.json').read_text()).get('model_type') != 'qwen3_5':
            return None
        return {'model_root': str(root), 'eos_contract': load_contract(root),
                'media_serialization': 'training-order-explicit-markers-v1'}
    return None


def aligned_payload(payload, alignment):
    if alignment is None:
        return payload
    result = apply_contract(payload, alignment['eos_contract'])
    result['messages'] = ordered_media_messages(result['messages'])
    return result
