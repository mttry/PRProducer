"""Explicit per-step frozen prediction replay and bounded correction requests."""
import copy
import hashlib
import json


def row_digest(row):
    return hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,
                                     separators=(',',':')).encode()).hexdigest()


def predict_step(client, row, directory, max_tokens):
    frozen = directory/'resume_prediction.json'
    repair = directory/'prediction_repair_request.json'
    marker = frozen if frozen.is_file() else repair
    request = json.loads(marker.read_text()) if marker.is_file() else None
    if request and request['input_sha256'] != row_digest(row):
        if marker is frozen:
            raise ValueError('Frozen prediction input differs from replayed step input')
        # A repair request only carries the rejection reason; it is a fresh sampled prediction, so a
        # replayed input that differs (e.g. a re-rendered observation path) is still valid to repair.
        request = dict(request, input_sha256=row_digest(row))
    if frozen.is_file():
        response = request['response']
        (directory/'prediction_reuse.json').write_text(json.dumps({
            'input_sha256':request['input_sha256'],'source':request.get('source'),
            'mode':'original failed prediction reused'},ensure_ascii=False,indent=2))
        return response
    actual = row
    if request:
        actual = copy.deepcopy(row)
        # 11-09: the correction has to name the contract that was broken. The column wording used to be
        # sent for every rejection, so a step rejected for a missing mandatory call (no
        # add_graphic_text_layer on a text step, no set_clip_motion on a logo step) was asked to fix
        # keyframe columns instead.
        error = str(request['error'])
        if 'cut off' in error or 'not valid json' in error.lower():
            fix = ('Return complete, valid JSON. Keep every keyframe animation short: two or three keyframes '
                   '(for example a fade from 0 to 100 over the first half second), never one keyframe per frame. ')
        elif 'opacity' in error.lower():
            fix = ('Write each opacity animation as one smooth fade: two or three keyframes rising from 0 '
                   'to 100 over the first portion of the clip (and, only where the plan asks for it, one '
                   'fade out at the end). Keep every value within 0-100, never alternate between low and '
                   'high values, and keep finale elements at 100 until the end of the sequence. ')
        elif 'column' in error.lower() or 'timeSeconds' in error:
            fix = 'Correct the keyframe columns so timeSeconds and values have equal-length arrays. '
        else:
            fix = ('Emit every mandatory operation for this step, including the insert operation that '
                   'creates the clip (insert_graphic_clip or insert_text_clip) with the later operations '
                   'attached to that same clip: a text element then needs add_graphic_text_layer carrying '
                   'its textDocument, position and size; a logo or image element needs set_clip_motion '
                   'carrying its position and size. Do not repeat the same effect operation on the same '
                   'clip more than once. ')
        # The evaluation transport stops at an assistant target. Keep correction
        # evidence in a user message so it actually reaches the inference API.
        actual['messages'].extend([
            {'role':'user','content':(
                'The previous prediction for this step was rejected: '+error+'. '
                +fix+
                'Preserve the requested editing intent and the other operations. '
                'Do not truncate or invent missing samples in an execution repair; output a new complete prediction. '
                'Return the complete ToolCalls JSON for this step.')},
        ])
        (directory/'repair_input.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
    # A repair is a fresh sampled prediction; greedy decoding would repeat the rejected output.
    content,finish,tokens = client.infer_row(actual,max_tokens,temperature=0.7 if request else 0.0)
    return {'content':content,'reasoning':client.last_reasoning,
            'finishReason':finish,'completionTokens':tokens}
