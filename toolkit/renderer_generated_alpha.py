"""Restore alpha from a generated sequence's archived FFmpeg recipe.

Only the framework-added final black canvas and final codec format change.
The immutable archived input paths, placement and effect graph are replayed;
ordinary black pixels in the original media remain opaque.
"""
from prp_config import alias_path
import hashlib
import json
import re
import subprocess
from pathlib import Path


def normalized(path):
    return str(alias_path(path))


def recover_generated_alpha(path, node_id, ffmpeg, threads, cache_root):
    path = Path(path)
    if 'generated_nested' not in path.parts or path.suffix.lower() != '.mp4':
        return None
    manifest_path = path.parent / 'manifest.json'
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'completed' or manifest.get('resolved_sequence_node_id') != node_id:
        return None
    records = [r for r in manifest.get('commands', [])
               if r.get('kind') == 'final' and normalized(r.get('output', '')) == normalized(path)]
    if len(records) != 1:
        return None
    record = records[0]
    argv = record['argv']
    script_path = Path(normalized(record['filter_script']))
    original = script_path.read_text()
    if '[video_out]' not in original:
        raise ValueError('Generated nested recipe has no known final video label')
    # Change only the renderer-owned final composition canvas, not color mattes.
    script, changed = re.subn(
        r'(color=c=)black(:s=[^;\n]*\[(?:sequence_base|video_empty)\])',
        r'\1black@0.0\2', original)
    if not changed and not re.search(r'color=c=black@0[^;\n]*\[(?:sequence_base|video_empty)\]', script):
        raise ValueError('Generated nested recipe has no recognized final composition canvas')
    script, formats = re.subn(r'format=yuv420p(?=\[video_out\])', 'format=argb', script)
    if formats != 1:
        raise ValueError('Generated nested recipe has no unique final opaque pixel format')
    inputs = []
    for i, value in enumerate(argv):
        if value == '-i':
            source = Path(normalized(argv[i+1]))
            stat = source.stat()
            inputs.append([str(source), stat.st_size, stat.st_mtime_ns])
    identity = json.dumps([script, argv, inputs, 'generated-alpha-v1'], sort_keys=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    directory = Path(cache_root) / 'generated-alpha' / digest
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'source.mov'
    complete = directory / 'complete.json'
    if complete.is_file() and output.is_file():
        return output, None, json.loads(complete.read_text())
    new_script = directory / 'filter.txt'
    new_script.write_text(script)
    command = [ffmpeg, '-y', '-threads', str(threads), '-filter_threads', str(threads),
               '-filter_complex_threads', str(threads)]
    for value in argv[1:argv.index('-filter_complex_script')]:
        if value in {'-n', '-y'}:
            continue
        if value == '-i':
            command += ['-threads', str(threads)]
        command.append(normalized(value))
    command += ['-filter_complex_script', str(new_script)]
    for i, value in enumerate(argv):
        if value == '-map':
            command += ['-map', argv[i+1]]
    command += ['-c:v', 'qtrle', '-pix_fmt', 'argb', '-c:a', 'pcm_s16le',
                '-threads', str(threads), '-t', str(manifest['duration_seconds']), str(output)]
    with (directory / 'render.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
    info = {'source': str(path), 'archived_manifest': str(manifest_path),
            'archived_filter_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'alpha_video': str(output), 'input_signatures': inputs,
            'changes': 'framework final canvas alpha and final pixel format/codec only'}
    complete.write_text(json.dumps(info, indent=2))
    return output, command, info
