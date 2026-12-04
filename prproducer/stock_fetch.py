"""Small helpers that replace research-cluster infrastructure in the release.

* `fetch_to_path`: download one stock-media URL returned by the retriever.
* `add_benchmark_request`: append the benchmark query reminder to an Editor row
  (enabled by `CREATIVE_BENCHMARK_QUERY`).
* `common_messages`: convert a PREditor row into OpenAI chat messages with
  timestamped frames, used when an external API model acts as the Editor.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / 'schemas/tool_schema_v3/system_prompt.txt'


def fetch_to_path(url: str, target: Path, *, timeout: float = 180, deadline: float | None = None) -> int:
    """Write one complete media response into a new file; never overwrite.

    ``timeout`` is the socket timeout, which every successful read resets, so on its
    own it only catches a connection that goes completely silent. A CDN that trickles
    a few KB/s keeps the socket alive and the download never returns. ``deadline``
    bounds the whole transfer in wall-clock seconds so such a source fails and the
    caller can move to another candidate instead of hanging.
    """
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Download target already exists: {target}')
    if deadline is None:
        deadline = float(os.environ.get('PRPRODUCER_FETCH_DEADLINE_SECONDS', 900))
    request = Request(url, headers={'User-Agent': os.environ.get('PRPRODUCER_USER_AGENT', 'PRProducer/1.0')})
    written = 0
    digest = hashlib.sha256()
    partial = target.with_name(target.name + '.partial')
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response, partial.open('xb') as handle:
            expected = response.headers.get('Content-Length')
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                elapsed = time.monotonic() - started
                if deadline > 0 and elapsed > deadline:
                    raise IOError(f'Download exceeded {deadline:g}s: {written} bytes in '
                                  f'{elapsed:.0f}s ({written / elapsed / 1024:.1f} KiB/s) from {url}')
        if expected and expected.isdigit() and int(expected) != written:
            raise IOError(f'Truncated download: {written}/{expected} bytes from {url}')
        if not written:
            raise IOError(f'Empty download from {url}')
        partial.rename(target)
    finally:
        if partial.exists():
            partial.unlink()
    return written


def add_benchmark_request(row: dict, query: str) -> dict:
    if not query:
        return row
    row = copy.deepcopy(row)
    row['messages'].append({'role': 'user', 'content':
        'Benchmark user query (10–15 seconds refers to the complete final film):\n' + query +
        '\nKeep the active sequence local timing and its supplied target duration; '
        'the final-film range does not extend every child sequence to 10–15 seconds.'})
    return row


def common_messages(row: dict) -> list[dict]:
    """Expose the same timestamped JPEG frames the trained Editor sees to an API model."""
    from prproducer.qwen35_vllm_eval_client import openai_messages
    encoded = openai_messages(row)
    output = [{'role': 'system', 'content': SYSTEM.read_text()}]
    for message in encoded:
        if message['role'] != 'user':
            continue
        if isinstance(message['content'], str):
            output.append(message)
            continue
        parts = []
        for part in message['content']:
            if part['type'] != 'video_url':
                parts.append(part)
                continue
            url = part['video_url']['url']
            prefix = 'data:video/jpeg;base64,qwen35meta:'
            if not url.startswith(prefix):
                raise ValueError('Unexpected sampler video encoding')
            header, *frames = url[len(prefix):].split(',')
            metadata = json.loads(base64.b64decode(header))
            indexes = metadata['frames_indices']
            if len(frames) != len(indexes):
                raise ValueError('Video frames/timestamps differ')
            for index, frame in zip(indexes, frames):
                parts.extend([{'type': 'text', 'text': f'Video frame at {index / metadata["fps"]:.6f} seconds:'},
                              {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + frame}}])
        output.append({'role': 'user', 'content': parts})
    return output
