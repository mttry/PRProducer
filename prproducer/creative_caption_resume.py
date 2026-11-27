"""Resume native handoff captions only from evidence bound to resolved bytes.

Legacy visual_caption.json files remain untouched. A newly captioned source has
an immutable native response and a separate receipt binding its exact bytes.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def caption_for_source(path, kind, directory, captioner):
    path, directory = Path(path), Path(directory)
    if kind not in ('video', 'image'):
        raise ValueError('Resolved visual caption kind is unsupported')
    source_sha = sha(path)
    cache = directory/'caption_sources'/kind/source_sha
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/'.caption.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = cache/'caption_source_receipt.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get('version') != 'resolved-caption-bytes-v1'
                    or receipt.get('source_sha256') != source_sha or receipt.get('kind') != kind):
                raise ValueError('Resolved caption source hash or schema changed')
            record_path = Path(receipt['native_record'])
            if not record_path.resolve().is_relative_to(cache.resolve()):
                raise ValueError('Native caption record is outside its content-bound cache')
            if sha(record_path) != receipt['native_record_sha256']:
                raise ValueError('Native caption record hash changed')
            record = json.loads(record_path.read_text())
            if record.get('source') != receipt['native_source']:
                raise ValueError('Native caption record source provenance changed')
            caption = record['annotation']['caption']
        else:
            attempt = cache/('native_attempt_'+str(time.time_ns())+'_'+str(os.getpid()))
            attempt.mkdir()
            before = path.stat()
            caption = captioner(path, kind, attempt)
            record_path = attempt/'visual_caption.json'
            record = json.loads(record_path.read_text())
            if record.get('source') != str(path) or record['annotation']['caption'] != caption:
                raise ValueError('Native caption source/response does not match the resolved request')
            after = path.stat()
            if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or sha(path) != source_sha):
                raise ValueError('Resolved source changed during native captioning')
            if not isinstance(caption, str) or not caption:
                raise ValueError('Native caption is empty or malformed')
            receipt = {'version': 'resolved-caption-bytes-v1', 'kind': kind,
                       'source_sha256': source_sha, 'native_source': str(path),
                       'native_record': str(record_path), 'native_record_sha256': sha(record_path),
                       'scope': 'Native caption of these exact bytes; no text edits or transform rebinding.',
                       'created_at': time.time()}
            tmp = receipt_path.with_name(receipt_path.name+'.'+str(os.getpid())+'.partial')
            tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
            tmp.replace(receipt_path)
        if not isinstance(caption, str) or not caption:
            raise ValueError('Native caption is empty or malformed')
        if sha(path) != source_sha:
            raise ValueError('Resolved source changed while binding native caption evidence')
        return caption
