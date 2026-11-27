"""Read a completed acquisition checkpoint without acquiring or captioning again."""
import json
from pathlib import Path


def load_checkpoint(marker_path, query):
    marker_path = Path(marker_path)
    marker = json.loads(marker_path.read_text())
    if marker.get('phase') != 'assets_prepared':
        raise ValueError('Material checkpoint is not assets_prepared')
    request = json.loads((marker_path.parent / 'planner_request.json').read_text())
    if request.get('user_query') != query:
        raise ValueError('Material checkpoint query differs from requested query')
    plan = json.loads(Path(marker['plan']).read_text())
    data = json.loads(Path(marker['prepared_assets']).read_text())
    prepared = {int(k): v for k, v in data['prepared'].items()}
    for value in prepared.values():
        if value.get('path') and not Path(value['path']).is_file():
            raise FileNotFoundError(value['path'])
    if not prepared:
        raise ValueError('Empty material checkpoint')
    return plan, prepared, data.get('audio', {})
