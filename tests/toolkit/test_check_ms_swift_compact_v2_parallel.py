from pathlib import Path

from check_ms_swift_compact_v2 import iter_jsonl_range


def test_jsonl_ranges_cover_each_line_exactly_once(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    lines = [
        '{"row":0}\n',
        '{"row":1,"payload":"xxxxxxxxxxxxxxxx"}\n',
        '{"row":2}\n',
        '{"row":3,"payload":"yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy"}\n',
        '{"row":4}\n',
    ]
    path.write_text("".join(lines), encoding="utf-8")
    size = path.stat().st_size

    observed = []
    workers = 7
    for index in range(workers):
        start = size * index // workers
        end = size * (index + 1) // workers
        observed.extend(line for _offset, line in iter_jsonl_range(path, start, end))

    assert observed == lines

    for split in range(size + 1):
        observed = [
            line
            for start, end in ((0, split), (split, size))
            for _offset, line in iter_jsonl_range(path, start, end)
        ]
        assert observed == lines
