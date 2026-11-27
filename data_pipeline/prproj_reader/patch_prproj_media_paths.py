#!/usr/bin/env python3
"""Rewrite legacy absolute media paths inside a Premiere .prproj to local paths."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path


MEDIA_EXTENSIONS = {
    ".mov",
    ".mp4",
    ".mxf",
    ".avi",
    ".wav",
    ".mp3",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".psd",
}

MEDIA_EXTENSION_RE = re.compile(
    r"\.(?:mov|mp4|mxf|avi|wav|mp3|png|jpg|jpeg|bmp|gif|tif|tiff|webp|psd)",
    re.IGNORECASE,
)
WINDOWS_PATH_START_RE = re.compile(r"[A-Za-z]:\\")
PATH_BOUNDARIES = '<>"\r\n\x00'
MAX_EMBEDDED_PATH_LENGTH = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch embedded media paths inside a .prproj so they point at the local extracted assets."
    )
    parser.add_argument("input", help="Path to the .prproj file to patch in place.")
    parser.add_argument(
        "--search-root",
        help="Directory to search for local media files. Defaults to the project file parent directory.",
    )
    return parser.parse_args()


def load_prproj_text(path: Path) -> str:
    return gzip.open(path, "rb").read().decode("utf-8", errors="ignore")


def write_prproj_text(path: Path, text: str) -> None:
    with gzip.open(path, "wb") as handle:
        handle.write(text.encode("utf-8"))


def build_media_index(search_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in search_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in MEDIA_EXTENSIONS:
            continue
        index.setdefault(path.name.lower(), []).append(path.resolve())
    return index


def choose_local_candidate(candidates: list[Path], *, legacy_path: str, search_root: Path) -> Path | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    legacy_lower = legacy_path.replace("\\", "/").lower()
    best: Path | None = None
    best_score = -1
    for candidate in candidates:
        candidate_parts = [part.lower() for part in candidate.parts]
        score = 0
        for part in candidate_parts[-4:]:
            if part and part in legacy_lower:
                score += 1
        if score > best_score:
            best = candidate
            best_score = score
    return best or candidates[0]


def iter_media_path_spans(text: str) -> list[tuple[int, int]]:
    """Find bounded absolute media paths without scanning across opaque project blobs."""
    spans: list[tuple[int, int]] = []
    for extension_match in MEDIA_EXTENSION_RE.finditer(text):
        extension_start = extension_match.start()
        path_end = extension_match.end()
        window_start = max(0, extension_start - MAX_EMBEDDED_PATH_LENGTH)
        boundary_index = max(
            (text.rfind(boundary, window_start, extension_start) for boundary in PATH_BOUNDARIES),
            default=-1,
        )
        if window_start > 0 and boundary_index < window_start:
            continue
        segment_start = max(window_start, boundary_index + 1)
        segment = text[segment_start:path_end]

        windows_matches = list(WINDOWS_PATH_START_RE.finditer(segment))
        if windows_matches:
            path_start = segment_start + windows_matches[-1].start()
        else:
            unix_offset = segment.find("/")
            if unix_offset < 0:
                continue
            path_start = segment_start + unix_offset

        if spans and path_start < spans[-1][1]:
            continue
        spans.append((path_start, path_end))
    return spans


def patch_paths(text: str, *, media_index: dict[str, list[Path]], search_root: Path) -> tuple[str, list[dict[str, str]]]:
    replacements: list[dict[str, str]] = []
    replacement_by_old_path: dict[str, str] = {}

    def replacement_for(old_path: str) -> str:
        cached = replacement_by_old_path.get(old_path)
        if cached is not None:
            return cached
        normalized_name = Path(old_path.replace("\\", "/")).name.lower()
        candidates = media_index.get(normalized_name) or []
        chosen = choose_local_candidate(candidates, legacy_path=old_path, search_root=search_root)
        if not chosen:
            replacement_by_old_path[old_path] = old_path
            return old_path
        new_path = chosen.as_posix()
        replacement_by_old_path[old_path] = new_path
        replacements.append({"oldPath": old_path, "newPath": new_path})
        return new_path

    spans = iter_media_path_spans(text)
    if not spans:
        return text, replacements

    parts: list[str] = []
    cursor = 0
    for path_start, path_end in spans:
        old_path = text[path_start:path_end]
        parts.append(text[cursor:path_start])
        parts.append(replacement_for(old_path))
        cursor = path_end
    parts.append(text[cursor:])
    return "".join(parts), replacements


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Project file not found: {input_path}")
    search_root = Path(args.search_root).expanduser().resolve() if args.search_root else input_path.parent

    text = load_prproj_text(input_path)
    media_index = build_media_index(search_root)
    patched_text, replacements = patch_paths(text, media_index=media_index, search_root=search_root)
    if patched_text != text:
        write_prproj_text(input_path, patched_text)

    print(
        json.dumps(
            {
                "projectPath": str(input_path),
                "searchRoot": str(search_root),
                "replacementCount": len(replacements),
                "replacements": replacements[:20],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
