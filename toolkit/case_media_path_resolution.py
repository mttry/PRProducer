"""Resolve migrated media without substituting another case's assets or renders."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


@lru_cache(maxsize=32)
def _download_children(root):
    # Match names before stat: unrelated entries on remote mounts may be offline.
    return tuple(root.iterdir()) if root.is_dir() else ()


@lru_cache(maxsize=512)
def case_download_roots(case_dir, case_id, download_dir):
    roots = [download_dir] if download_dir.is_dir() else []
    source = case_dir.parent.name
    names = [source + "_download"]
    if source == "storyblocks":
        names.append("storyblock_download")
    stem = re.sub(r"^(prmuban|storyblocks?)-", "", case_id)
    stem = re.sub(r"-[0-9a-f]{8,12}$", "", stem)
    wanted = _slug(stem)
    for parent in dict.fromkeys([download_dir.parent] + [case_dir.parent.parent / n for n in names]):
        direct = parent / case_id
        if direct.is_dir():
            roots.append(direct)
            continue
        children = _download_children(parent)
        exact = [p for p in children if _slug(p.name) == wanted and p.is_dir()]
        if exact:
            roots.extend(exact)
        elif wanted:
            matches = [p for p in children if _slug(p.name).startswith(wanted) and p.is_dir()]
            if len({_slug(p.name) for p in matches}) == 1:
                roots.extend(matches)
    return tuple(dict.fromkeys(p.resolve() for p in roots))


@lru_cache(maxsize=128)
def _file_index(root):
    index = {}
    if root.is_dir():
        for directory, _, files in os.walk(root):
            for name in files:
                index.setdefault(name.casefold(), []).append(Path(directory) / name)
    return index


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.digest()


def migrated_media_candidates(path_text, *, case_id, case_dir, download_dir):
    """Return verified candidates; ambiguous different-content files stay unresolved."""
    normalized = path_text.replace("\\", "/")
    data_root = case_dir.parent.parent
    for marker, local_root in (("/data/assets/", data_root / "assets"),
            ("/assets/stock_packs/", data_root / "assets/stock_packs")):
        if marker in normalized:
            path = local_root / normalized.split(marker, 1)[1]
            if path.is_file():
                return [path.resolve()]
    case_marker = f"/{case_id}_training_dataset/"
    if case_marker in normalized:
        path = case_dir / normalized.split(case_marker, 1)[1]
        if path.is_file():
            return [path.resolve()]
        # A base render must only resolve within its own case, never by asset name.
        roots = (case_dir,)
    else:
        roots = case_download_roots(case_dir, case_id, download_dir)
    if "/extracted/" in normalized:
        relative = Path("extracted") / normalized.split("/extracted/", 1)[1].lstrip("/")
        direct = [
            (root / relative).resolve()
            for root in roots
            if (root / relative).is_file()
        ]
        if direct:
            return list(dict.fromkeys(direct))
    filename = normalized.rsplit("/", 1)[-1]
    matches = list(dict.fromkeys(p.resolve() for root in roots
        for p in _file_index(root).get(filename.casefold(), []) if p.is_file()))
    if not matches:
        # Legacy ZIP extraction may decode DOS Cyrillic names as CP437.
        variants = set()
        for source_encoding, target_encoding in (("cp866", "cp437"), ("cp437", "cp866")):
            try:
                variants.add(filename.encode(source_encoding).decode(target_encoding).casefold())
            except UnicodeError:
                continue
        matches = list(dict.fromkeys(p.resolve() for root in roots for name in variants
            for p in _file_index(root).get(name, []) if p.is_file()))
    if "/extracted/" in normalized and len(matches) > 1:
        tail = "/" + normalized.split("/extracted/", 1)[1].lstrip("/").casefold()
        exact_tail = [p for p in matches if p.as_posix().casefold().endswith(tail)]
        if exact_tail:
            matches = exact_tail
    if len(matches) <= 1:
        return matches
    if len({p.stat().st_size for p in matches}) == 1 and len({_digest(p) for p in matches}) == 1:
        return [sorted(matches)[0]]
    return matches


def resolve_migrated_media(path_text, *, case_id, case_dir, download_dir):
    paths = migrated_media_candidates(path_text, case_id=case_id,
        case_dir=case_dir, download_dir=download_dir)
    return paths[0] if len(paths) == 1 else None
