"""Resolve Premiere font names to real faces, without fuzzy-name false positives."""
from prp_config import PROJECT_FONT_ROOT, RENDERER_FONT_ROOT
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import json

FONT_ROOT = RENDERER_FONT_ROOT
INSTANCE_ROOT = FONT_ROOT / 'fontconfig_instances'
GT_FONT_ROOT = PROJECT_FONT_ROOT
FORMAT = "%{family}\t%{style}\t%{fullname}\t%{postscriptname}\t%{file}\t%{index}\n"
COMPATIBILITY_ALIASES = {
    # Legacy PostScript names observed in the Premiere projects. The uploaded
    # files retain the corresponding Rg/OT filename but expose newer names.
    "expresswayrgregular": "Expressway-Regular",
    "coolveticargregular": "Coolvetica-Regular",
    "dancingscriptot": "DancingScript-Regular",
}


def normalized(name):
    return re.sub(r"[\s_-]+", "", name).casefold()


def records(output):
    result = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) == 6:
            family, style, full, postscript, path, index = parts
            # drawtext's fontfile selects face zero; never claim a different
            # collection face or variable named instance was selected.
            if index != "0":
                continue
            result.append(dict(families=family.split(","), styles=style.split(","),
                               full=full.split(","), postscript=postscript.split(","),
                               path=path))
    return result


@lru_cache(maxsize=1)
def installed_faces():
    return records(subprocess.check_output(["fc-list", "-f", FORMAT], text=True))


@lru_cache(maxsize=4096)
def file_faces(path, mtime_ns, size):
    return records(subprocess.check_output(["fc-scan", "-f", FORMAT, path], text=True))


def bundled_faces(root):
    result = []
    if root and Path(root).is_dir():
        for path in sorted(Path(root).rglob("*")):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}:
                try:
                    stat = path.stat()
                    faces = file_faces(str(path), stat.st_mtime_ns, stat.st_size)
                    if path.is_relative_to(INSTANCE_ROOT):
                        faces = [dict(face, materialized_instance=True) for face in faces]
                    result.extend(faces)
                except (OSError, subprocess.CalledProcessError):
                    continue
    return result


def gt_faces():
    """Read the prepared index; never scan 2,000 fonts on every rollout step."""
    index = GT_FONT_ROOT / 'faces.json'
    if not index.is_file():
        return []
    result = []
    root = GT_FONT_ROOT.resolve()
    for face in json.loads(index.read_text())['faces']:
        relative = Path(face['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('GT font index contains a path outside its bundle')
        result.append(dict(face, path=str(root / relative)))
    return result


def match_face(requested, faces):
    key = normalized(requested)
    alias = COMPATIBILITY_ALIASES.get(key)
    if alias is not None:
        matched = match_face(alias, faces)
        if matched is None:
            return None
        return dict(matched, compatibility_alias={
            "requested": requested,
            "canonical": alias,
        })
    for face in faces:
        names = face['postscript'] if face.get('materialized_instance') else face['postscript'] + face['full']
        if key in {normalized(n) for n in names if n}:
            return face
    for face in faces:
        # Generated instances resolve by their exported PostScript identity only.
        # Do not let warming this cache change exact-match aliases in later runs.
        if face.get('materialized_instance'):
            continue
        aliases = {normalized(f + s) for f in face["families"] for s in face["styles"] if s.strip()}
        # Fontconfig may expose "Montserrat,Montserrat Black" paired with
        # "Black,Regular". That does NOT make Black the family's regular face.
        for family, style in zip(face["families"], face["styles"]):
            if normalized(style) in {"regular", "normal", "book", "roman"}:
                aliases.add(normalized(family))
        if key in aliases:
            return face
    return None


class FontResolver:
    def __init__(self, media_root=None):
        # Case-bundled fonts take precedence, preserving the project's version.
        self.faces = bundled_faces(media_root) + gt_faces()
        self._fallback_faces = None
        self.cache = {}

    def resolve(self, requested):
        if requested not in self.cache:
            face = match_face(requested, self.faces)
            if face is None:
                if self._fallback_faces is None:
                    self._fallback_faces = bundled_faces(FONT_ROOT) + installed_faces()
                face = match_face(requested, self._fallback_faces)
            self.cache[requested] = face
        return self.cache[requested]
