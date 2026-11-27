"""Turn a fontconfig face/variation selection into a face-zero font file.

Keep generated static fonts in the existing renderer font search tree, so the
exported PostScript name resolves in a fresh rendering process as well.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from fontTools.ttLib import TTFont, TTLibError
from fontTools.varLib.instancer import instantiateVariableFont
from renderer_font_resolver import INSTANCE_ROOT


def materialize_font(path, index=0, variations='', cache_root=None):
    path = Path(path)
    index = int(index)
    if index < 0:
        raise ValueError('negative fontconfig face index')
    face_index = index & 0xFFFF
    instance_index = (index >> 16) & 0x7FFF
    font = None
    temporary = None
    try:
        font = TTFont(path, fontNumber=face_index)
        variable = 'fvar' in font
        if not index and not variations.strip():
            # Face zero at its default coordinates already has the right metrics.
            return str(path)
        if instance_index and not variable:
            raise ValueError('named instance requested from a non-variable font')
        coordinates = {}
        names = font['name']
        postscript = names.getDebugName(6)
        style = names.getDebugName(17) or names.getDebugName(2) or 'Regular'
        family = names.getDebugName(16) or names.getDebugName(1) or 'FontInstance'
        named_coordinates = bool(instance_index)
        if variable:
            axes = {a.axisTag: a for a in font['fvar'].axes}
            coordinates = {tag: a.defaultValue for tag, a in axes.items()}
            if instance_index:
                if instance_index > len(font['fvar'].instances):
                    raise ValueError('fontconfig named instance index is out of range')
                instance = font['fvar'].instances[instance_index - 1]
                coordinates.update(instance.coordinates)
                style = names.getDebugName(instance.subfamilyNameID) or style
                postscript = (names.getDebugName(instance.postscriptNameID)
                              if instance.postscriptNameID != 0xFFFF else None)
            for assignment in filter(None, variations.strip().split(',')):
                tag, value = assignment.strip().split('=', 1)
                if tag not in axes:
                    raise ValueError(f'unknown variation axis: {tag}')
                coordinate = float(value)
                if not axes[tag].minValue <= coordinate <= axes[tag].maxValue:
                    raise ValueError(f'variation outside axis bounds: {assignment}')
                coordinates[tag] = coordinate
            if variations.strip():
                style = 'Instance'
                postscript = None
                named_coordinates = False
                for candidate in font['fvar'].instances:
                    candidate_coordinates = {tag: a.defaultValue for tag, a in axes.items()}
                    candidate_coordinates.update(candidate.coordinates)
                    if candidate_coordinates == coordinates:
                        style = names.getDebugName(candidate.subfamilyNameID) or style
                        postscript = (names.getDebugName(candidate.postscriptNameID)
                                      if candidate.postscriptNameID != 0xFFFF else None)
                        named_coordinates = True
                        break
        elif variations.strip():
            raise ValueError('variation coordinates requested from a static font')
        stat = path.stat()
        identity = json.dumps(['static-instance-v2', str(path.resolve()), stat.st_mtime_ns, stat.st_size,
                               face_index, coordinates], sort_keys=True)
        digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
        root = Path(cache_root) if cache_root is not None else INSTANCE_ROOT
        output = root / (digest + ('.otf' if font.sfntVersion == 'OTTO' else '.ttf'))
        if output.is_file():
            return str(output)
        # Use the named instance's own PostScript name, not the base face name.
        # Arbitrary coordinate overrides require a distinct name to avoid aliases.
        if not postscript:
            base = re.sub(r'\s+', '', family)
            if named_coordinates:
                style_token = re.sub(r'\s+', '', style)
                postscript = f'{base}-{style_token}'
            else:
                postscript = f'{base[:36]}-Instance-{digest[:12]}'
        postscript = re.sub(r'[^A-Za-z0-9_-]', '-', postscript)
        if len(postscript) > 63:
            postscript = postscript[:50] + '-' + digest[:12]
        if variable:
            font = instantiateVariableFont(font, coordinates, inplace=True)
            if 'fvar' in font:
                raise ValueError('font was not fully instantiated')
        values = {1: family, 2: style, 4: f'{family} {style}', 6: postscript,
                  16: family, 17: style}
        font['name'].names = [n for n in font['name'].names if n.nameID not in values]
        for name_id, value in values.items():
            font['name'].setName(value, name_id, 3, 1, 0x409)
        if 'CFF ' in font:
            cff = font['CFF '].cff
            cff.fontNames = [postscript]
            cff.topDictIndex[0].FullName = values[4]
            cff.topDictIndex[0].FamilyName = family
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        font.save(temporary)
        os.replace(temporary, output)
        temporary = None
        return str(output)
    except TTLibError as exc:
        raise ValueError(f'font instance materialization failed: {exc}') from exc
    finally:
        if font is not None:
            font.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
