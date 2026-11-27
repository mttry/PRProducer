#!/usr/bin/env python3
"""Opt-in conversion of atomic training targets to explicit base dimensions.

Targets are converted by default; --convert-state also migrates compact input
component properties. This is NOT a pixel renderer or an online rollout runner.
position retains the original two-coordinate vector and coordinate space. Anchor and
all animation metadata are retained. size=[width,height] contains unrotated
dimensions divided by the active sequence dimensions, with Motion/text scale
already folded in. Shared curves use vector values; independent axes retain
their scalar/curve representations inside the two-element size list.
Transform/group calls are removed: exact geometry is folded into Motion/text;
otherwise ordered layouts preserve each remaining stage and its pixel behavior.
Other tools are unchanged; unsafe interleaved pixel pipelines are rejected.

Point text uses FreeType ink bounds measured with the resolved font (missing
fonts use fontconfig matching, including the output fontName);
paragraph text uses its original layout frame. Both use center anchors. This
is not Photoshop/Premiere shaping equivalence. Unsupported layout is an error.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import ImageFont
from font_instance_materializer import materialize_font
from renderer_font_resolver import FontResolver, file_faces, match_face
from compact_v2_codec import decode_local_ids
from graphic_motion_fold import fold_graphic_motion
from graphic_motion_fold import MotionFoldError
from affine_tool_fold import fold_affine_tools, matrix, identity, point


class ConversionError(ValueError):
    pass


# Known labels in the inspected 5,001-row sample: left 249, center 185,
# right 7. Unknown alignment falls back to the most frequent known mode.
DEFAULT_TEXT_ALIGNMENT = 'left'
DEFAULT_TEXT_FONT = 'DejaVuSans'
PROJECT_FONTCONFIG = Path(__file__).resolve().with_name('project_fontconfig.conf')


def round_relative_dimension(value):
    """Round only scalar dimensions or keyframe values, not curve metadata."""
    if isinstance(value,dict):
        result=copy.deepcopy(value)
        result['values']=[round(v,4) for v in value['values']]
        return result
    return round(value,4)


def scale_relative_dimension(base,value):
    if isinstance(value,dict):
        times,values=value.get('timeSeconds'),value.get('values')
        if not isinstance(times,list) or not isinstance(values,list) or not values or len(times)!=len(values):
            raise ConversionError('scale keyframes require equal nonempty time/value columns')
        result=copy.deepcopy(value)
        result['values']=[scale_relative_dimension(base,v) for v in values]
        return result
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ConversionError('scale must be a finite scalar or compact curve')
    return base*value/100


def positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConversionError(f'{label}: expected a numeric value')
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ConversionError(f'{label}: expected a positive finite value')
    return value


def split_position(position: Any) -> tuple[Any, Any]:
    """Split compact position columns without changing time/curve metadata."""
    if isinstance(position, list) and len(position) == 2:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in position):
            raise ConversionError('position must contain two finite coordinates')
        return copy.deepcopy(position[0]), copy.deepcopy(position[1])
    if isinstance(position, dict) and 'values' in position:
        values = position['values']
        times = position.get('timeSeconds')
        if not isinstance(values, list) or not values or not isinstance(times, list) or len(times) != len(values):
            raise ConversionError('position keyframe times/values must have equal nonzero lengths')
        pairs = [split_position(v) for v in values]
        x, y = copy.deepcopy(position), copy.deepcopy(position)
        x['values'], y['values'] = [p[0] for p in pairs], [p[1] for p in pairs]
        # Velocity/influence/spatial curve metadata remain identical on the
        # two axes. Consumers must reconstruct the vector curve before using
        # the original Premiere vector interpolation; it is not two newly
        # fitted independent Bezier curves.
        return x, y
    raise ConversionError('unsupported position representation')


def join_position(x: Any, y: Any) -> Any:
    if isinstance(x, dict) and isinstance(y, dict):
        mx, my = copy.deepcopy(x), copy.deepcopy(y)
        vx, vy = mx.pop('values', None), my.pop('values', None)
        if mx != my or not isinstance(vx, list) or not isinstance(vy, list) or len(vx) != len(vy):
            raise ConversionError('x/y vector curves have incompatible metadata')
        mx['values'] = [list(pair) for pair in zip(vx, vy)]
        return mx
    if isinstance(x, dict) or isinstance(y, dict):
        raise ConversionError('x/y must both be static or both be vector-curve columns')
    split_position([x, y])
    return [x, y]


def pack_size(width: Any, height: Any) -> Any:
    """Pack dimensions without resampling or changing axis curve metadata."""
    if isinstance(width,dict) != isinstance(height,dict):
        animated=width if isinstance(width,dict) else height
        fixed=height if isinstance(width,dict) else width
        unpack_size([width,height])  # Validate both columns before pairing.
        paired=copy.deepcopy(animated)
        paired['values']=[[v,fixed] if isinstance(width,dict) else [fixed,v]
                          for v in animated['values']]
        return paired
    if isinstance(width, dict) and isinstance(height, dict):
        mw, mh = copy.deepcopy(width), copy.deepcopy(height)
        vw, vh = mw.pop('values', None), mh.pop('values', None)
        if mw == mh and isinstance(vw, list) and isinstance(vh, list) and len(vw) == len(vh):
            return {**mw, 'values': [list(pair) for pair in zip(vw, vh)]}
    return copy.deepcopy([width, height])


def unpack_size(size: Any) -> tuple[Any, Any]:
    """Recover independent columns, including shared vector-curve metadata."""
    if isinstance(size, list) and len(size) == 2:
        for axis in size:
            values = axis.get('values') if isinstance(axis, dict) else [axis]
            if isinstance(axis, dict):
                times = axis.get('timeSeconds')
                if not isinstance(times, list) or not isinstance(values, list) or not values or len(times) != len(values):
                    raise ConversionError('size axis curve times/values must have equal nonzero lengths')
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ConversionError('size axes must contain finite scalar dimensions')
        return copy.deepcopy(size[0]), copy.deepcopy(size[1])
    if isinstance(size, dict):
        return split_position(size)
    raise ConversionError('size requires [width,height] or a compact vector curve')


class TextMeasurer:
    """Exact fonts first, then a measured and explicitly named fontconfig face."""
    def __init__(self, media_root: str | None = None, font_map: dict[str, str] | None = None):
        self.resolver = FontResolver(media_root)
        self.font_map = font_map or {}
        self.font_substitutions = {}

    def matched_font(self, requested: str) -> str:
        if requested in self.font_substitutions:
            return self.font_substitutions[requested]
        # PostScript names often concatenate family and weight. Preserve these
        # style clues instead of matching the entire unavailable name as a family.
        pattern = requested
        suffix = re.search(
            r'[-_ ]?(ExtraBold|UltraBold|SemiBold|DemiBold|ExtraLight|UltraLight|'
            r'Black|Heavy|Bold|Medium|Light|Thin|Regular|Book)?(Italic|Oblique)?$',
            requested, re.IGNORECASE)
        if suffix and suffix.group(0):
            family = requested[:suffix.start()].rstrip('-_ ')
            if family:
                # Numeric fontconfig weights allow nearest-weight matching even
                # when the substitute has no identically named style.
                weights = {'extralight':40, 'ultralight':40, 'thin':0,
                    'light':50, 'book':75, 'regular':80, 'medium':100,
                    'semibold':180, 'demibold':180, 'bold':200,
                    'extrabold':205, 'ultrabold':205, 'black':210, 'heavy':210}
                weight = weights.get((suffix.group(1) or '').lower(), 80)
                slant = 110 if (suffix.group(2) or '').lower() == 'oblique' else 100 if suffix.group(2) else 0
                pattern = f'{family}:weight={weight}:slant={slant}'
        try:
            selection = subprocess.check_output(
                ['fc-match', '-f', '%{file}\t%{index}\t%{fontvariations}\n', pattern],
                text=True, timeout=15,
                env={**os.environ, 'FONTCONFIG_FILE': str(PROJECT_FONTCONFIG)})
            path, face_index, variations = selection.rstrip('\r\n').split('\t')
            path = materialize_font(path, int(face_index), variations)
            stat = Path(path).stat()
            faces = file_faces(path, stat.st_mtime_ns, stat.st_size)
            face = next((f for f in faces if f.get('postscript') and f['postscript'][0]), None)
            if face is None:
                raise ValueError('matched font has no usable face-zero PostScript name')
            name = face['postscript'][0]
            # Pin the exported name to the very file used to calculate geometry.
            if name in self.font_map and self.font_map[name] != path:
                raise ValueError(f'conflicting font mapping: {name}')
            self.font_map[name] = path
            self.font_path(name)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ConversionError(f'fontconfig matching failed: {requested}: {exc}') from exc
        self.font_substitutions[requested] = name
        return name

    def font_path(self, requested: str) -> str:
        if requested in self.font_map:
            path = Path(self.font_map[requested])
            if not path.is_file():
                raise ConversionError(f'missing font file: {requested}')
            stat = path.stat()
            face = match_face(requested, file_faces(str(path), stat.st_mtime_ns, stat.st_size))
        else:
            face = self.resolver.resolve(requested)
        if face is None or not Path(face['path']).is_file():
            raise ConversionError(f'exact font unavailable: {requested}')
        return face['path']

    def prepare_document(self, document):
        result=copy.deepcopy(document)
        text=result.get('text')
        if text is None or (isinstance(text,str) and not text.strip()):
            return result
        if result.get('capsOption') == 2:
            # Explicitly realize Premiere All Caps before measuring and
            # exporting. Other caps styles still require separate support.
            result['text']=text.upper()
            result.pop('capsOption')
        name=result.get('fontName')
        try:
            if not isinstance(name,str) or not name:
                raise ConversionError('textDocument.fontName is missing')
            self.font_path(name)
        except ConversionError:
            # Measure and export the same face. Do not retain the unavailable
            # original font name with dimensions measured using another face.
            if isinstance(name,str) and name.strip():
                result['fontName']=self.matched_font(name)
            else:
                self.font_path(DEFAULT_TEXT_FONT)
                result['fontName']=DEFAULT_TEXT_FONT
        return result

    def measure(self, document: dict[str, Any]) -> dict[str, Any]:
        # Preserve the normal 64x path exactly. Very large glyphs can exceed
        # FreeType's bbox/raster limits at this internal measurement size.
        # Retry only that error, with the same font face, point size and text.
        for factor in (64, 32, 16, 8, 4, 2, 1):
            try:
                result = self._measure_at_factor(document, factor)
            except OSError as exc:
                if (str(exc).lower() != 'invalid argument' and exc.errno != 22) or factor == 1:
                    raise
                continue
            if factor != 64:
                result['measurementOversampling'] = factor
                result['measurementRetry'] = {
                    'originalOversampling':64, 'reason':'FreeType invalid argument'}
            return result
        raise AssertionError('unreachable measurement retry state')

    def _measure_at_factor(self, document: dict[str, Any], factor: int) -> dict[str, Any]:
        document=self.prepare_document(document)
        text, name = document.get('text'), document.get('fontName')
        if text is None or (isinstance(text, str) and not text.strip()):
            return {'widthPixels':0.0,'heightPixels':0.0,
                    'inkBoundsFromBaseline':[0.0,0.0,0.0,0.0],
                    'dimensionBasis':'empty-text','engine':'empty-text-v1'}
        if not isinstance(text,str):
            raise ConversionError('textDocument.text must be a string')
        if not isinstance(name, str) or not name:
            raise ConversionError('textDocument.fontName is missing')
        size = positive(document.get('fontSize'), 'fontSize')
        tracking = document.get('tracking', 0)
        if isinstance(tracking, bool) or not isinstance(tracking, (int, float)) or not math.isfinite(tracking):
            raise ConversionError('tracking must be a finite number')
        if document.get('fauxBold') or document.get('fauxItalic'):
            raise ConversionError('synthetic bold/italic measurement is unsupported')
        if document.get('capsOption') not in (None, 0):
            raise ConversionError('capsOption requires explicit text/style conversion')
        orientation = document.get('textOrientation', 'horizontal')
        if str(orientation).lower() not in ('horizontal', '0'):
            raise ConversionError('vertical text measurement is unsupported')
        if document.get('styleRuns'):
            raise ConversionError('mixed styleRuns require a run-aware typesetter')
        if document.get('strokeWidth', 0) and document.get('strokeVisible') is not False:
            raise ConversionError('visible text stroke requires stroke-aware measurement')
        if document.get('textMode') == 'box_text':
            bounds=document.get('bounds')
            if not isinstance(bounds,dict):
                raise ConversionError('box text requires original paragraph-frame bounds')
            width=positive(bounds.get('width'),'text box width')
            height=positive(bounds.get('height'),'text box height')
            left,top=bounds.get('left',0),bounds.get('top',0)
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in (left,top)):
                raise ConversionError('invalid paragraph-frame origin')
            return {'widthPixels':width,'heightPixels':height,
                'layoutBoundsFromOrigin':[left,top,left+width,top+height],
                'dimensionBasis':'paragraph-frame','fontPath':self.font_path(name),
                'fontSize':size,'tracking':tracking,'engine':'original-paragraph-frame-v1'}
        if '\t' in text:
            raise ConversionError('tab layout is unspecified')
        lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        leading = document.get('leading')
        if len(lines) > 1:
            leading = positive(leading, 'multiline leading')
        else:
            leading = 0.0
        path = self.font_path(name)
        # Oversample fractional font sizes instead of rounding them to a
        # whole pixel at the original size. Tracking uses Premiere's 1/1000 em.
        measured_size = round(size * factor)
        if measured_size < 1:
            raise ConversionError('fontSize is below measurement resolution')
        font = ImageFont.truetype(path, measured_size)
        spacing = float(tracking) * size / 1000.0
        alignment=document.get('alignment',DEFAULT_TEXT_ALIGNMENT)
        if alignment not in ('left','center','right'):
            alignment=DEFAULT_TEXT_ALIGNMENT
        boxes = []
        for line_index, line in enumerate(lines):
            if not line:
                continue
            baseline = line_index * leading
            advance=font.getlength(line)/factor+max(0,len(line)-1)*spacing
            shift=-advance/2 if alignment=='center' else -advance if alignment=='right' else 0
            if tracking == 0:
                l, t, r, b = font.getbbox(line, anchor='ls')
                if r > l and b > t:
                    boxes.append((shift+l/factor, t/factor+baseline, shift+r/factor, b/factor+baseline))
            else:
                # Accented/combining/complex scripts cannot be separated into
                # individual glyphs without a shaping engine.
                if any(ord(ch) > 126 or ord(ch) < 32 for ch in line):
                    raise ConversionError('non-ASCII tracked text requires a shaping-aware tracking engine')
                cursor = 0.0
                for i, ch in enumerate(line):
                    l, t, r, b = font.getbbox(ch, anchor='ls')
                    if r > l and b > t:
                        boxes.append((shift+cursor+l/factor, t/factor+baseline, shift+cursor+r/factor, b/factor+baseline))
                    # Pair advance retains kerning while inserting tracking.
                    advance = font.getlength(ch)/factor
                    if i+1 < len(line):
                        advance = (font.getlength(ch+line[i+1])-font.getlength(line[i+1]))/factor
                    cursor += advance + spacing
        if not boxes:
            raise ConversionError('text contains no measurable ink')
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        return {'widthPixels': right-left, 'heightPixels': bottom-top,
                'inkBoundsFromBaseline': [left, top, right, bottom],
                'fontPath': path, 'fontSize': size, 'tracking': tracking,
                'leading': leading, 'engine': 'Pillow-FreeType-ink-bounds-v1'}


def convert_tool_calls(calls, *, canvas_size, source_size, text_measurer=None):
    if any(c.get('tool') in ('set_clip_motion','add_graphic_text_layer')
           and ('layouts' in c.get('args',{}) or 'size' in c.get('args',{})) for c in calls):
        raise ConversionError('input already contains canonical layout geometry')
    prepared=normalize_text_anchor_units(calls,canvas_size)
    if isinstance(text_measurer,TextMeasurer):
        for call in prepared:
            if call.get('tool')=='add_graphic_text_layer' and isinstance(call.get('args',{}).get('textDocument'),dict):
                call['args']['textDocument']=text_measurer.prepare_document(call['args']['textDocument'])
    folded=unify_geometry_calls(prepared,canvas_size,source_size,text_measurer)
    result,receipts=_convert_tool_calls(folded,canvas_size=canvas_size,
        source_size=source_size,text_measurer=text_measurer)
    if folded!=calls:
        receipts.append({'callIndex':-1,'basis':'unified-layout-fold',
            'originalToolCalls':copy.deepcopy(calls),'convertedToolCalls':copy.deepcopy(result)})
    from layout_coordinate_precision import round_layout_coordinates,round_converted_receipts
    if round_layout_coordinates(result):
        round_converted_receipts(receipts)
        receipts.append({'callIndex':-1,'basis':'coordinate-precision',
                         'originalToolCalls':copy.deepcopy(calls),'convertedToolCalls':copy.deepcopy(result)})
    # Measurement needs complete authoring; model-facing documents retain the
    # previously frozen seven-field training contract only after conversion.
    from reexport_step_cot_implicit_bindings import compact_graphic_text_documents
    before_compaction=copy.deepcopy(result)
    compact_graphic_text_documents(result)
    if result != before_compaction:
        receipts.append({'callIndex':-1,'basis':'text-document-compaction',
                         'originalToolCalls':copy.deepcopy(calls),
                         'convertedToolCalls':copy.deepcopy(result)})
    return result,receipts


def normalize_text_anchor_units(calls,canvas):
    """Frozen point-text anchors are canvas-normalized, not local pixels.

    The older affine folder uses canvas-normalized anchors internally. Convert
    paragraph-frame anchors to that basis before composing Group/Motion.
    Point-text values must remain unchanged: dividing them by canvas size
    removes the anchor offset and shifts the converted ink-bounds center.
    """
    result=copy.deepcopy(calls)
    for call in result:
        if call.get('tool')!='add_graphic_text_layer':continue
        a=call['args'];doc=a.get('textDocument',{});anchor=a.get('anchorPoint',[0,0])
        if doc.get('alignment',DEFAULT_TEXT_ALIGNMENT) not in ('left','center','right'):
            doc['alignment']=DEFAULT_TEXT_ALIGNMENT
        empty=doc.get('text') is None or (isinstance(doc.get('text'),str) and not doc['text'].strip())
        if empty:doc['text']=''
        if doc.get('textMode')=='box_text' and not empty:
            bounds=doc.get('bounds')
            if not isinstance(bounds,dict):raise ConversionError('box text requires original paragraph-frame bounds')
            basis=[positive(bounds.get('width'),'box width'),positive(bounds.get('height'),'box height')]
        else:
            # This is the legacy training tool-call coordinate contract.
            # Upstream anchorPointPixels metadata merely copies the original
            # value; it is not evidence that these values were pixel units.
            continue
        factors=[basis[i]/canvas[i] for i in (0,1)]
        if isinstance(anchor,dict):
            normalized=copy.deepcopy(anchor)
            normalized['values']=[[p[i]*factors[i] for i in (0,1)] for p in anchor['values']]
            if any(anchor.get(k) for k in ('inVelocity','outVelocity')):
                raise ConversionError('animated text anchor velocities require exact unit rebasing')
        else:
            normalized=[anchor[i]*factors[i] for i in (0,1)]
        if 'anchorPoint' in a or normalized!=[0,0]:a['anchorPoint']=normalized
    return result


def center_text_geometry(args,measurement,canvas,legacy):
    bounds=measurement.get('layoutBoundsFromOrigin',measurement.get('inkBoundsFromBaseline'))
    if not isinstance(bounds,(list,tuple)) or len(bounds)!=4:
        raise ConversionError('text centering requires measured bounds relative to the original origin')
    center=[(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2]
    animated=any(isinstance(legacy.get(k),dict) for k in
                 ('anchorPoint','scale','horizontalScale','uniformScale','rotation','skew','skewAxis'))
    if not animated:
        m=matrix('add_graphic_text_layer',legacy,canvas,canvas,omit_position=True)
        offset=point(m,center)
        offset=[offset[i]/canvas[i] for i in (0,1)]
        position=args['position']
        if isinstance(position,dict):
            position=copy.deepcopy(position)
            position['values']=[[v[i]+offset[i] for i in (0,1)] for v in position['values']]
        else:position=[position[i]+offset[i] for i in (0,1)]
        args['position']=position;args['anchorPoint']=[.5,.5]
    else:
        base=[measurement['widthPixels']/canvas[0],measurement['heightPixels']/canvas[1]]
        inner={'position':[center[i]/canvas[i] for i in (0,1)],'anchorPoint':[.5,.5],
               'size':[round(v,4) for v in base],'referenceSize':copy.deepcopy(base),'positionSpace':'canvas'}
        outer_args={k:copy.deepcopy(v) for k,v in legacy.items() if k in GEOMETRY_FIELDS and k!='opacity'}
        outer_args['scaleWidth']=outer_args.pop('horizontalScale',outer_args.get('scale',100))
        outer=_layout_stage({'tool':'set_clip_motion','args':outer_args},canvas,canvas)
        for k in (GEOMETRY_FIELDS-{'opacity'})|{'size'}:args.pop(k,None)
        args['layouts']=[inner,outer]
    return {'oldPosition':copy.deepcopy(legacy.get('position')),
            'oldAnchorPoint':copy.deepcopy(legacy.get('anchorPoint',[0,0])),
            'boundsRelativeToOrigin':list(bounds),'anchorPoint':[.5,.5],
            'dimensionBasis':measurement.get('dimensionBasis','point-text-ink-bounds'),
            'method':'ordered-exact-center-reframe' if animated else 'static-affine-center-offset'}


GEOMETRY_TOOLS={'set_clip_motion','set_graphic_group_transform','apply_transform_effect'}
LAYER_TOOLS={'add_graphic_text_layer','add_graphic_shape_layer'}
GEOMETRY_FIELDS={'position','anchorPoint','scale','scaleWidth','scaleHeight','horizontalScale',
    'uniformScale','rotation','skew','skewAxis','shutterAngle','sampling','opacity',
    'antiFlicker','cropLeft','cropTop','cropRight','cropBottom','keyframesByProperty'}
BINDING_FIELDS={'clipAlias','clipId','componentAlias','componentId'}


def _identity_stage(call,source,canvas):
    a=call['args']
    if any(isinstance(a.get(k),dict) for k in GEOMETRY_FIELDS):
        return False
    if any(a.get(k,0)!=0 for k in ('shutterAngle','antiFlicker','cropLeft','cropTop','cropRight','cropBottom')):
        return False
    if a.get('opacity',100)!=100 or a.get('keyframesByProperty'):
        return False
    try:
        m=matrix(call['tool'],a,source,canvas)
        return all(abs(m[i][j]-identity()[i][j])<1e-9 for i in range(3) for j in range(3))
    except MotionFoldError:
        return False


def _minimize_stages(stages,reference,canvas):
    """Remove identities; fold adjacent static, compatible source-space stages."""
    result=[]
    for call in stages:
        if _identity_stage(call,reference,canvas):
            continue
        if result and result[-1]['tool'] in ('apply_transform_effect','set_graphic_group_transform') and call['tool'] in ('apply_transform_effect','set_clip_motion'):
            pair=[result[-1],call]
            try:
                # Reuse the full safety gate (blur, opacity, curves, sampling).
                outer_motion=call['tool']=='set_clip_motion'
                probe=pair if outer_motion else pair+[{'tool':'set_clip_motion','args':{'position':[.5,.5]}}]
                folded=fold_affine_tools(probe,canvas if outer_motion else reference,reference)
                merged=next(c['args'] for c in folded if c['tool']=='set_clip_motion')
                merged.pop('horizontalScale',None)
                if not outer_motion:merged['scaleHeight']=merged.pop('scale')
                result[-1]={**copy.deepcopy(call),'tool':'set_clip_motion' if outer_motion else 'apply_transform_effect','args':merged}
                continue
            except MotionFoldError:
                pass
        result.append(copy.deepcopy(call))
    return result


def _layout_stage(call,reference,canvas):
    """Canonical stage: normalized dimensions, explicit input/position spaces."""
    tool=call['tool'];a=copy.deepcopy(call['args']);cw,ch=canvas;sw,sh=reference
    if a.get('keyframesByProperty'):
        raise ConversionError('layout stages require compact keyframe columns')
    uniform=a.get('uniformScale',tool!='apply_transform_effect')
    if not isinstance(uniform,bool):
        raise ConversionError('animated uniformScale requires an explicit selection curve')
    sy=a.get('scaleHeight',100) if tool=='apply_transform_effect' else a.get('scale',100)
    sx=sy if uniform else a.get('scaleWidth',100)
    width=round_relative_dimension(scale_relative_dimension(sw/cw,sx))
    height=round_relative_dimension(scale_relative_dimension(sh/ch,sy))
    layout={'position':a.get('position',[.5,.5]),'anchorPoint':a.get('anchorPoint',[.5,.5]),
            'size':pack_size(width,height),
            'referenceSize':[sw/cw,sh/ch],
            'positionSpace':'source' if tool=='apply_transform_effect' else 'canvas'}
    for key in ('rotation','skew','skewAxis','shutterAngle','antiFlicker',
                'cropLeft','cropTop','cropRight','cropBottom'):
        if a.get(key,0)!=0:layout[key]=a[key]
    if a.get('opacity',100)!=100:layout['opacity']=a['opacity']
    if 'sampling' in a:layout['sampling']=a['sampling']
    unknown=set(a)-GEOMETRY_FIELDS-BINDING_FIELDS-{'variant'}
    if unknown:
        raise ConversionError(f'unhandled layout fields: {sorted(unknown)}')
    return layout


def _ordered_layout_fallback(block,canvas,source,measurer):
    if source is None:
        raise ConversionError('sourceDisplaySize required for ordered layouts')
    motions=[c for c in block if c['tool']=='set_clip_motion']
    groups=[c for c in block if c['tool']=='set_graphic_group_transform']
    effects=[c for c in block if c['tool']=='apply_transform_effect']
    layers=[c for c in block if c['tool'] in LAYER_TOOLS]
    if len(motions)>1 or len(groups)>1:
        raise ConversionError('multiple Motion/group setters require instance resolution')
    bindings={c['args'].get('clipAlias',c['args'].get('clipId')) for c in motions+groups+effects+layers}
    if len(bindings)>1:
        raise ConversionError('geometry stages have mismatched clip bindings')
    if any((str(c['tool']).startswith('apply_') and c['tool']!='apply_transform_effect')
           or c['tool']=='set_clip_effect' for c in block):
        raise ConversionError('interleaved pixel effects require an explicit ordered pixel pipeline')
    if layers and list(source)!=list(canvas):
        raise ConversionError('graphic layouts require verified source canvas')
    reference=canvas if layers else source
    stages=_minimize_stages(groups+effects+motions,reference,canvas)
    layouts=[_layout_stage(c,reference,canvas) for c in stages]
    result=[]
    for call in block:
        if call['tool'] in GEOMETRY_TOOLS:
            if not layers and call['tool']=='set_clip_motion':
                dest=copy.deepcopy(call)
                dest['args']={k:v for k,v in dest['args'].items() if k in BINDING_FIELDS}
                dest['args']['layouts']=copy.deepcopy(layouts)
                if len(layouts)==1:
                    dest['args'].pop('layouts')
                    dest['args'].update(copy.deepcopy(layouts[0]))
                    if list(reference)==list(canvas):
                        dest['args'].pop('referenceSize',None)
                        dest['args'].pop('positionSpace',None)
                    dest['_canonicalGeometry']=True
                result.append(dest)
            continue
        dest=copy.deepcopy(call)
        if call['tool'] in LAYER_TOOLS:
            if call['tool']=='add_graphic_shape_layer':
                raise ConversionError('ordered shape layouts require a verified shape-size basis')
            converted,measured=_convert_tool_calls([dest],canvas_size=canvas,source_size=source,text_measurer=measurer)
            dest=converted[0];a=dest['args']
            if 'layouts' in a:
                a['layouts']=a['layouts']+copy.deepcopy(layouts)
                result.append(dest)
                continue
            local={k:a.pop(k) for k in list(a) if k in GEOMETRY_FIELDS or k=='size'}
            # Text geometry uses measured ink size, while its legacy anchor
            # is expressed relative to the graphic canvas. Keep both bases.
            local.setdefault('anchorPoint',[0,0])
            local.update(referenceSize=[measured[0]['widthPixels']/canvas[0],measured[0]['heightPixels']/canvas[1]],
                         positionSpace='canvas')
            a['layouts']=[local]+copy.deepcopy(layouts)
        result.append(dest)
    if not layers and not motions:
        binding={k:v for k,v in (effects+groups)[0]['args'].items() if k in {'clipAlias','clipId'}}
        if len(layouts)==1:
            layout=copy.deepcopy(layouts[0])
            if list(reference)==list(canvas):
                layout.pop('referenceSize');layout.pop('positionSpace')
            result.append({'tool':'set_clip_motion','args':{**binding,**layout},'_canonicalGeometry':True})
        else:
            result.append({'tool':'set_clip_motion','args':{**binding,'layouts':layouts}})
    return result


def unify_geometry_calls(calls,canvas,source,measurer):
    """One flat layout when exact; otherwise ordered layouts in the same tool."""
    result=[]
    starts=[i for i,c in enumerate(calls) if c['tool'] in
            ('insert_graphic_clip','create_graphic_clip','create_clip_from_project_item')]
    if not starts or starts[0]!=0:starts.insert(0,0)
    starts.append(len(calls))
    for start,end in zip(starts,starts[1:]):
        block=copy.deepcopy(calls[start:end])
        geometry=any(c['tool'] in ('apply_transform_effect','set_graphic_group_transform') for c in block)
        try:
            if geometry:
                block=fold_affine_tools(block,canvas,source)
            else:
                block=fold_graphic_motion(block,canvas,source)
        except MotionFoldError:
            block=_ordered_layout_fallback(block,canvas,source,measurer)
        result.extend(block)
    return result


def _convert_tool_calls(calls: list[dict[str, Any]], *, canvas_size: list[float],
                       source_size: list[float] | None,
                       text_measurer: TextMeasurer | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fold Motion and layer text scale into their relative dimensions.

    Does not compose clip Motion with text or any Transform effects.
    """
    cw, ch = (positive(v, 'canvas size') for v in canvas_size)
    result, receipts = copy.deepcopy(calls), []
    for index, call in enumerate(result):
        tool, args = call.get('tool'), call.get('args')
        if tool not in ('set_clip_motion', 'add_graphic_text_layer'):
            continue
        if not isinstance(args, dict):
            raise ConversionError(f'{tool}: args is missing')
        if call.pop('_canonicalGeometry',False):
            continue
        if 'layouts' in args:
            continue  # Already canonicalized by the ordered-layout fallback.
        if any(k in args for k in ('x','y','width','height','size')):
            raise ConversionError('input already contains v2 geometry fields')
        if 'position' not in args:
            raise ConversionError(f'{tool}: explicit position is required')
        if (args.get('keyframesByProperty') or {}).get('position'):
            raise ConversionError('legacy position keyframes require compact-column conversion first')
        split_position(args['position'])  # Validate without splitting vector curves.
        if tool == 'set_clip_motion':
            if source_size is None or len(source_size) != 2:
                raise ConversionError('sourceDisplaySize is required for Motion')
            sw, sh = (positive(v, 'source size') for v in source_size)
            receipt = {'callIndex': index, 'basis': 'source-display-size',
                       'widthPixels': sw, 'heightPixels': sh}
        else:
            legacy_text_args=copy.deepcopy(args)
            if text_measurer is None:
                raise ConversionError('a strict text measurer is required')
            doc = args.get('textDocument')
            if not isinstance(doc, dict):
                raise ConversionError('textDocument is missing')
            receipt = {'callIndex': index, 'basis': 'font-layout-ink-bounds',
                       **text_measurer.measure(doc)}
            sw, sh = receipt['widthPixels'], receipt['heightPixels']
        args['width'], args['height'] = sw/cw, sh/ch
        omitted = {}
        if tool=='set_clip_motion':
            if any((args.get('keyframesByProperty') or {}).get(k) for k in ('scale','scaleWidth','uniformScale')):
                raise ConversionError('legacy Motion scale keyframes require compact-column conversion first')
            uniform=args.get('uniformScale',True)
            if not isinstance(uniform,bool):
                raise ConversionError('animated Motion uniformScale requires curve composition')
            vertical=args.get('scale',100)
            horizontal=vertical if uniform else args.get('scaleWidth',100)
            args['width']=scale_relative_dimension(sw/cw,horizontal)
            args['height']=scale_relative_dimension(sh/ch,vertical)
            receipt['absorbedMotionGeometry']={k:args.pop(k) for k in ('scale','scaleWidth','uniformScale') if k in args}
        if tool == 'add_graphic_text_layer':
            if any((args.get('keyframesByProperty') or {}).get(k) for k in ('scale','horizontalScale','uniformScale')):
                raise ConversionError('legacy text scale keyframes require compact-column conversion first')
            uniform = args.get('uniformScale',True)
            if not isinstance(uniform,bool):
                raise ConversionError('animated text uniformScale requires curve composition')
            scale = args.get('scale',100)
            def scaled_dimension(base, value):
                if isinstance(value,dict):
                    times,values=value.get('timeSeconds'),value.get('values')
                    if not isinstance(times,list) or not isinstance(values,list) or not values or len(times)!=len(values):
                        raise ConversionError('text scale keyframes require equal nonempty time/value columns')
                    result=copy.deepcopy(value)
                    result['values']=[scaled_dimension(base,v) for v in values]
                    return result
                if type(value) not in (int,float) or not math.isfinite(value):
                    raise ConversionError('text scale must be a finite scalar or compact curve')
                return base*value/100
            args['height']=scaled_dimension(sh/ch,scale)
            if uniform:
                args['width']=scaled_dimension(sw/cw,scale)
            else:
                args['width']=scaled_dimension(sw/cw,args.get('horizontalScale',100))
            receipt['convertedDimensions']=copy.deepcopy({'width':args['width'],'height':args['height']})
            if 'scale' in args:
                receipt['absorbedTextScale']=args.pop('scale')
            receipt['absorbedTextGeometry']={k:args.pop(k) for k in ('horizontalScale','uniformScale') if k in args}
            for key in ('parentWidth','parentHeight','parentRotation'):
                if key in args and type(args[key]) in (int,float) and args[key]==0:
                    omitted[key]=args.pop(key)
            sides=args.get('maskSides')
            if isinstance(sides,dict) and sides and set(sides)<= {'top','bottom','left','right'} and all(v is False for v in sides.values()):
                omitted['maskSides']=args.pop('maskSides')
        for key in ('cropLeft','cropTop','cropRight','cropBottom'):
            if key in args and type(args[key]) in (int,float) and args[key] == 0:
                omitted[key] = args.pop(key)
        if omitted:
            receipt['omittedDefaults'] = omitted
        for key in ('width','height'):
            args[key]=round_relative_dimension(args[key])
        receipt['convertedDimensions']=copy.deepcopy({'width':args['width'],'height':args['height']})
        args['size']=pack_size(args.pop('width'),args.pop('height'))
        if tool=='add_graphic_text_layer':
            receipt['centerConversion']=center_text_geometry(args,receipt,[cw,ch],legacy_text_args)
            receipt['originalTextArgs']=legacy_text_args
            receipt['convertedTextArgs']=copy.deepcopy(args)
        geometry_order = ('position','anchorPoint','size','scale',
                          'scaleWidth','uniformScale','rotation')
        call['args'] = {**{key:args[key] for key in geometry_order if key in args},
                        **{key:value for key,value in args.items() if key not in geometry_order}}
        receipt['canvasSize'] = [cw, ch]
        receipts.append(receipt)
    order=text_before_opacity_order(result)
    result=[result[i] for i in order]
    for receipt in receipts:
        receipt['originalCallIndex']=receipt['callIndex']
        receipt['callIndex']=order.index(receipt['callIndex'])
    if receipts and order!=list(range(len(order))):
        receipts[0]['originalCallOrder']=order
    return result, receipts


def text_before_opacity_order(calls):
    """Reorder text within each insert block and binding, never across clips."""
    order=list(range(len(calls)))
    boundaries=[i for i,c in enumerate(calls) if c.get('tool') in
                ('insert_graphic_clip','create_graphic_clip','create_clip_from_project_item')]
    if not boundaries or boundaries[0]!=0:boundaries.insert(0,0)
    boundaries.append(len(calls))
    for start,end in zip(boundaries,boundaries[1:]):
        opacities=[i for i in range(start,end) if calls[i].get('tool')=='set_clip_opacity']
        for opacity in opacities:
            binding=lambda i: calls[i].get('args',{}).get('clipAlias',calls[i].get('args',{}).get('clipId'))
            texts=[i for i in range(opacity+1,end) if calls[i].get('tool')=='add_graphic_text_layer'
                   and binding(i)==binding(opacity) and order.index(i)>order.index(opacity)]
            for i in texts:order.remove(i)
            place=order.index(opacity)
            order[place:place]=texts
    return order


def restore_tool_calls(calls: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Restore legacy parameterization for unchanged v2-converted targets.

Not an executor for arbitrary new predictions: changed width/height need a
separate, validated execution adapter. No caller may silently ignore them.
"""
    text_compaction=next((r for r in receipts if r.get('basis')=='text-document-compaction'),None)
    if text_compaction is not None:
        if calls != text_compaction['convertedToolCalls']:
            raise ConversionError('modified compact text cannot be restored as the original target')
        return copy.deepcopy(text_compaction['originalToolCalls'])
    precision=next((r for r in receipts if r.get('basis')=='coordinate-precision'),None)
    if precision is not None:
        if calls!=precision['convertedToolCalls']:
            raise ConversionError('modified rounded geometry cannot be restored as the original target')
        return copy.deepcopy(precision['originalToolCalls'])
    folded=next((r for r in receipts if r.get('basis') in ('clip-motion-layer-fold','unified-layout-fold')),None)
    if folded is not None:
        if calls!=folded['convertedToolCalls']:
            raise ConversionError('modified folded geometry cannot be restored as the original target')
        return copy.deepcopy(folded['originalToolCalls'])
    result = copy.deepcopy(calls)
    by_index = {r['callIndex']: r for r in receipts}
    for index, call in enumerate(result):
        if call.get('tool') not in ('set_clip_motion', 'add_graphic_text_layer'):
            continue
        args = call['args']
        receipt=by_index.get(index)
        if receipt is not None and 'originalTextArgs' in receipt:
            if args!=receipt['convertedTextArgs']:
                raise ConversionError('modified centered text cannot be restored as the original target')
            call['args']=copy.deepcopy(receipt['originalTextArgs'])
            continue
        if 'position' not in args:
            raise ConversionError('missing v2 position')
        receipt = by_index.get(index)
        if receipt is None:
            raise ConversionError('missing base-size receipt')
        cw, ch = receipt['canvasSize']
        expected=receipt.get('convertedDimensions',{'width':receipt['widthPixels']/cw,'height':receipt['heightPixels']/ch})
        unpack_size(args.get('size'))
        if args.get('size') != pack_size(expected['width'],expected['height']):
            raise ConversionError('changed dimensions require a v2 execution adapter')
        split_position(args['position'])
        args.pop('size')
        args.update(receipt.get('omittedDefaults',{}))
        if 'absorbedTextScale' in receipt:
            args['scale']=copy.deepcopy(receipt['absorbedTextScale'])
        args.update(copy.deepcopy(receipt.get('absorbedTextGeometry',{})))
        args.update(copy.deepcopy(receipt.get('absorbedMotionGeometry',{})))
    original_order=next((r['originalCallOrder'] for r in receipts if 'originalCallOrder' in r),None)
    if original_order is not None:
        result=[call for _,call in sorted(zip(original_order,result))]
    return result


def section_json(prompt: str, name: str) -> dict[str, Any]:
    marker = name + ':\n'
    if marker not in prompt:
        raise ConversionError(f'missing {name} input section')
    try:
        value, _ = json.JSONDecoder().raw_decode(prompt.split(marker, 1)[1].lstrip())
    except ValueError as exc:
        raise ConversionError(f'invalid {name}') from exc
    if value is None and name == 'source_asset_json':
        return {}
    if not isinstance(value, dict):
        raise ConversionError(f'{name} must be an object')
    return value


def replace_section_json(prompt: str, name: str, value: dict[str, Any]) -> str:
    marker = name + ':\n'
    start = prompt.index(marker) + len(marker)
    while start < len(prompt) and prompt[start].isspace():
        start += 1
    _, length = json.JSONDecoder().raw_decode(prompt[start:])
    return prompt[:start] + json.dumps(value, ensure_ascii=False, separators=(',', ':')) + prompt[start+length:]


def convert_project_state(state: dict[str, Any], *, source_sizes: dict[str, list[float]],
                          text_measurer: TextMeasurer) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert compact component properties, retaining clip IDs/times/other effects.

    source_sizes is keyed by the project-item node IDs used in THIS state.
    A missing size is an error, never an assumed canvas-sized source.
    """
    result, receipts = copy.deepcopy(state), []
    for seq in result.get('project', {}).get('sequences', []):
        frame = seq.get('frame_size', {})
        canvas = [frame.get('width'), frame.get('height')]
        for track in seq.get('video_tracks', []):
            for clip in track.get('clips', []):
                source_id = (clip.get('project_item') or {}).get('node_id')
                components=clip.get('components',[])
                if components:
                    mapping={'motion':'set_clip_motion','graphic_text':'add_graphic_text_layer',
                             'graphic_shape':'add_graphic_shape_layer','opacity':'set_clip_opacity',
                             'transform':'apply_transform_effect','graphic_group':'set_graphic_group_transform'}
                    calls=[{'tool':mapping.get(c.get('component'),'__unchanged_component'),
                            'args':copy.deepcopy(c.get('properties',{})),
                            '_component':copy.deepcopy(c)} for c in components]
                    for call in calls:
                        if call['tool'] in ('set_clip_motion','add_graphic_text_layer'):
                            call['args'].setdefault('position',[.5,.5])
                    converted,measured=convert_tool_calls(calls,canvas_size=canvas,
                        source_size=source_sizes.get(source_id) or source_sizes.get('clip:'+str(clip.get('node_id'))),text_measurer=text_measurer)
                    clip['components']=[]
                    for call in converted:
                        comp=call.get('_component',{'component':'motion'});comp['properties']=call['args']
                        clip['components'].append(comp)
                    for receipt in measured:
                        receipt.update(sequenceName=seq.get('name'),clipId=clip.get('node_id'))
                        receipts.append(receipt)
                    continue
    return result, receipts


class StateSizeIndex:
    """Recover prior-clip sizes from real source/sequence metadata, not guesses."""
    def __init__(self):
        self.sizes = {}
        self.conflicts = set()
        self.generated_sizes = {}
        self.generated_conflicts = set()

    def identity(self, row, value):
        if not isinstance(value,str):
            return None
        raw = decode_local_ids(value,row.get('metadata',{}).get('localIdMap',[]))
        raw = raw.removeprefix('project-item:').removeprefix('sequence:')
        return str(row.get('metadata',{}).get('case_id')), raw

    def add_row(self, row):
        prompt = next((m['content'] for m in row.get('messages',[]) if m.get('role')=='user'),'')
        state = section_json(prompt,'project_state_json')
        asset = section_json(prompt,'source_asset_json')
        candidates = []
        # Generated items (notably Adjustment Layers) are exported using
        # their owning sequence canvas, not an intrinsic media pixel size.
        if asset.get('kind') == 'generated_item':
            key=self.identity(row,asset.get('projectItemAlias'))
            size=asset.get('sourceDisplaySize')
            if key is not None and isinstance(size,list) and len(size)==2:
                size=[positive(v,'generated-item display size') for v in size]
                sequences=state.get('project',{}).get('sequences',[])
                active=state.get('project',{}).get('active_sequence_alias')
                owner=self.identity(row,active)
                if owner is None and len(sequences)==1:
                    owner=self.identity(row,(sequences[0].get('project_item') or {}).get('node_id'))
                if owner is None:
                    raise ConversionError('generated-item size requires an unambiguous owning sequence ID')
                scoped=(*key,owner[1])
                if scoped in self.generated_sizes and self.generated_sizes[scoped]!=size:
                    self.generated_sizes.pop(scoped)
                    self.generated_conflicts.add(scoped)
                    raise ConversionError(f'inconsistent generated-item size within sequence {scoped}')
                if scoped not in self.generated_conflicts:
                    self.generated_sizes[scoped]=size
        else:
            candidates.append((asset.get('projectItemAlias'),asset.get('sourceDisplaySize')))
        target = row.get('solution') or next((m['content'] for m in row.get('messages',[]) if m.get('role')=='assistant'),'')
        if target:
            calls = json.loads(target.split('</think>')[-1]).get('ToolCalls',[])
            for call in calls:
                if call.get('tool') in ('insert_graphic_clip','create_graphic_clip'):
                    args = call.get('args',{})
                    candidates.append((args.get('sourceProjectItemAlias'),asset.get('sourceDisplaySize')))
        for seq in state.get('project',{}).get('sequences',[]):
            frame = seq.get('frame_size',{})
            candidates.append(((seq.get('project_item') or {}).get('node_id'),[frame.get('width'),frame.get('height')]))
        for item,size in candidates:
            key = self.identity(row,item)
            if key is None or not isinstance(size,list) or len(size)!=2:
                continue
            try:
                size = [positive(v,'source/sequence display size') for v in size]
            except ConversionError:
                continue
            if key in self.sizes and self.sizes[key] != size:
                self.sizes.pop(key)
                self.conflicts.add(key)
                raise ConversionError(f'inconsistent display size for project item {key}')
            if key not in self.conflicts:
                self.sizes[key] = size

    def for_state(self, row, state):
        result = {}
        for seq in state.get('project',{}).get('sequences',[]):
            for track in seq.get('video_tracks',[]):
                for clip in track.get('clips',[]):
                    local_id = (clip.get('project_item') or {}).get('node_id')
                    key = self.identity(row,local_id)
                    owner=self.identity(row,(seq.get('project_item') or {}).get('node_id'))
                    scoped=(*key,owner[1]) if key is not None and owner is not None else None
                    if scoped in self.generated_conflicts:
                        raise ConversionError(f'generated-item state size is ambiguous within sequence {scoped}')
                    if scoped in self.generated_sizes:
                        result[local_id] = self.generated_sizes[scoped]
                    elif key in self.sizes:
                        result[local_id] = self.sizes[key]
                    elif key not in self.conflicts and (clip.get('project_item') or {}).get('is_sequence'):
                        size=self._original_sequence_size(key)
                        if size is not None:
                            self.sizes[key]=size
                            result[local_id]=size
                    elif key is None and clip.get('kind')=='graphic_clip' and clip.get('node_id'):
                        raw_clip=decode_local_ids(clip['node_id'],row.get('metadata',{}).get('localIdMap',[]))
                        size=self._original_graphic_clip_size(str(row.get('metadata',{}).get('case_id')),
                            owner[1] if owner else None,raw_clip.removeprefix('clip:'))
                        if size is not None:result['clip:'+clip['node_id']]=size
        return result

    def _original_sequence_size(self,key):
        """A nested sequence can have no SFT insert row of its own.

        Read its exact canvas from the original project, never its parent's
        canvas or a guessed media size.
        """
        if key is None:return None
        from graphic_group_recovery import case_export_records,original_project
        try:
            base,_,_=case_export_records(key[0])
            manifest=next(base.glob('*.training_clean.forward_steps.json'))
            path=base/(manifest.name.removesuffix('.training_clean.forward_steps.json')+'.json')
            raw=original_project(str(path))
            matches=[s for s in raw['project']['sequences']
                     if (s.get('project_item') or {}).get('node_id')==key[1]]
            if len(matches)!=1:return None
            frame=matches[0]['frame_size']
            return [positive(frame.get(k),'original nested sequence size') for k in ('width','height')]
        except (OSError,ValueError,KeyError,StopIteration):
            return None

    def _original_graphic_clip_size(self,case_id,sequence_id,clip_id):
        """Use an original graphic's explicit FrameRect, not a canvas default."""
        if sequence_id is None:return None
        from graphic_group_recovery import case_export_records,original_project
        try:
            base,_,_=case_export_records(case_id)
            manifest=next(base.glob('*.training_clean.forward_steps.json'))
            raw=original_project(str(base/(manifest.name.removesuffix('.training_clean.forward_steps.json')+'.json')))
            matches=[c for s in raw['project']['sequences']
                     if (s.get('project_item') or {}).get('node_id')==sequence_id
                     for t in s.get('video_tracks',[]) for c in t.get('clips',[])
                     if c.get('node_id')==clip_id and
                     (c.get('kind')=='graphic_clip' or
                      (c.get('project_item') is None and any(x.get('match_name') in
                       ('AE.ADBE Graphic Group','AE.ADBE Text','AE.ADBE Shape') for x in c.get('components',[]))))]
            if len(matches)!=1:return None
            frame=matches[0]['frame_size']
            return [positive(frame.get(k),'original graphic FrameRect size') for k in ('width','height')]
        except (OSError,ValueError,KeyError,StopIteration):
            return None


def apply_tool_properties_to_state(state: dict[str, Any], calls: list[dict[str, Any]], *,
                                   clip_id: str, source_asset: dict[str, Any]) -> dict[str, Any]:
    """Apply one atomic insert step to a compact state, without rendering/inference.

    This is a property-state updater for the supported insert-step contract,
    not a general tool executor. Unsupported operations fail explicitly.
    """
    result = copy.deepcopy(state)
    project = result.get('project', {})
    seqs = project.get('sequences', [])
    active = project.get('active_sequence_alias')
    matches = [s for s in seqs if active in ((s.get('project_item') or {}).get('node_id'),
                'sequence:'+str((s.get('project_item') or {}).get('node_id')))]
    if len(matches) != 1:
        if len(seqs) != 1:
            raise ConversionError('active sequence is ambiguous')
        matches = seqs
    sequence = matches[0]
    current = None
    for call in calls:
        tool, args = call.get('tool'), copy.deepcopy(call.get('args', {}))
        if tool in ('create_clip_from_project_item','insert_graphic_clip','create_graphic_clip'):
            if current is not None:
                raise ConversionError('property updater supports one inserted clip per step')
            track_type = args.get('trackType','video')
            if track_type not in ('video','audio'):
                raise ConversionError('unsupported track type')
            tracks = sequence.setdefault('video_tracks' if track_type=='video' else 'audio_tracks', [])
            index = int(args.get('trackIndex',0))
            matches = [t for t in tracks if t.get('index') == index]
            if not matches:
                raise ConversionError('insert track is absent from the input state')
            track = matches[0]
            if any(c.get('node_id')==clip_id for t in tracks for c in t.get('clips',[])):
                raise ConversionError('inserted clip ID already exists')
            item_id = args.get('projectItemAlias') or args.get('sourceProjectItemAlias') or source_asset.get('projectItemAlias')
            if isinstance(item_id,str):
                item_id = item_id.removeprefix('project-item:').removeprefix('sequence:')
            start = args.get('startTimeSeconds',0)
            end = args.get('endTimeSeconds')
            if end is None and args.get('durationSeconds') is not None:
                end = start + args['durationSeconds']
            if end is None:
                raise ConversionError('clip end/duration is missing')
            current = {'index':len(track.get('clips',[])), 'kind':'graphic_clip' if tool!='create_clip_from_project_item' else 'clip',
                'name':args.get('name') or source_asset.get('name'), 'node_id':clip_id,
                'media_type':'Video' if track_type=='video' else 'Audio',
                'startTimeSeconds':start, 'endTimeSeconds':end,
                'project_item':{'node_id':item_id,'name':source_asset.get('name'),
                    'is_sequence':source_asset.get('kind')=='sequence'}, 'components':[]}
            for key in ('sourceInSeconds','sourceOutSeconds'):
                if key in args:
                    current[key] = args[key]
            if source_asset.get('caption'):
                current['caption'] = source_asset['caption']
            track.setdefault('clips',[]).append(current)
            continue
        if current is None:
            raise ConversionError('property update precedes clip creation')
        tag = {'set_clip_motion':'motion','set_clip_opacity':'opacity',
               'set_graphic_group_transform':'graphic_group','add_graphic_text_layer':'graphic_text',
               'add_graphic_shape_layer':'graphic_shape'}.get(tool)
        if tag is None and isinstance(tool,str) and tool.startswith('apply_') and tool.endswith('_effect'):
            tag = tool[len('apply_'):-len('_effect')]
        if tag is None:
            raise ConversionError(f'unsupported property-update tool: {tool}')
        for binding in ('clipAlias','clipId','componentAlias','componentId'):
            args.pop(binding,None)
        component = {'component':tag,'properties':args}
        if tool in ('set_clip_motion','set_clip_opacity','set_graphic_group_transform'):
            current['components'] = [c for c in current['components'] if c.get('component')!=tag]
        current['components'].append(component)
    return result


def convert_training_row(row: dict[str, Any], measurer: TextMeasurer,
                         state_source_sizes: dict[str, list[float]] | None = None,
                         *,recover_missing_groups: bool = False,recover_text_layout: bool = False) -> dict[str, Any]:
    result = copy.deepcopy(row)
    if recover_text_layout:
        from graphic_group_recovery import recover_text_layout_metadata
        result,evidence=recover_text_layout_metadata(result)
        if evidence is not None:result.setdefault('metadata',{})['textLayoutRecovery']=evidence
    if recover_missing_groups:
        from graphic_group_recovery import recover_missing_graphic_group
        result,evidence=recover_missing_graphic_group(result)
        if evidence is not None:
            result.setdefault('metadata',{})['graphicGroupRecovery']=evidence
    prompt = next((m['content'] for m in row.get('messages', []) if m.get('role') == 'user'), '')
    state = section_json(prompt, 'project_state_json')['project']
    active = state.get('active_sequence_alias')
    sequences = state.get('sequences', [])
    matches = [s for s in sequences if (s.get('project_item') or {}).get('node_id') == active
               or 'sequence:' + str((s.get('project_item') or {}).get('node_id')) == active]
    if len(matches) != 1:
        if len(sequences) != 1:
            raise ConversionError('active sequence is ambiguous')
        matches = sequences
    frame = matches[0].get('frame_size', {})
    asset = section_json(prompt, 'source_asset_json')
    target_message = next((m for m in result.get('messages', []) if m.get('role') == 'assistant'), None)
    target = result.get('solution') if target_message is None else target_message['content']
    if not isinstance(target, str):
        raise ConversionError('training target is missing')
    prefix, sep, tail = target.rpartition('</think>')
    envelope = json.loads(tail if sep else target)
    converted, receipts = convert_tool_calls(envelope['ToolCalls'],
        canvas_size=[frame.get('width'), frame.get('height')],
        source_size=asset.get('sourceDisplaySize'), text_measurer=measurer)
    if restore_tool_calls(converted, receipts) != envelope['ToolCalls']:
        raise ConversionError('lossless target roundtrip failed')
    envelope['ToolCalls'] = converted
    new_target = (prefix + sep + '\n\n' if sep else '') + json.dumps(envelope, ensure_ascii=False, separators=(',', ':'))
    if target_message is not None:
        target_message['content'] = new_target
    if 'solution' in result:
        result['solution'] = new_target
    state_receipts = []
    if state_source_sizes is not None:
        old_state = section_json(prompt, 'project_state_json')
        new_state, state_receipts = convert_project_state(old_state,
            source_sizes=state_source_sizes,text_measurer=measurer)
        for message in result.get('messages',[]):
            if message.get('role') == 'user':
                message['content'] = replace_section_json(message['content'],'project_state_json',new_state)
    result.setdefault('metadata', {})['geometryConverterV2'] = {
        'version': 'unified-layouts-v2-size-tuple-4dp', 'scaleUnit': 'absorbed-into-normalized-size',
        'relativeDimensionDecimalPlaces':4,
        'positionDecimalPlaces':4,'anchorPointDecimalPlaces':4,
        'textScale':'scale-and-horizontalScale-absorbed-into-width-height',
        'textCallOrder':'before-clip-opacity',
        'graphicMotion':'folded-into-each-layer-when-exact',
        'positionRepresentation':'original-vector', 'omittedDefaults':'static-zero-motion-crop',
        'sizeRepresentation':'width-height-pair;shared-vector-curve-or-independent-axis-curves',
        'dimensions': 'motion-and-text-scale-folded;unrotated-normalized', 'targetOnly': state_source_sizes is None,
        'transformEffects': 'folded-or-ordered-layouts;no-legacy-transform-tools',
        'layoutOrder':'inner-to-outer;layer-group-transform-motion',
        'textAnchor':'bbox-or-paragraph-frame-center',
        'measurements': receipts, 'stateMeasurements':state_receipts}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-jsonl', required=True)
    parser.add_argument('--errors-jsonl', required=True)
    parser.add_argument('--media-root')
    parser.add_argument('--font-map', help='JSON map of font names to exact font files')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--convert-state',action='store_true',
                        help='also migrate compact input properties using source sizes from prior rows')
    parser.add_argument('--recover-missing-graphic-groups',action='store_true',
                        help='recover omitted Group authoring from the original case archive before conversion')
    parser.add_argument('--recover-text-layout-metadata',action='store_true',
                        help='recover missing paragraph bounds/explicit leading from original authoring')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    paths = [Path(p).resolve() for p in (args.input_jsonl, args.output_jsonl, args.errors_jsonl)]
    if len(set(paths)) != 3 or any(p.exists() for p in paths[1:]):
        parser.error('input/output/error paths must differ; outputs must not exist')
    mapping = json.loads(Path(args.font_map).read_text()) if args.font_map else None
    measurer = TextMeasurer(args.media_root, mapping)
    size_index = StateSizeIndex()
    counts = {'rows': 0, 'converted': 0, 'failed': 0}
    with paths[0].open() as source, paths[1].open('x') as output, paths[2].open('x') as errors:
        for index, line in enumerate(source):
            if args.limit is not None and index >= args.limit:
                break
            row = None
            counts['rows'] += 1
            try:
                row = json.loads(line)
                sizes = None
                if args.convert_state:
                    size_index.add_row(row)
                    prompt = next(m['content'] for m in row['messages'] if m.get('role')=='user')
                    sizes = size_index.for_state(row,section_json(prompt,'project_state_json'))
                converted = convert_training_row(row, measurer,sizes,
                    recover_missing_groups=args.recover_missing_graphic_groups,
                    recover_text_layout=args.recover_text_layout_metadata)
                output.write(json.dumps(converted, ensure_ascii=False) + '\n')
                counts['converted'] += 1
            except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
                errors.write(json.dumps({'rowIndex': index, 'caseId': (row or {}).get('metadata', {}).get('case_id'),
                                        'errorType': type(exc).__name__, 'error': str(exc)}, ensure_ascii=False) + '\n')
                counts['failed'] += 1
    print(json.dumps(counts))
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
