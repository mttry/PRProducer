"""Ordered affine folding without silently baking/re-fitting animation curves.

The serialized tools remain Motion/text/shape; composition receipts retain the
original calls. Unsupported animated matrix products or ordered pixel effects
raise instead of dropping an operation.
"""
import copy
import math
from graphic_motion_fold import MotionFoldError

GEOMETRY = {'set_clip_motion', 'set_graphic_group_transform', 'apply_transform_effect'}
BINDINGS = {'clipAlias', 'clipId', 'componentAlias', 'componentId'}


def multiply(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def identity():
    return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def point(m, p):
    return [m[0][0]*p[0]+m[0][1]*p[1]+m[0][2],
            m[1][0]*p[0]+m[1][1]*p[1]+m[1][2]]


def scalar(v):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise MotionFoldError('animated/nonfinite affine value requires exact curve composition')
    return float(v)


def axes(tool, a):
    if tool == 'apply_transform_effect':
        sy = a.get('scaleHeight', 100)
        # Transform's explicit axes are independent unless linkage is explicit.
        return (sy if a.get('uniformScale', False) is True else a.get('scaleWidth', 100)), sy
    sy = a.get('scale', 100)
    return (sy if a.get('uniformScale', True) is True else
            a.get('horizontalScale' if tool.startswith('add_graphic') else 'scaleWidth', 100)), sy


def matrix(tool, a, source, canvas, *, omit_position=False):
    sx, sy = (scalar(v)/100 for v in axes(tool, a))
    r, skew, axis = (math.radians(scalar(a.get(k, 0))) for k in ('rotation', 'skew', 'skewAxis'))
    if abs(math.cos(skew)) < 1e-8:
        raise MotionFoldError('singular skew angle')
    k, c, s = math.tan(skew), math.cos(axis), math.sin(axis)
    # Premiere axis 90 is horizontal shear (negative X for positive skew).
    h = [[1-k*c*s, -k*s*s, 0], [k*c*c, 1+k*c*s, 0], [0, 0, 1]]
    rotate = [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]
    linear = multiply(rotate, multiply(h, [[sx, 0, 0], [0, sy, 0], [0, 0, 1]]))
    anchor = a.get('anchorPoint', [0, 0] if tool.startswith('add_graphic') else [.5, .5])
    pos = [0, 0] if omit_position else a.get('position', [.5, .5])
    ap = [scalar(anchor[i])*source[i] for i in (0, 1)]
    reference = source if tool == 'apply_transform_effect' else canvas
    pp = [scalar(pos[i])*reference[i] for i in (0, 1)]
    transformed_anchor = point(linear, ap)
    linear[0][2], linear[1][2] = (pp[i]-transformed_anchor[i] for i in (0, 1))
    return linear


def decompose(m):
    a, b, c, d = m[0][0], m[0][1], m[1][0], m[1][1]
    sx = math.hypot(a, c)
    if sx < 1e-10:
        sy = math.hypot(b, d)
        return 0., sy, math.degrees(math.atan2(-b, d)) if sy else 0., 0.
    sy = (a*d-b*c)/sx
    projection = (a*b+c*d)/sx
    if sy < -1e-9:
        raise MotionFoldError('reflection cannot be represented by nonnegative width/height')
    if abs(sy) < 1e-10 and abs(projection) > 1e-9:
        raise MotionFoldError('rank-one matrix requires an additional affine representation')
    return sx, max(0., sy), math.degrees(math.atan2(c, a)), -math.degrees(math.atan(projection/sy)) if sy else 0.


def identity_linear(m):
    return all(abs(m[i][j]-(1 if i == j else 0)) < 1e-9 for i in (0, 1) for j in (0, 1))


def curve(a):
    found = [(k,v) for k,v in a.items() if isinstance(v,dict) and 'timeSeconds' in v]
    if not found:
        return None
    if len(found) != 1 or found[0][0] != 'position':
        raise MotionFoldError('animated matrix product requires an exact stack or explicit baking policy')
    return found[0][1]


def compose(stages, anchor, source, canvas):
    total = identity()
    moving = None
    effective_linear = []
    for tool, a, size in stages:
        position_curve = curve(a)
        m = matrix(tool, a, size, canvas, omit_position=position_curve is not None)
        if not identity_linear(m):
            effective_linear.append((tool,a))
        if moving is not None and not identity_linear(m):
            raise MotionFoldError('transforming a vector curve needs velocity/spatial-curve rebasing')
        total = multiply(m, total)
        if position_curve is not None:
            if moving is not None:
                raise MotionFoldError('multiple animated translations require exact curve composition')
            moving = copy.deepcopy(position_curve)
            reference = size if tool == 'apply_transform_effect' else canvas
            ratios = [reference[i]/canvas[i] for i in (0,1)]
            if abs(ratios[0]-ratios[1])>1e-9 and any(k in moving for k in ('inVelocity','outVelocity','spatialInterpolation')):
                raise MotionFoldError('source-space vector curve requires temporal/spatial velocity rebasing')
            moving['values'] = [[p[i]*ratios[i] for i in (0,1)] for p in moving['values']]
    sx, sy, rotation, skew = decompose(total)
    skew_axis = 90 if abs(skew)>1e-9 else 0
    if len(effective_linear)==1:
        # Do not turn one authored skew into an unnecessarily decomposed
        # rotation + unequal scales + another skew.
        tool,a = effective_linear[0]
        sx,sy = (scalar(v)/100 for v in axes(tool,a))
        rotation,skew,skew_axis = (scalar(a.get(k,0)) for k in ('rotation','skew','skewAxis'))
    position = point(total, [anchor[i]*source[i] for i in (0,1)])
    position = [position[i]/canvas[i] for i in (0,1)]
    if moving is not None:
        moving['values'] = [[p[i]+position[i] for i in (0,1)] for p in moving['values']]
        position = moving
    return dict(position=position, anchorPoint=copy.deepcopy(anchor), scale=sy*100,
                scaleWidth=sx*100, horizontalScale=sx*100, uniformScale=False,
                rotation=rotation, skew=skew, skewAxis=skew_axis)


def fold_affine_tools(calls, canvas_size, source_size):
    """Fold group -> ordered Transform effects -> clip Motion for each insert."""
    result = copy.deepcopy(calls)
    starts = [i for i,c in enumerate(result) if c.get('tool') in
              ('insert_graphic_clip','create_graphic_clip','create_clip_from_project_item')]
    if not starts or starts[0] != 0:
        starts.insert(0,0)
    starts.append(len(result))
    remove = set()
    for start,end in zip(starts, starts[1:]):
        groups = [i for i in range(start,end) if result[i].get('tool')=='set_graphic_group_transform']
        effects = [i for i in range(start,end) if result[i].get('tool')=='apply_transform_effect']
        if not groups and not effects:
            continue
        motions = [i for i in range(start,end) if result[i].get('tool')=='set_clip_motion']
        layers = [i for i in range(start,end) if result[i].get('tool') in ('add_graphic_text_layer','add_graphic_shape_layer')]
        if not layers and not motions:
            raise MotionFoldError('geometry stack has no destination Motion/layer')
        if len(groups)>1 or len(motions)>1:
            raise MotionFoldError('multiple group/Motion setters require final-instance resolution')
        if source_size is None:
            raise MotionFoldError('geometry stack requires sourceDisplaySize')
        if layers and list(source_size)!=list(canvas_size):
            raise MotionFoldError('graphic stack requires verified source canvas')
        geometry_indices = groups+effects+motions
        for i in range(start,end):
            t=result[i].get('tool','')
            if t.startswith('apply_') and i not in effects:
                raise MotionFoldError('interleaved pixel effect/crop cannot be collapsed into geometry')
        bound = {result[i]['args'].get('clipAlias',result[i]['args'].get('clipId')) for i in geometry_indices+layers}
        if len(bound)>1:
            raise MotionFoldError('geometry stack has mismatched clip bindings')
        pixel_parameters = {}
        for i in geometry_indices:
            a=result[i]['args']
            if any(a.get(k,0)!=0 for k in ('cropLeft','cropTop','cropRight','cropBottom','antiFlicker')):
                raise MotionFoldError('crop/anti-flicker requires preserving the pixel operation stage')
            if a.get('shutterAngle',0)!=0:
                raise MotionFoldError('ordered motion blur requires stack preservation; not a single final shutter angle')
            if a.get('opacity',100)!=100:
                raise MotionFoldError('Transform opacity requires ordered alpha composition')
            sampling=a.get('sampling','bilinear')
            if 'sampling' in pixel_parameters and pixel_parameters['sampling']!=sampling:
                raise MotionFoldError('mixed sampling kernels cannot be collapsed losslessly')
            pixel_parameters['sampling']=sampling
        # Clip Motion is evaluated last, regardless of setter call order;
        # Transform effects keep order and use native source coordinates.
        ordered = groups+effects+motions
        destinations = layers or motions
        for destination in destinations:
            original = result[destination]['args']
            is_shape = result[destination]['tool']=='add_graphic_shape_layer'
            local = original.get('shapeSpec') if is_shape else original
            if not isinstance(local,dict):
                raise MotionFoldError('shapeSpec missing')
            anchor=local.get('anchorPoint',[0,0] if layers else [.5,.5])
            if isinstance(anchor,dict):
                raise MotionFoldError('animated destination anchor needs exact curve composition')
            stages=[]
            size=source_size
            if layers:
                stages.append((result[destination]['tool'],local,canvas_size))
                size=canvas_size
            for i in ordered:
                stages.append((result[i]['tool'],result[i]['args'],size))
                if result[i]['tool'] != 'apply_transform_effect':
                    size=canvas_size
            merged=compose(stages,anchor,source_size,canvas_size)
            merged.update(pixel_parameters)
            if not layers:
                merged.pop('horizontalScale',None)
            else:
                merged.pop('scaleWidth',None)
            local.update(merged)
        remove.update(groups+effects+(motions if layers else []))
    return [c for i,c in enumerate(result) if i not in remove]
