"""Static, closed Mask2 Bezier paths. Never replace absent paths with a shape."""
import hashlib
import json
import math

from PIL import Image, ImageDraw, ImageFilter, ImageOps


def apply_static_mask2(renderer, current, clip, masks, filters, prefix, location,
                       width, height, argv, duration, decode):
    def unsupported(message):
        renderer.warn('opacity_mask2_unsupported', message, location)
        return current

    if len(masks) != 1 or argv is None or duration is None:
        return unsupported('Mask2 requires one static mask and a render input context.')
    mask = masks[0]
    props = renderer._flatten_mask_properties(mask.get('properties'))
    paths = [p for p in props if decode(p.get('value')) is not None]
    if len(paths) != 1:
        return unsupported('Mask2 has no uniquely decodable closed Bezier path.')
    path = paths[0]
    if path.get('keyframes'):
        return unsupported('Animated Mask2 paths are not implemented.')
    vertices = decode(path['value'])
    controls = {int(p['index']): p.get('value') for p in mask.get('internal_properties') or []
                if 'index' in p}
    if controls.get(10, False) or controls.get(21, 0) or controls.get(24, 0):
        return unsupported('Mask2 transform, expansion or non-add mode is not implemented.')
    feather = float(controls.get(19, 0))
    opacity = float(controls.get(20, 100))
    if not math.isfinite(feather) or not math.isfinite(opacity):
        return unsupported('Mask2 feather/opacity is non-finite.')
    width, height = int(width), int(height)
    # Sample all actual cubic handles. Four vertices do not imply an ellipse:
    # case 212741 has four vertices forming a heart with a concave notch.
    samples = []
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)]
        points = (a['anchor'], a['out'], b['in'], b['anchor'])
        extent = sum(math.hypot((q[0]-p[0])*width, (q[1]-p[1])*height)
                     for p, q in zip(points, points[1:]))
        steps = max(8, min(4096, math.ceil(extent / 2)))
        for j in range(steps):
            t = j / steps
            w = ((1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t*t, t**3)
            samples.append(tuple(sum(weight*p[axis] for weight,p in zip(w,points))
                                 * size * 2 for axis,size in enumerate((width,height))))
    raster = Image.new('L', (width*2, height*2), 0)
    ImageDraw.Draw(raster).polygon(samples, fill=255)
    raster = raster.resize((width,height), Image.Resampling.LANCZOS)
    inverted = next((p.get('value',False) for p in mask.get('internal_properties') or []
                     if p.get('display_name') in {'Inverted','反向','反转'}),False)
    if inverted:
        raster = ImageOps.invert(raster)
    frame = clip.get('frame_size') or {}
    scale = math.sqrt(width/max(1,float(frame.get('width') or width))
                      * height/max(1,float(frame.get('height') or height)))
    if feather > 0:
        raster = raster.filter(ImageFilter.GaussianBlur(feather * scale / 2))
    gain = max(0, min(100, opacity))/100
    if gain != 1:
        raster = raster.point([round(v*gain) for v in range(256)])
    identity = hashlib.sha256(json.dumps([mask,width,height,frame],sort_keys=True).encode()).hexdigest()[:20]
    asset = renderer.output_dir / f'mask2_{identity}.png'
    raster.save(asset)
    index = renderer.add_input(argv, asset, duration, 0, True)
    rgb, alpha, plane, combined, output = [f'{prefix}_mask2_{s}' for s in ('rgb','alpha','plane','combined','out')]
    filters.extend([
        f'[{current}]split=2[{rgb}][{alpha}]',
        f'[{alpha}]alphaextract[{alpha}_gray]',
        f'[{index}:v]format=gray[{plane}]',
        f'[{alpha}_gray][{plane}]blend=all_mode=multiply[{combined}]',
        f'[{rgb}][{combined}]alphamerge[{output}]',
    ])
    renderer.record_effect(mask, location+'/AE.ADBE Opacity/AE.ADBE AEMask2',
                           'approximate', adapter='static_bezier_opacity_mask2',
                           vertex_count=len(vertices), feather=feather, opacity=opacity, inverted=bool(inverted),
                           mask_image=str(asset))
    return output
