"""Read legacy rollout effect placeholders without changing predicted parameters."""
# Index order is Premiere's component property order, not JSON argument order.
EFFECTS = {
 'apply_linear_wipe_effect': ('AE.ADBE Linear Wipe', ('transitionCompletion','wipeAngle','feather')),
 'apply_fast_blur_effect': ('AE.ADBE Fast Blur', ('blurriness','blurDimensions')),
 'apply_gaussian_blur_effect': ('AE.ADBE Gaussian Blur 2', ('blurriness','blurDimensions')),
 'apply_color_balance_effect': ('PR.ADBE Color Balance', ('red','green','blue')),
 'apply_color_replace_effect': ('PR.ADBE Color Replace', ('similarity','solidColors','targetColor','replaceColor')),
 'apply_corner_pin_effect': ('AE.ADBE Corner Pin', ('upperLeft','upperRight','lowerLeft','lowerRight')),
 'apply_posterize_time_effect': ('AE.ADBE Posterize Time', ('frameRate',)),
 'apply_procamp_effect': ('AE.ADBE ProcAmp', ('brightness','contrast','hue','saturation','layout','splitPercent')),
 'apply_offset_effect': ('AE.ADBE Offset', ('shiftCenterTo','blendWithOriginal')),
 'apply_motion_blur_effect': ('AE.ADBE Motion Blur', ('direction','blurLength')),
 'apply_wave_warp_effect': ('AE.ADBE Wave Warp', ('waveType','waveHeight','waveWidth','direction','waveSpeed','pinning','phase','antiAlias')),
 'apply_turbulent_displace_effect': ('AE.ADBE Turbulent Displace', ('displacement','amount','size','offsetTurbulence','complexity','evolution','cycleRevolutions','randomSeed','pinning','antialiasingQuality')),
 'apply_invert_effect': ('AE.ADBE Invert', ('channel','blendWithOriginal')),
 'apply_noise_effect': ('AE.ADBE Noise', ('noiseAmount','noiseType','clipping')),
 'apply_basic_3d_effect': ('AE.ADBE Basic 3D', ('swivel','tilt','distanceToImage','specularHighlight','preview')),
 'apply_bevel_alpha_effect': ('AE.ADBE Bevel Alpha', ('edgeThickness','lightAngle','lightIntensity','lightColor')),
 'apply_roughen_edges_effect': ('AE.ADBE Roughen Edges', ('edgeType','border','edgeSharpness','fractalInfluence','scale','stretchWidthOrHeight','offsetTurbulence','complexity','evolution','cycleRevolutions','randomSeed','edgeColor')),
 'apply_brightness_contrast_effect': ('AE.ADBE Brightness & Contrast 2', ('brightness','contrast')),
 'apply_mirror_effect': ('AE.ADBE Mirror', ('reflectionCenter','reflectionAngle')),
 'apply_ultra_key_effect': ('AE.ADBE Ultra Key', ('keyColor','setting','transparency','pedestal','tolerance','choke','soften','spillSuppression','spillRange','colorRange')),
 # These are emitted by older online rollouts as placeholders, but are real
 # renderer components and must be restored before graph construction.
}

def normalize_legacy_effects(value):
    """Normalize only known placeholders in the renderer's private loaded state."""
    count = 0
    if isinstance(value, list):
        return sum(normalize_legacy_effects(v) for v in value)
    if not isinstance(value, dict):
        return 0
    name = value.get('match_name', '')
    legacy = str(name).removeprefix('ONLINE.UNSUPPORTED.')
    if name.startswith('ONLINE.UNSUPPORTED.') and legacy in EFFECTS:
        value['match_name'] = EFFECTS[legacy][0]
        value['legacy_match_name'] = name
        count += 1
    # Current typed-state writers also assign indexes in argument insertion
    # order. Recognized camelCase fields must retain their canonical index.
    for canonical, fields in EFFECTS.values():
        if value.get('match_name') == canonical:
            for prop in value.get('properties') or []:
                if prop.get('display_name') in fields:
                    prop['index'] = fields.index(prop['display_name'])
            break
    if value.get('match_name') == 'AE.ADBE Roughen Edges':
        names = (
            ('Edge Type', '边缘类型'), ('Border', '边框'),
            ('Edge Sharpness', '边缘锐度'), ('Fractal Influence', '不规则影响'),
            ('Scale', '比例'), ('Stretch Width or Height', '伸缩宽度或高度'),
            ('Offset (Turbulence)', '偏移（湍流）'), ('Complexity', '复杂度'),
            ('Evolution', '演化'), ('Cycle (Revolutions)', '循环（旋转次数）'),
            ('Random Seed', '随机植入'), ('Edge Color', '边缘颜色'),
        )
        for prop in value.get('properties') or []:
            for index, aliases in enumerate(names):
                if prop.get('display_name') in aliases:
                    prop['index'] = index
                    break
    # Generic Echo targets retain native UI labels. Normalize only the
    # renderer's private state, never the recorded prediction or GT target.
    if value.get('match_name') == 'AE.ADBE Echo':
        names = (
            ('echoTime', 'Echo Time (seconds)', 'Echo Time', '残影时间（秒）'),
            ('numberOfEchoes', 'Number Of Echoes', 'Number of Echoes', '残影数量'),
            ('startingIntensity', 'Starting Intensity', '起始强度'),
            ('decay', 'Decay', '衰减'),
            ('echoOperator', 'Echo Operator', '残影运算符'),
        )
        for prop in value.get('properties') or []:
            for index, aliases in enumerate(names):
                if prop.get('display_name') in aliases:
                    prop['index'] = index
                    break
    for child in list(value.values()):
        count += normalize_legacy_effects(child)
    return count
