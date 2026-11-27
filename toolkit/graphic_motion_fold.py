"""Exact, deliberately bounded clip-Motion to graphic-layer composition."""
import copy
import math


class MotionFoldError(ValueError):
    pass


DEFAULTS={'position':[.5,.5],'anchorPoint':[.5,.5],'scale':100,
          'scaleWidth':100,'uniformScale':True,'rotation':0}


def fold_graphic_motion(calls,canvas_size,source_size):
    result=copy.deepcopy(calls)
    starts=[i for i,c in enumerate(result) if c.get('tool') in
            ('insert_graphic_clip','create_graphic_clip','create_clip_from_project_item')]
    if not starts or starts[0]!=0:starts.insert(0,0)
    starts.append(len(result))
    remove=[]
    for start,end in zip(starts,starts[1:]):
        layers=[i for i in range(start,end) if result[i].get('tool') in
                ('add_graphic_text_layer','add_graphic_shape_layer')]
        motions=[i for i in range(start,end) if result[i].get('tool')=='set_clip_motion']
        if not layers or not motions:continue
        if len(motions)!=1:raise MotionFoldError('multiple clip Motion setters require execution-order composition')
        motion=result[motions[0]]['args']
        binding=lambda a:a.get('clipAlias',a.get('clipId'))
        if any(binding(result[i]['args'])!=binding(motion) for i in layers):
            raise MotionFoldError('graphic layers and Motion have different clip bindings')
        allowed=set(DEFAULTS)|{'clipAlias','clipId','componentAlias','componentId','antiFlicker',
                              'cropLeft','cropTop','cropRight','cropBottom'}
        if set(motion)-allowed:raise MotionFoldError('unhandled clip Motion fields')
        if any(motion.get(k,0)!=0 for k in ('antiFlicker','cropLeft','cropTop','cropRight','cropBottom')):
            raise MotionFoldError('clip crop/anti-flicker cannot be represented by layer geometry')
        if source_size is None or list(source_size)!=list(canvas_size):
            raise MotionFoldError('graphic Motion folding requires verified source canvas equal to target canvas')
        values={k:motion.get(k,v) for k,v in DEFAULTS.items()}
        identity=all(values[k]==v for k,v in DEFAULTS.items())
        if not identity:
            if any(result[i].get('tool')=='set_graphic_group_transform' or
                   str(result[i].get('tool','')).startswith('apply_') or
                   result[i].get('tool')=='set_clip_effect' for i in range(start,end)):
                raise MotionFoldError('nonidentity Motion with clip effects/group transform requires operation-order validation')
            # Static affine composition, plus an animated outer translation.
            if any(isinstance(values[k],dict) for k in ('scale','scaleWidth','uniformScale','rotation','anchorPoint')):
                raise MotionFoldError('animated outer scale/rotation/anchor requires curve composition or baking')
            if not isinstance(values['uniformScale'],bool):raise MotionFoldError('invalid uniformScale')
            sx=values['scale'] if values['uniformScale'] else values['scaleWidth']
            sy=values['scale']
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in (sx,sy,values['rotation'])):
                raise MotionFoldError('nonfinite Motion geometry')
            if sx<0 or sy<0:raise MotionFoldError('negative scale/reflection requires explicit representation')
            cw,ch=canvas_size
            angle=math.radians(values['rotation']);cs,sn=math.cos(angle),math.sin(angle)
            for i in layers:
                args=result[i]['args']
                layer=args if result[i]['tool']=='add_graphic_text_layer' else args.get('shapeSpec')
                if not isinstance(layer,dict):raise MotionFoldError('shapeSpec is missing')
                pos=layer.get('position',[.5,.5]);rotation=layer.get('rotation',0)
                if any(isinstance(layer.get(k),dict) for k in ('position','anchorPoint','rotation','scale','horizontalScale','uniformScale')):
                    raise MotionFoldError('nonidentity outer Motion with animated layer requires curve composition')
                if abs(sx-sy)>1e-9 and abs(math.sin(math.radians(rotation)))>1e-9:
                    raise MotionFoldError('nonuniform outer scale with layer rotation may produce shear')
                anchor=values['anchorPoint']
                dx=(pos[0]-anchor[0])*cw*sx/100
                dy=(pos[1]-anchor[1])*ch*sy/100
                offset=[(cs*dx-sn*dy)/cw,(sn*dx+cs*dy)/ch]
                outer=values['position']
                if isinstance(outer,dict):
                    times,points=outer.get('timeSeconds'),outer.get('values')
                    if not isinstance(times,list) or not isinstance(points,list) or not points or len(times)!=len(points):
                        raise MotionFoldError('invalid outer position curve')
                    position=copy.deepcopy(outer)
                    position['values']=[[p[0]+offset[0],p[1]+offset[1]] for p in points]
                else:position=[outer[0]+offset[0],outer[1]+offset[1]]
                uniform=layer.get('uniformScale',True)
                if not isinstance(uniform,bool):raise MotionFoldError('invalid layer uniformScale')
                ly=layer.get('scale',100)
                lx=ly if uniform else layer.get('horizontalScale',100)
                layer.update(position=position,rotation=rotation+values['rotation'],
                             scale=ly*sy/100,horizontalScale=lx*sx/100,
                             uniformScale=abs(lx*sx-ly*sy)<1e-9)
        remove.append(motions[0])
    return [c for i,c in enumerate(result) if i not in remove]
