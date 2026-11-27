"""Complete-source dynamic mattes: uniform acceleration, no temporal crop or freeze."""
from prp_config import alias_path
from pathlib import Path
from fractions import Fraction
import hashlib,json,math,subprocess,copy,shutil

VERSION='full-source-uniform-v1-20261110'
TIMESTAMP_GRID='1/90000'
TIMESTAMP_GRID_TAG='settb-90000-v1'


def uniform_parameters(start,end,overlap=.6,min_reveal=.35):
    if (not all(isinstance(v,(float,int)) and math.isfinite(v) for v in [start,end,overlap])
            or start<0 or end<=start or overlap<=0):raise ValueError('Invalid complete-source reveal timing')
    speed=max(1.0,end/overlap)
    if (end-start)/speed<min_reveal-1e-4:
        raise ValueError('Complete-source reveal has too much initial hold or too little motion for the handoff')
    return {'speed_factor':speed,'reveal_start_seconds':start/speed,
            'reveal_end_seconds':end/speed,'crop_seconds':0,'policy':VERSION}


def timestamp_filter(speed):
    return f'settb={TIMESTAMP_GRID},setpts=(PTS-STARTPTS)/{speed:.12f}'


def retimed_rate(stream,speed):
    for key in ['avg_frame_rate','r_frame_rate']:
        try:
            fps=Fraction(stream.get(key,'0/1'))
            if fps>0:return (fps*Fraction(str(speed))).limit_denominator(10000)
        except (ValueError,ZeroDivisionError):pass
    raise ValueError('Complete-source frame rate unavailable')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,avg_frame_rate,r_frame_rate,width,height:format=duration',
        '-of','json',str(path)],timeout=180))


def full_source_path(item,report,value):
    selected=report.get('selected_index')
    row=next((r for r in report.get('candidates',[]) if r.get('candidate_index')==selected),{})
    candidate=item['_fulfillment']['result']
    options=[row.get('path'),candidate.get('path'),candidate.get('source_path')]
    for option in options:
        if not option:continue
        p=Path(option)
        if not p.exists():
            p=alias_path(p)
        if p.is_file():return p
    # A previously clipped prepared file must never be silently treated as complete.
    if value.get('full_source_policy')==VERSION and value.get('complete_source_path'):
        p=Path(value['complete_source_path'])
        if p.is_file():return p
    raise FileNotFoundError('Complete selected mask source unavailable; do not reuse a cropped derivative')


def _prepare_once(item,value,work,report,overlap=.6):
    from asset_library.alpha_validation import require_effect_compositing
    work=Path(work);directory=work/'full_source_uniform';directory.mkdir(parents=True,exist_ok=True)
    source=full_source_path(item,report,value)
    candidate=item['_fulfillment']['result'];decision=candidate.get('compositing_decision') or {}
    original=require_effect_compositing(source,'video',directory/'source_validation',decision,mask=True)
    motion=original['matte_motion']
    if motion.get('static'):raise ValueError('Static source is not a dynamic reveal')
    start,end=motion.get('reveal_start_seconds'),motion.get('reveal_end_seconds')
    params=uniform_parameters(start,end,overlap)
    invert=not motion.get('persists_after_end')
    if invert and not motion.get('normalizable'):raise ValueError('Complete mask does not finish fully revealed')
    before=probe(source);speed=params['speed_factor'];channel=original['compositing'].get('matte_channel')
    stream=before['streams'][0];corrections=[]
    # Alpha normalization can move the completeness crossing by one frame. Measure
    # every encoded result and, at most twice, accelerate the original full source.
    for attempt in range(3):
        params.update(speed_factor=speed,reveal_start_seconds=start/speed,reveal_end_seconds=end/speed)
        identity=hashlib.sha256((str(source)+str(speed)+str(invert)+VERSION+TIMESTAMP_GRID_TAG).encode()).hexdigest()[:20]
        target=directory/(identity+'.mov');receipt_path=directory/(identity+'.json')
        rate=retimed_rate(stream,speed)
        if not target.exists() or not receipt_path.exists():
            filters=[]
            if invert:filters.append('negate=negate_alpha=1' if channel=='alpha' else 'negate')
            filters.append(timestamp_filter(speed))
            tmp=target.with_suffix('.partial.mov')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-threads','2','-i',str(source),
                '-map','0:v:0','-map_metadata','-1','-write_tmcd','0','-an','-vf',','.join(filters),
                '-r',f'{rate.numerator}/{rate.denominator}','-vsync','0','-enc_time_base','1/90000',
                '-c:v','qtrle','-pix_fmt','argb','-threads','2',str(tmp)],check=True,timeout=900)
            after=probe(tmp)
            count=int(stream['nb_read_frames']);out_count=int(after['streams'][0]['nb_read_frames'])
            if count!=out_count:raise ValueError(f'Mask source frames lost: {count} -> {out_count}')
            tmp.replace(target)
            receipt={'policy':VERSION,'source':str(source),'source_sha256':sha(source),'output':str(target),
                     'output_sha256':sha(target),'source_frames':count,'output_frames':out_count,
                     'source_probe':before,'output_probe':after,**params,'polarity_normalized':invert,
                     'timestamp_grid':TIMESTAMP_GRID,'timestamp_grid_tag':TIMESTAMP_GRID_TAG,
                     'scope':'All decoded source frames retained; only uniform timestamps and existing matte polarity normalization; no trim/select/crop/freeze.'}
            receipt_path.write_text(json.dumps(receipt,indent=2))
        receipt=json.loads(receipt_path.read_text())
        if receipt['source_sha256']!=sha(source) or receipt['output_sha256']!=sha(target):
            raise ValueError('Full-source mask cache identity changed')
        if receipt['source_frames']!=int(stream['nb_read_frames']) or receipt['output_frames']!=receipt['source_frames']:
            raise ValueError('Full-source mask cache frame count changed')
        validation=require_effect_compositing(target,'video',directory/'output_validation',decision,mask=True)
        measured=validation['matte_motion']
        measured_start,measured_end=measured.get('reveal_start_seconds'),measured.get('reveal_end_seconds')
        if (not measured.get('persists_after_end') or not all(isinstance(v,(int,float)) and math.isfinite(v)
                for v in (measured_start,measured_end)) or measured_start<0 or measured_end<=measured_start):
            raise ValueError('Complete mask fails measured end-of-reveal handoff')
        measured_duration=measured_end-measured_start
        if measured_duration<.35-1e-4:raise ValueError('Complete mask reveal is shorter than0.35seconds')
        receipt.update(measured_motion=measured,uniform_speed_attempt=attempt+1,uniform_speed_corrections=corrections)
        receipt_path.write_text(json.dumps(receipt,indent=2))
        if measured_end<=overlap+1e-4:break
        if attempt==2:raise ValueError('Complete mask fails measured end-of-reveal handoff after 3 uniform-speed attempts')
        # One tenth of the current output frame interval avoids rounding onto H.
        ratio=(measured_end+.1/float(rate))/overlap
        if measured_duration/ratio<.35-1e-4:
            raise ValueError('Complete mask reveal is shorter than0.35seconds after measured uniform-speed correction')
        corrections.append({'previous_speed_factor':speed,'measured_motion':copy.deepcopy(measured),
                            'next_speed_factor':speed*ratio,'frame_margin_seconds':.1/float(rate)})
        speed*=ratio
    decision.update({k:v for k,v in validation['compositing'].items() if k.startswith('matte_')})
    candidate['compositing_decision']=decision;item['_fulfillment']['alpha_validation']=validation
    result=dict(value,path=str(target),duration_seconds=float(receipt['output_probe']['format']['duration']),
        complete_source_path=str(source),full_source_policy=VERSION,retime_speed_factor=speed,
        retimed_from_seconds=float(before['format']['duration']),reveal_end_rel=measured['reveal_end_seconds'],
        crop_seconds=0,source_frame_count=receipt['source_frames'],output_frame_count=receipt['output_frames'],
        full_source_receipt=str(receipt_path))
    result['caption']=(candidate.get('caption') or value.get('caption') or '')+f' Complete-source dynamic matte, uniform {speed:.6f}x speed; no temporal crop; reveal completes by {overlap:.3f}s.'
    (work/'mask_timing.json').write_text(json.dumps({**report,'mode':'uniform_full_source','policy':VERSION,
        'H':overlap,'prepared_path':str(target),'speed_factor':speed,'crop_seconds':0,
        'duration_seconds':result['duration_seconds'],'reveal_end_rel':measured['reveal_end_seconds'],
        'source_frames':receipt['source_frames'],'output_frames':receipt['output_frames'],
        'full_source_receipt':str(receipt_path),'R4_pass':True,'prepared_motion':measured},indent=2))
    return result


def prepare(item,value,work,report,overlap=.6):
    """A legacy too-long initial hold must be reselected, never time-cropped or waved through."""
    from prproducer.creative_mask_timing import choose_candidate
    if report.get('override_result'):
        proof=report.get('selection_receipt')
        if not proof or not Path(proof).is_file():raise ValueError('Additional source selection requires a durable model-review receipt')
        item['_fulfillment']['result']=copy.deepcopy(report['override_result'])
    work=Path(work);current=copy.deepcopy(report);attempted=set();history=[]
    while True:
        index=current.get('selected_index');attempted.add(index)
        try:
            result=_prepare_once(item,value,work,current,overlap)
            if history:
                path=work/'full_source_reselection.json';path.write_text(json.dumps({'history':history,'selected_index':index,
                    'policy':VERSION,'selection':'Highest native model-reviewed acceptable feasible complete source; no temporal crop'},indent=2))
                result['full_source_reselection']=str(path)
            return result
        except ValueError as exc:
            message=str(exc)
            eligible_error=any(t in message for t in ['too much initial hold','too little motion','Static source','does not finish fully revealed','Mask requires usable source alpha'])
            if not eligible_error:raise
            history.append({'candidate_index':index,'reason':message})
            directory=work/'full_source_uniform/source_validation'
            archive=work/'full_source_selection_history'/f'attempt_{len(history)}'
            if directory.exists() and not archive.exists():archive.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(directory,archive)
            choices=[r for r in report.get('candidates',[]) if r.get('candidate_index') not in attempted]
            next_report=choose_candidate(choices)
            selected=next_report.get('selected_index')
            if selected is None:raise ValueError('No reviewed complete source satisfies handoff; additional retrieval required: '+message)
            row=next(r for r in choices if r['candidate_index']==selected)
            current={**current,**next_report,'candidates':report['candidates'],'previous_selected_index':index}
            item['_fulfillment']['result']={'path':row['path'],'source_path':row['path'],
                'caption':'Model-reviewed dynamic matte from the same native transition query; complete source retained.',
                'review_candidate_index':selected,'review_overall_score':row.get('overall_score'),'compositing_decision':{}}
