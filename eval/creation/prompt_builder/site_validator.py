"""Validate the website's 1–9 evidence contract; no inherited 100-point realism floor."""
METRICS=('timing','transition','layout','visual_richness','visual_realism')

def validate(data,sample):
    facts=data['facts'];groups={'scenes','elements','layouts','transitions','realism'}
    if set(facts)!=groups:raise ValueError('Wrong fact groups')
    ids={};by={g:set() for g in groups}
    for group,rows in facts.items():
        for row in rows:
            if not row.get('id') or row['id'] in ids:raise ValueError('Duplicate/empty fact ID')
            ids[row['id']]=row;by[group].add(row['id'])
            frames=list(row.get('evidence_frames',row.get('visible_frames',[])))
            frames += [row[k] for k in ['first_frame','last_frame','before_frame','after_frame'] if k in row]
            if any(type(f) is not int or not 1<=f<=36 for f in frames):raise ValueError('Invalid frame reference')
    if not all(facts[g] for g in ['scenes','elements','layouts']):raise ValueError('Incomplete scene facts')
    if {r['check_type'] for r in facts['realism']}!={'anatomy_geometry','physical_interaction','lighting_material','temporal_consistency','fake_appearance'}:raise ValueError('Missing realism observations')
    if set(data['scores'])!=set(METRICS):raise ValueError('Website requires exactly five dimensions')
    allowed={'timing':by['scenes']|by['elements'],'layout':by['layouts'],
             'transition':by['transitions'] or by['scenes'],
             'visual_richness':by['elements']|by['layouts']|by['scenes'],'visual_realism':by['realism']}
    for metric in METRICS:
        score=data['scores'][metric]
        if type(score['score']) is not int or not 1<=score['score']<=9:raise ValueError('Website score must be integer1..9')
        evidence=score['evidence_ids']
        if not evidence or any(i not in ids for i in evidence) or not any(i in allowed[metric] for i in evidence):raise ValueError('Missing/invalid score evidence')
    return True
