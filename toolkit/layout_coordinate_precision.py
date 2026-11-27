"""Four-decimal coordinate values, without rounding curve clocks or metadata."""
import math


def rounded_coordinates(value):
    if isinstance(value,dict):
        return {k:rounded_coordinates(v) if k in ('values','value') else v for k,v in value.items()}
    if isinstance(value,list):return [rounded_coordinates(v) for v in value]
    if type(value) in (int,float) and math.isfinite(value):return round(value,4)
    return value


def round_layout_coordinates(value):
    changed=0
    if isinstance(value,dict):
        for key in list(value):
            if key in ('position','anchorPoint'):
                new=rounded_coordinates(value[key])
                if new!=value[key]:value[key]=new;changed+=1
            elif key!='_component':changed+=round_layout_coordinates(value[key])
    elif isinstance(value,list):
        for item in value:changed+=round_layout_coordinates(item)
    return changed


def round_converted_receipts(value):
    if isinstance(value,dict):
        for k,v in value.items():
            if k in ('convertedToolCalls','convertedTextArgs'):round_layout_coordinates(v)
            elif k not in ('originalToolCalls','originalTextArgs','unroundedToolCalls'):
                round_converted_receipts(v)
    elif isinstance(value,list):
        for v in value:round_converted_receipts(v)
