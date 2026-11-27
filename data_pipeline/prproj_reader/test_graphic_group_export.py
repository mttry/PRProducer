import copy
import sys
import unittest
from collections import Counter
from pathlib import Path

from json_to_tool_calls import build_project_item_graphic_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training'))
from atomic_tool_call_converter import convert_create_graphic_clip


def group():
    return {'index': 2, 'match_name': 'AE.ADBE Graphic Group',
            'display_name': 'Vector Motion', 'properties': [
                {'index': 0, 'display_name': 'Position', 'value': [.5, .5],
                 'keyframes': [
                     {'time': {'seconds': 3602.5}, 'value': [.99, .2],
                      'curve': {'interpolation': 5, 'out_influence': .33}},
                     {'time': {'seconds': 3603.5}, 'value': [.75, .2],
                      'curve': {'interpolation': 5, 'in_influence': .76}},
                 ]},
            ]}


class GraphicGroupExportTest(unittest.TestCase):
    def setUp(self):
        self.item = {'name': 'Text', 'generated_components': [
            {'index': 0, 'match_name': 'AE.ADBE Text', 'properties': []}]}
        self.clip = {'in_point': {'seconds': 3600}, 'components': [group()]}

    def test_recovers_clip_group_and_rebases_animation(self):
        original = copy.deepcopy(self.clip)
        spec = build_project_item_graphic_spec(self.item, Counter(), self.clip, curve_encoding='raw')
        prop = spec['vectorMotion']['properties'][0]
        self.assertEqual([k['timeSeconds'] for k in prop['keyframes']], [2.5, 3.5])
        self.assertEqual(prop['keyframes'][0]['value'], [.99, .2])
        self.assertEqual(prop['keyframes'][0]['curve']['interpolation'], 5)
        self.assertEqual(len(spec['authoringComponents']), 2)
        self.assertEqual(self.clip, original)
        calls = convert_create_graphic_clip({'tool': 'create_graphic_clip',
                    'args': {'clipAlias': 'clip:1', 'graphicSpec': spec}})
        call = next(c for c in calls if c['tool'] == 'set_graphic_group_transform')
        self.assertEqual(len(call['args']['keyframesByProperty']['position']), 2)

    def test_existing_item_group_is_not_replaced_or_duplicated(self):
        self.item['generated_components'].append(group())
        spec = build_project_item_graphic_spec(self.item, Counter(), self.clip)
        self.assertEqual(len(spec['authoringComponents']), 2)
        self.assertEqual(spec['vectorMotion']['properties'][0]['keyframes'][0]['timeSeconds'], 3602.5)

    def test_no_group_does_not_invent_one(self):
        self.clip['components'] = []
        spec = build_project_item_graphic_spec(self.item, Counter(), self.clip)
        self.assertNotIn('vectorMotion', spec)


if __name__ == '__main__':
    unittest.main()
