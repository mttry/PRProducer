import unittest
import math
import json
import tempfile
from pathlib import Path
from stream_array import array_items
from text_metrics import native_style, css_style, compare, pair_score, FIELDS, scalar

class TextTests(unittest.TestCase):
    def item(self, text='Hello', **kw):
        return dict(content=text, style=dict(font='worksans', font_size=.1, color=[1., 1., 1.], bold=False, italic=False, tracking=0., alignment='left'), **kw)

    def test_perfect(self):
        self.assertEqual(compare([self.item()], [self.item()])['score'], 1.)

    def test_ids_not_text_identity(self):
        self.assertEqual(compare([self.item(source='old-id')], [self.item(source='new-id')])['score'], 1.)

    def test_missing_and_extra(self):
        self.assertEqual(compare([self.item()], [])['score'], 0.)
        self.assertEqual(compare([], [self.item()])['score'], 0.)

    def test_no_text(self):
        r = compare([], []); self.assertTrue(r['not_applicable']); self.assertIsNone(r['score'])

    def test_missing_style_unknown_not_zero(self):
        a = self.item(); b = self.item(); b['style']['font'] = None
        r = compare([a], [b]); self.assertIsNone(r['score']); self.assertEqual(r['content'], 1.)

    def test_unknown_reference_does_not_make_false_extra(self):
        r = compare([dict(content=None, style={})], [self.item()])
        self.assertIsNone(r['score']); self.assertEqual(r['extra'], [])

    def test_wrapper_and_mixed_runs(self):
        self.assertEqual(scalar({'value': 12, 'runs': [{'value': 12}]}), 12)
        self.assertIsNone(scalar({'value': 12, 'runs': [{'value': 12}, {'value': 20}]}))

    def test_cross_engine_units(self):
        a = native_style({'alignment': 'center', 'style': {'font_name': {'value': 'WorkSans-Regular', 'runs': [{'value': 'WorkSans-Regular'}]}, 'font_size': {'value': 100}, 'tracking': {'value': 20}, 'fill_color': {'value': 0xFFFFFF}}}, 1000)
        b = css_style(dict(actual_fonts=[dict(postScriptName='WorkSans-Regular', glyphCount=5)], font_size=50, font_weight='400', font_style='normal', letter_spacing='1px', text_align='center', color=[1.,1.,1.,1.]), 500)
        self.assertEqual(a, b)

    def test_declared_font_does_not_override_actual_css_fallback(self):
        s = css_style(dict(font_family='Desired', actual_fonts=[dict(postScriptName='Fallback-Regular')], font_size=20, font_weight='400', font_style='normal', letter_spacing='normal', text_align='left', color=[0,0,0,1]), 1000)
        self.assertEqual(s['font'], 'fallback')

    def test_content_weight(self):
        a = self.item(''); b = self.item('Something')
        self.assertAlmostEqual(pair_score(a, b)['score'], .3)

    def test_color_uses_existing_color_distance_not_generic_vector(self):
        a=self.item();b=self.item();b['style']['color']=[.98,1.,1.]
        score=pair_score(a,b)
        self.assertAlmostEqual(score['fields']['color'],math.exp(-1.))

    def test_source_binding_allows_wrong_text_to_be_scored(self):
        r = compare([self.item('ABC', source='a')], [self.item('XYZ', source='a')])
        self.assertAlmostEqual(r['score'], .3)

    def test_duplicate_order_invariance(self):
        a = self.item(start=0., end=1.); b = self.item(start=2., end=3.)
        self.assertEqual(compare([a,b], [b,a])['score'], 1.)

    def test_stream_json_chunks_and_nested_field_names(self):
        data = {'header': {'frames': [99]}, 'canvas': [1920, 1080], 'nodes': [{'text': '汉字"[]\\'}], 'frames': [{'id': i, 'v': 12345, 'tiny': 1.23456789e-120, 'text': '字'} for i in range(4)]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'x.json'; p.write_text(json.dumps(data, ensure_ascii=False))
            for size in [1, 7, 64, 65536]:
                for key in ['canvas', 'nodes', 'frames']:
                    self.assertEqual(list(array_items(p, key, size)), data[key])

    def test_retained_given_title_is_not_missing_native_text(self):
        from text_worker import native_objects
        seq={'frame_size':{'height':1080},'video_tracks':[{'index':0,'clips':[{'node_id':'runtime','project_item':{'node_id':'given'},'start':{'seconds':0},'end':{'seconds':5}}]}]}
        ref=self.item('Given title',source='project-item:given',layer=0)
        catalog={'items':{'given':{'identity':'sha256:given'}},'text_aliases':{}}
        pred=native_objects(seq,catalog=catalog,reference_titles=[ref])
        r=compare([ref],pred)
        self.assertEqual(r['content'],1.)
        self.assertIsNone(r['score']);self.assertEqual(r['missing'],[])

    def test_shared_placeholder_is_not_multiple_invented_titles(self):
        from text_worker import native_objects
        refs=[self.item('TITLE',source='project-item:a',layer=0),self.item('SUBTITLE',source='project-item:b',layer=0)]
        seq={'frame_size':{'height':1080},'video_tracks':[{'index':0,'clips':[{'node_id':s,'project_item':{'node_id':s},'start':{'seconds':0},'end':{'seconds':5}} for s in ['background','a','b']]}]}
        catalog={'items':{s:{'identity':'sha256:placeholder'} for s in ['background','a','b']},'text_aliases':{'TITLE':'sha256:placeholder','SUBTITLE':'sha256:placeholder'}}
        pred=native_objects(seq,catalog=catalog,reference_titles=refs)
        self.assertEqual(len(pred),2)
        self.assertTrue(all(x['content'] is None for x in pred))
        r=compare(refs,pred)
        self.assertIsNone(r['score']);self.assertEqual(r['missing'],[]);self.assertEqual(r['extra'],[])

if __name__ == '__main__':
    unittest.main()
