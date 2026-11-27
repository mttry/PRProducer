import unittest
import tempfile
from pathlib import Path
from adapters import native_objects, HtmlTiming, html_interval, source_interval, skill_objects, load_html, digest, make_catalog


class AdaptersTest(unittest.TestCase):
    def test_native_uses_declared_clocks_even_when_opacity_zero(self):
        seq = {'video_tracks': [{'index': 0, 'clips': [dict(node_id='clip', start={'seconds': 2}, end={'seconds': 7},
               in_point={'seconds': 10}, out_point={'seconds': 15}, project_item={'node_id': 'item'}, components=[])]}]}
        cat = {'items': {'item': {'identity': 'a', 'kind': 'dynamic'}}, 'text_aliases': {}}
        item = native_objects(seq, cat)[0]
        self.assertEqual([item[k] for k in ['start', 'end', 'source_in', 'source_out']], [2, 7, 10, 15])

    def test_html_declared_times_add_nested_composition_offset(self):
        parser = HtmlTiming()
        parser.feed('<div data-composition-id="root" data-duration="20"><div data-composition-id="child" data-start="4" data-duration="10"><video id="v" data-start="2" data-duration="5" data-media-start="10"></video></div></div>')
        node = parser.by_id['v'][0]
        self.assertEqual(html_interval(node), (6., 11.))
        self.assertEqual(source_interval(node, (6., 11.)), (10., 15.))

    def test_hidden_opacity_does_not_shorten_html_window(self):
        p = HtmlTiming(); p.feed('<div data-composition-id="r" data-duration="10"><img id="x" style="opacity:0" data-start="2" data-duration="5"></div>')
        self.assertEqual(html_interval(p.by_id['x'][0]), (2., 7.))

    def test_trim_and_rate_have_original_source_interval(self):
        p = HtmlTiming();p.feed('<video id="v" data-start="2" data-duration="5" data-media-start="10" data-playback-rate="2"></video>')
        self.assertEqual(source_interval(p.by_id['v'][0], (2., 7.)), (10., 20.))

    def test_parent_window_is_inherited_without_guessing_from_fade(self):
        p = HtmlTiming();p.feed('<div data-composition-id="r" data-duration="20"><section data-start="5" data-duration="4"><span id="x">HELLO</span></section></div>')
        self.assertEqual(html_interval(p.by_id['x'][0]), (5., 9.))

    def test_variable_or_loop_clock_is_not_faked_as_simple_source_range(self):
        p = HtmlTiming();p.feed('<video id="v" loop data-duration="10" data-automation="rate"></video>')
        self.assertEqual(source_interval(p.by_id['v'][0], (0., 10.)), (None, None))

    def test_missing_native_out_is_not_repaired_from_duration(self):
        seq = {'video_tracks': [{'clips': [dict(start=0, end=5, in_point=1, duration=5, project_item={'node_id': 'i'})]}]}
        cat = {'items': {'i': {'identity': 'a', 'kind': 'dynamic'}}, 'text_aliases': {}}
        self.assertIsNone(native_objects(seq, cat)[0]['source_out'])

    def test_video_replacement_keeps_timing_from_bound_original_html(self):
        p = HtmlTiming();p.feed('<div data-composition-id="r" data-duration="20"><video id="v" data-start="2" data-duration="5" data-media-start="10"></video></div>')
        raw = dict(id='dom-1', dom_id='v', tag='video', source='http://localhost/x.mp4',
                   alpha=0, displayed=False, authored_timing=dict(start=None, duration=None, media_start=None))
        records = [dict(time=0, nodes=[raw]), dict(time=3, nodes=[raw])]
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        result = skill_objects(records, cat, p.nodes, lambda url: dict(verified=True, identity='a'))
        self.assertEqual([result[0][k]for k in ['start', 'end', 'source_in', 'source_out']], [2, 7, 10, 15])

    def test_verified_pretrim_maps_back_to_original_source_clock(self):
        p = HtmlTiming();p.feed('<video id="v" data-start="0" data-duration="4" data-media-start="1"></video>')
        raw = dict(id='v', dom_id='v', tag='video', source='http://localhost/x.mp4', authored_timing={})
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        binding = dict(verified=True, identity='a', lineage=dict(source_time_offset=8, source_time_scale=2))
        result = skill_objects([dict(time=0, nodes=[raw])], cat, p.nodes, lambda url: binding)
        self.assertEqual((result[0]['source_in'], result[0]['source_out']), (10, 18))

    def test_unused_scene_html_does_not_create_false_ambiguous_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / 'index.html'; b = Path(folder) / 'old-scene.html'
            a.write_text('<video id="v" data-duration="4"></video>')
            b.write_text('<video id="v" data-duration="9"></video>')
            receipt = dict(source_before={str(a): digest(a), str(b): digest(b)})
            nodes, _ = load_html(receipt, entry=str(a))
            self.assertEqual(len([n for n in nodes if n['attrs'].get('id') == 'v']), 1)

    def test_unresolved_supplied_identity_does_not_become_a_known_omission(self):
        mapping = dict(sources=[dict(project_item='i', identity='unresolved-native:i', kind='image', asset_id='a')])
        seq = dict(video_tracks=[dict(clips=[dict(project_item=dict(node_id='i'), start=0, end=4)])])
        catalog = make_catalog(mapping, seq, dict(assets=[]))
        self.assertIsNone(native_objects(seq, catalog)[0]['identity'])

    def test_one_given_title_split_into_words_retains_one_identity(self):
        p = HtmlTiming(); p.feed('<div data-composition-id="r" data-duration="8"><h1><span id="a">LOWER</span><span id="b">THIRD</span></h1></div>')
        raw = [dict(id=x, dom_id=x, tag='span', text=dict(content=t), ancestry=[{}, dict(selector='h1')], authored_timing={})
               for x, t in [('a', 'LOWER'), ('b', 'THIRD')]]
        cat = dict(identities={'title': dict(kind='static')}, text_aliases={'LOWER THIRD': 'title'})
        objects = skill_objects([dict(time=0, nodes=raw)], cat, p.nodes, lambda _: {})
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]['identity'], 'title')
        self.assertEqual((objects[0]['start'], objects[0]['end']), (0., 8.))

    def test_word_windows_with_gap_are_not_filled_into_one_perfect_window(self):
        p = HtmlTiming(); p.feed('<div data-composition-id="r" data-duration="4"><h1><span id="a" data-start="0" data-duration="1">LOWER</span><span id="b" data-start="3" data-duration="1">THIRD</span></h1></div>')
        raw = [dict(id=x, dom_id=x, tag='span', text=dict(content=t), ancestry=[{}, dict(selector='h1')], authored_timing={})
               for x, t in [('a', 'LOWER'), ('b', 'THIRD')]]
        cat = dict(identities={'title': dict(kind='static')}, text_aliases={'LOWER THIRD': 'title'})
        item = skill_objects([dict(time=0, nodes=raw)], cat, p.nodes, lambda _: {})[0]
        self.assertEqual(item['identity'], 'title')
        self.assertIsNone(item['start'])
        self.assertEqual(len(item['evidence']['word_evidence']), 2)

    def test_renderer_verified_js_rate_replaces_wrong_static_default(self):
        p = HtmlTiming(); p.feed('<video id="v" data-duration="4"></video>')
        raw = dict(id='v', dom_id='v', tag='video', source='http://localhost/x.mp4', playback_rate=2, loop=False, authored_timing={})
        records = [dict(time=t, nodes=[dict(raw, source_time=t*2)]) for t in [0, 1, 2, 3]]
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        item = skill_objects(records, cat, p.nodes, lambda _: dict(verified=True, identity='a'))[0]
        self.assertEqual((item['source_in'], item['source_out']), (0., 8.))

    def test_non_affine_renderer_source_clock_stays_unknown(self):
        p = HtmlTiming();p.feed('<video id="v" data-duration="4"></video>')
        raw = dict(id='v', dom_id='v', tag='video', source='http://localhost/x.mp4', authored_timing={})
        records = [dict(time=t, nodes=[dict(raw, source_time=t*t)]) for t in [0, 1, 2, 3]]
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        item = skill_objects(records, cat, p.nodes, lambda _: dict(verified=True, identity='a'))[0]
        self.assertIsNone(item['source_out'])

    def test_runtime_loop_is_not_hidden_by_absent_html_loop_attribute(self):
        p = HtmlTiming();p.feed('<video id="v" data-duration="4"></video>')
        raw = dict(id='v', dom_id='v', tag='video', source='http://localhost/x.mp4', loop=True, authored_timing={})
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        item = skill_objects([dict(time=0, nodes=[raw])], cat, p.nodes, lambda _: dict(verified=True, identity='a'))[0]
        self.assertIsNone(item['source_out'])

    def test_available_renderer_start_fields_survive_unknown_endpoints(self):
        raw = dict(id='v', dom_id='v', tag='video', source='http://localhost/x.mp4', authored_timing={},
                   injected_frame=dict(timeline_start=2, media_start=10, rate=1, loop=False))
        cat = dict(identities={'a': dict(kind='dynamic')}, text_aliases={})
        item = skill_objects([dict(time=0, nodes=[raw])], cat, [], lambda _: dict(verified=True, identity='a'))[0]
        self.assertEqual(item['start'], 2)
        self.assertEqual(item['source_in'], 10)
        self.assertIsNone(item['end'])
        self.assertIsNone(item['source_out'])


if __name__ == '__main__':
    unittest.main()
