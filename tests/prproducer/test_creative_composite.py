import copy
import unittest

from prproducer import creative_composite as comp
from prproducer import creative_server_orchestrator as orch
from prproducer import creative_two_stage as stage


def item(order, type_, role=None, cls=None, **kw):
    value = {k: None for k in stage.ASSET_KEYS}
    value.update(asset_order=order, type=type_, composition_role=role, asset_class=cls, usage_scope='group')
    value.update(kw)
    return value


STYLE = {'look': 'warm golden-hour live action', 'palette': ['#1F3A4D', '#E8C28A', '#F5EBCD'],
         'title_style': 'bold condensed sans-serif', 'title_color': '#F5EBCD',
         'brand_style': 'black sans-serif', 'brand_color': '#E8C28A', 'title_region': 'lower-left',
         'effect_family': 'soft warm light leaks', 'finale_background': 'continue_last'}


INK = 'ink bleed transition matte full frame black and white'


def inventory(mode='continue_last'):
    s1 = [item(1, 'video', 'background', 'semantic', query='mountain sunrise'),
          item(2, 'text', 'text', text_content='Into the wild'),
          item(3, 'video', 'effect', 'effect', effect_role='atmosphere', query='soft warm light leak overlay')]
    s2 = [item(1, 'video', 'background', 'semantic', query='sunlit coast'),
          item(2, 'text', 'text', text_content='Chase the horizon')]
    backdrop = (item(1, 'video', 'background', 'semantic', query='sunlit coast') if mode == 'continue_last'
                else item(1, 'image', 'background', 'semantic', prompt='soft teal gradient backdrop with bokeh'))
    finale = [backdrop, item(2, 'image', 'foreground', 'semantic', prompt='compass emblem'),
              item(3, 'text', 'text', text_content='WANDER')]
    main = [item(1, 'sequence', source_sequence_id='seq_scene_1'),
            item(2, 'sequence', source_sequence_id='seq_scene_2'),
            item(3, 'sequence', source_sequence_id='seq_finale'),
            item(4, 'video', 'effect', 'mask', query=INK, matte_target=2),
            item(5, 'video', 'effect', 'mask', query=INK, matte_target=3),
            item(6, 'audio', None, 'semantic', query='uplifting acoustic', usage_scope='global')]
    style = dict(STYLE, finale_background=mode)
    return {'case_id': 'comp_02', 'final_sequence_id': 'seq_main', 'film_style': style,
            'sequences': [
                {'sequence_id': 'seq_scene_1', 'sequence_name': 'Mountains', 'scene_role': 'content',
                 'target_seconds': 3.5, 'assets': s1},
                {'sequence_id': 'seq_scene_2', 'sequence_name': 'Coast', 'scene_role': 'content',
                 'target_seconds': 3.5, 'assets': s2},
                {'sequence_id': 'seq_finale', 'sequence_name': 'Finale', 'scene_role': 'finale',
                 'target_seconds': 4.5, 'assets': finale},
                {'sequence_id': 'seq_main', 'sequence_name': 'Main', 'scene_role': 'main', 'assets': main}]}


REQUEST = {'case_id': 'comp_02', 'asset_inventory': []}


def arrangement(**kw):
    value = {'film_target': ' '.join(['word'] * 60), 'content_order': ['seq_scene_2', 'seq_scene_1'],
             'replace': [],
             'add': [{'sequence_id': 'seq_scene_2', 'source': {'sequence_id': 'seq_scene_1', 'asset_order': 3}}],
             'drop': [],
             'scene_summaries': [{'sequence_id': 'seq_scene_1', 'summary': 'the mountain scene'},
                                 {'sequence_id': 'seq_scene_2', 'summary': 'coast scene'},
                                 {'sequence_id': 'seq_finale', 'summary': 'brand finale scene'}],
             'reason': 'r'}
    value.update(kw)
    return value


def transitions(*cuts, opening='fade_in', mask_set='spray_paint_grunge'):
    rows = []
    for i, (mechanism, direction, query) in enumerate(cuts, 1):
        rows.append({'after_scene': i, 'mechanism': mechanism, 'push_direction': direction,
                     'asset_query': query, 'reason': 'r'})
    return {'film_target': ' '.join(['word'] * 60), 'opening_entrance': opening,
            'mask_set_id': mask_set, 'cuts': rows}


class CompositeTest(unittest.TestCase):
    def test_dynamic_matte_policy_does_not_silently_downgrade(self):
        value = transitions(('mask_reveal', None, 'ink bleed transition matte'),
                            ('mask_reveal', None, 'ink bleed transition matte'))
        with self.assertRaisesRegex(ValueError, 'Dynamic mask required'):
            comp.resolve_required_masks(value, {1: 'No usable moving matte'})
        self.assertEqual(value['cuts'][0]['mechanism'], 'mask_reveal')
        self.assertEqual(comp.resolve_required_masks(value, {}), value)

    def test_inventory_and_style(self):
        self.assertEqual(comp.validate_composite_acquisition(inventory(), REQUEST), [])
        self.assertEqual(comp.validate_composite_acquisition(inventory('brand_backdrop'), REQUEST), [])
        bad = inventory()
        bad['film_style']['title_style'] = 'fancy'
        bad['film_style']['finale_background'] = 'hero'
        errors = comp.validate_composite_acquisition(bad, REQUEST)
        self.assertTrue(any('title_style' in e for e in errors) and any('finale_background' in e for e in errors))
        bad = inventory()   # continue_last must copy the LAST content plate's query
        bad['sequences'][2]['assets'][0]['query'] = 'mountain sunrise'
        self.assertTrue(any('copied exactly' in e for e in comp.validate_composite_acquisition(bad, REQUEST)))

    def test_two_content_scenes_and_focal_finale(self):
        plan = inventory()
        plan['sequences'].pop(1)
        plan['sequences'][-1]['assets'].pop(1)
        self.assertTrue(any('exactly two content scenes' in e for e in comp.validate_composite_acquisition(plan, REQUEST)))
        plan = inventory()   # an extra object scatters the end card
        plan['sequences'][2]['assets'].insert(2, item(3, 'image', 'foreground', 'semantic', prompt='camera'))
        for i, a in enumerate(plan['sequences'][2]['assets'], 1):
            a['asset_order'] = i
        self.assertTrue(any('exactly one generated image foreground' in e
                            for e in comp.validate_composite_acquisition(plan, REQUEST)))

    def test_decoration_scope(self):
        plan = inventory()
        plan['sequences'][0]['assets'][2]['query'] = 'hyperspace warp light streaks overlay'
        self.assertTrue(any('allowed decoration family' in e for e in comp.validate_composite_acquisition(plan, REQUEST)))
        plan = inventory()
        plan['film_style']['effect_family'] = 'animated geometric color blocks and light streaks'
        self.assertTrue(any('effect_family' in e for e in comp.validate_composite_acquisition(plan, REQUEST)))
        plan = inventory()
        plan['sequences'][0]['assets'].append(item(4, 'video', 'effect', 'mask', query='ink matte'))
        self.assertTrue(comp.validate_composite_acquisition(plan, REQUEST))

    def test_film_timing_lays_out_the_planned_scenes(self):
        t = comp.film_timing(['a', 'b', 'c'], [0.6, 0.6], [3.5, 3.5, 4.5])
        self.assertEqual([s['duration_seconds'] for s in t['scenes']], [3.5, 3.5, 4.5])
        self.assertEqual([(s['main_start_seconds'], s['main_end_seconds']) for s in t['scenes']],
                         [(0.0, 3.5), (2.9, 6.4), (5.8, 10.3)])
        # The first scene opens the film, so only the later scenes have an entrance overlap.
        self.assertEqual([(s['entrance_seconds'], s['exit_seconds']) for s in t['scenes']],
                         [(0.0, 0.6), (0.6, 0.6), (0.6, 0.0)])
        self.assertEqual(t['film_seconds'], 10.3)
        finale = comp.scene_durations(inventory()['sequences'][2], t['scenes'][2])
        self.assertEqual(finale[2], {'min': comp.MIN_TEXT_SECONDS, 'max': round(4.5 - 0.6 - 0.0 - 0.2, 3)})
        self.assertEqual(finale[1], {'min': 4.5, 'max': 4.5})
        with self.assertRaises(ValueError):
            comp.film_timing(['a', 'b', 'c'], [0.6, 0.6], [0.5, 4.0, 4.0])   # overlap not shorter than scene
        with self.assertRaises(ValueError):
            comp.film_timing(['a', 'b', 'c'], [0.6, 0.6], [4.5, 4.5, 4.5])   # film longer than 12 s
        with self.assertRaises(ValueError):
            comp.film_timing(['a', 'b', 'c'], [0.6, 0.6], [4.0, 4.0])        # wrong number of scenes

    def test_acquisition_target_seconds_validated(self):
        plan = inventory()
        scenes = [s for s in plan['sequences'] if s['scene_role'] != 'main']
        for s, v in zip(scenes, (3.5, 4.0, 4.5)):
            s['target_seconds'] = v
        self.assertEqual(comp.validate_composite_acquisition(plan, REQUEST), [])
        del scenes[0]['target_seconds']
        self.assertTrue(any('positive number of seconds' in e
                            for e in comp.validate_composite_acquisition(plan, REQUEST)))
        # The length is the planner's choice, within what the film can actually hold.
        scenes[0]['target_seconds'] = 4
        self.assertEqual(comp.validate_composite_acquisition(plan, REQUEST), [])
        scenes[0]['target_seconds'] = 0
        self.assertTrue(any('positive' in e for e in comp.validate_composite_acquisition(plan, REQUEST)))

    def test_arrangement_layer_order(self):
        plan = inventory()
        self.assertEqual(comp.validate_arrangement(arrangement(), plan), [])
        prepared = {id(a): {'path': f"{s['sequence_id']}-{a['asset_order']}"}
                    for s in plan['sequences'] for a in s['assets']}
        comp.apply_arrangement(plan, arrangement(), prepared)
        self.assertEqual([s['sequence_id'] for s in comp.scenes_of(plan)], ['seq_scene_2', 'seq_scene_1', 'seq_finale'])
        self.assertEqual([a['composition_role'] for a in plan['sequences'][1]['assets']], ['background', 'effect', 'text'])
        # The finale background is fixed by film_style.finale_background, never replaced by arrangement.
        bad = arrangement(replace=[{'target': {'sequence_id': 'seq_finale', 'asset_order': 1},
                                    'source': {'sequence_id': 'seq_scene_2', 'asset_order': 1}}])
        self.assertTrue(any('finale background is fixed' in e for e in comp.validate_arrangement(bad, inventory())))

    def test_main_hand_off_masks_validated(self):
        self.assertEqual(comp.validate_composite_acquisition(inventory(), REQUEST), [])
        bad = inventory()
        masks = [a for a in comp.main_of(bad)['assets'] if a.get('asset_class') == 'mask']
        masks[0]['matte_target'] = 3
        self.assertTrue(any('hand-off mask per cut' in e for e in comp.validate_composite_acquisition(bad, REQUEST)))
        bad = inventory()
        masks = [a for a in comp.main_of(bad)['assets'] if a.get('asset_class') == 'mask']
        masks[1]['query'] = 'logo text reveal'
        self.assertTrue(any('transition matte' in e for e in comp.validate_composite_acquisition(bad, REQUEST)))

    def test_planned_masks_rebind_after_reorder_and_handoffs(self):
        plan = inventory()
        comp.apply_arrangement(plan, arrangement(), {id(a): {} for s in plan['sequences'] for a in s['assets']})
        tr, items = comp.planned_transitions(plan, arrangement())
        orders = [a['asset_order'] for a in comp.main_of(plan)['assets'] if a['type'] == 'sequence']
        self.assertEqual([i[stage.MATTE_TARGET] for i in items], orders[1:])
        self.assertEqual([i['_cut'] for i in items], [1, 2])
        self.assertEqual([c['mechanism'] for c in tr['cuts']], ['mask_reveal'] * 2)

    def _main_setup(self):
        plan = inventory()
        comp.apply_arrangement(plan, arrangement(content_order=['seq_scene_1', 'seq_scene_2'], replace=[], add=[]),
                               {id(a): {} for s in plan['sequences'] for a in s['assets']})
        tr, items = comp.planned_transitions(plan, arrangement())
        prepared = {}
        for it in items:
            it['_fulfillment'] = {'result': {'compositing_decision': {'matte_channel': 'luma', 'matte_reverse': False}}}
            prepared[id(it)] = {'duration_seconds': 1.0, 'reveal_end_rel': .5, 'caption': 'ink matte',
                                'retimed_from_seconds': 1.5, 'retime_speed_factor': 1.5}
        lengths = {s['sequence_id']: 4.0 for s in comp.scenes_of(plan)}
        summaries = {s['sequence_id']: s['summary'] for s in arrangement()['scene_summaries']}
        main = comp.main_of(plan)
        main['assets'] = [a for a in main['assets'] if a['type'] in ('sequence', 'audio')]
        payload = comp.main_plan_payload(plan, lengths, summaries, items, prepared, 'film', 'an 11 second film')
        return plan, main, payload

    def _row(self, order, start, end, relations='None', function='Part of the film.'):
        return {'asset_order': order, 'function': function,
                'temporal_placement': f'Overlaps its neighbour. It starts at {start} s and ends at {end} s on the sequence timeline.',
                'spatial_layout': 'Fills the canvas.', 'clip_relations': relations, 'effect_behavior': 'None'}

    def test_main_plan_rows_validated_and_applied(self):
        plan, main, payload = self._main_setup()
        kinds = [(r['asset_order'], r['kind']) for r in payload['assets']]
        self.assertEqual(kinds, [(1, 'scene'), (2, 'scene'), (3, 'scene'), (4, 'hand-off mask'), (5, 'hand-off mask'), (6, 'music')])
        d = [r['duration_seconds'] for r in payload['assets'][:3]]
        inc = 'Layered above the outgoing scene during their overlap; sits below the mask clip that acts as its luma matte.'
        msk = 'Layered above the scene it reveals; acts as its luma matte source.'
        s2 = round(d[0] - 0.8, 3); s3 = round(s2 + d[1] - 0.8, 3)
        rows = [self._row(1, 0, d[0]), self._row(2, s2, round(s2 + d[1], 3), inc), self._row(3, s3, round(s3 + d[2], 3), inc),
                self._row(4, s2, round(s2 + 0.9, 3), msk, 'Supplies the shaped luma matte for the hand-off.'),
                self._row(5, s3, round(s3 + 0.9, 3), msk, 'Supplies the shaped luma matte for the hand-off.'),
                self._row(6, 0, round(s3 + d[2], 3))]
        value = {'sequence_target': 'film', 'assets': rows}
        self.assertEqual(comp.validate_main_rows(value, payload, main), [])
        comp.apply_main_rows(main, value)
        self.assertEqual(main['assets'][1]['_fixed_timing']['start_seconds'], s2)
        self.assertEqual(main['assets'][3]['_fixed_timing']['end_seconds'], round(s2 + 0.9, 3))
        self.assertNotIn('_fixed_timing', main['assets'][5])
        # A gap between scenes and a mask that does not start with its scene are rejected.
        bad = dict(value, assets=[dict(r) for r in rows])
        bad['assets'][1] = self._row(2, d[0] + 0.2, round(d[0] + 0.2 + d[1], 3), inc)
        bad['assets'][3] = self._row(4, 0.1, 0.9, msk, 'Supplies the shaped luma matte for the hand-off.')
        errors = comp.validate_main_rows(bad, payload, main)
        self.assertTrue(any('overlap' in e for e in errors), errors)
        self.assertTrue(any('starts together' in e for e in errors), errors)

    def test_a_stacked_finale_element_may_not_also_claim_the_vertical_centre(self):
        """Two positions that cannot both hold put the lettering inside the logo."""
        below, centre = comp.FINALE_BELOW, comp.FINALE_CENTRE
        # What the planner actually wrote for comp_01 and comp_06; both films overlapped.
        for text in (
                'Centered horizontally and slightly below the vertical center, with a broad horizontal '
                'and short vertical extent. It sits below the monogram with a clear gap.',
                'Centered horizontally and slightly below the vertical center. It sits directly below '
                "the emblem with a clear gap between the emblem's lower edge and the lettering's upper edge."):
            self.assertTrue(below.search(text), text)
            self.assertTrue(centre.search(text), text)
        # The tagline of the same plan placed itself by region and never overlapped.
        good = ('Centered horizontally in the lower region, with a moderate horizontal and short '
                'vertical extent. It sits below the brand name with a clear gap.')
        self.assertTrue(below.search(good))
        self.assertIsNone(centre.search(good))
        # Horizontal centring alone is how every one of these is written and must stay legal.
        self.assertIsNone(centre.search('Centered horizontally, sitting below the emblem with a clear gap.'))
        for bad in ('Sits below the emblem but centered in the frame.',
                    'Placed dead center, below the logo.',
                    'In the middle of the canvas, below the emblem.'):
            self.assertTrue(centre.search(bad), bad)

    def test_a_fade_is_recognised_however_the_planner_words_it(self):
        """The rule is that a decoration fades in and out, not which adverbs describe it."""
        fade_in, fade_out = comp.DECORATION_FADES
        for text in ('the layer fades up gently after the hand-off',
                     'fades in over the first part of the visible hold',
                     'a gentle fade-in at the head',
                     'it fades softly in as the scene opens'):
            self.assertTrue(fade_in.search(text), text)
        for text in ('and fades fully out before the closing hand-off',
                     'fades to fully transparent before the cut',
                     'fades out over its final portion',
                     'it fades down at the tail'):
            self.assertTrue(fade_out.search(text), text)
        # A decoration that never fades is still rejected: the wording is looser, the rule is not.
        held = 'Screen blend at reduced opacity, held steady for the whole clip with no opacity animation.'
        self.assertFalse(fade_in.search(held))
        self.assertFalse(fade_out.search(held))
        only_in = 'The layer fades in over the first half second and then holds until it is cut.'
        self.assertTrue(fade_in.search(only_in))
        self.assertFalse(fade_out.search(only_in))

    def test_scene_lengths_must_leave_room_for_hand_offs_and_titles(self):
        """Checked where the lengths are chosen: later they are fixed and no attempt can succeed."""
        plan = inventory()
        scenes = [s for s in plan['sequences'] if s['scene_role'] != 'main']
        # A total that cannot fit the film once the minimum hand-offs are cut out of it.
        inflated = copy.deepcopy(plan)
        for scene, seconds in zip([s for s in inflated['sequences'] if s['scene_role'] != 'main'],
                                  (5.0, 5.0, 6.0)):
            scene['target_seconds'] = seconds
        errors = comp.validate_composite_acquisition(inflated, REQUEST)
        self.assertTrue(any('carries a title or logo' in e and 'hand-offs must take 4.00' in e
                            for e in errors), errors)
        # A middle scene too short to hold its title even with the minimum hand-offs.
        starved = copy.deepcopy(plan)
        for scene, seconds in zip([s for s in starved['sequences'] if s['scene_role'] != 'main'],
                                  (3.0, 1.5, 3.0)):
            scene['target_seconds'] = seconds
        errors = comp.validate_composite_acquisition(starved, REQUEST)
        self.assertTrue(any('carries a title or logo' in e for e in errors), errors)
        # Overlaps may exceed the minimum, so a long total is not automatically a problem.
        mild = copy.deepcopy(plan)
        for scene, seconds in zip([s for s in mild['sequences'] if s['scene_role'] != 'main'],
                                  (4.5, 4.5, 4.0)):
            scene['target_seconds'] = seconds
        self.assertEqual([e for e in comp.validate_composite_acquisition(mild, REQUEST)
                          if 'add up' in e or 'carries a title' in e], [])
        # The shipped shape is feasible and stays accepted.
        self.assertEqual(comp.validate_composite_acquisition(plan, REQUEST), [])
        self.assertEqual([s['target_seconds'] for s in scenes], [3.5, 3.5, 4.5])

    def test_hand_offs_must_leave_a_scene_time_to_hold_its_title(self):
        """Caught here, the planner can pick other overlaps; caught later it can only abort."""
        plan, main, payload = self._main_setup()
        d = [r['duration_seconds'] for r in payload['assets'][:3]]
        inc = 'Layered above the outgoing scene during their overlap; sits below the mask clip that acts as its luma matte.'
        msk = 'Layered above the scene it reveals; acts as its luma matte source.'
        # Scene 2 keeps a 0.8 s entrance but hands off 1.6 s early, leaving it under MIN_TEXT_SECONDS.
        s2 = round(d[0] - 0.8, 3)
        s3 = round(s2 + d[1] - 1.6, 3)
        rows = [self._row(1, 0, d[0]), self._row(2, s2, round(s2 + d[1], 3), inc),
                self._row(3, s3, round(s3 + d[2], 3), inc),
                self._row(4, s2, round(s2 + 0.9, 3), msk, 'Supplies the shaped luma matte for the hand-off.'),
                self._row(5, s3, round(s3 + 0.9, 3), msk, 'Supplies the shaped luma matte for the hand-off.'),
                self._row(6, 0, round(s3 + d[2], 3))]
        value = {'sequence_target': 'film', 'assets': rows}
        titled = {1: True, 2: True, 3: True}
        errors = comp.validate_main_rows(value, payload, main, titled)
        self.assertTrue(any('for its title or logo' in e for e in errors), errors)
        # A scene carrying only a background plate has nothing to hold, so the same geometry passes.
        self.assertEqual(comp.validate_main_rows(value, payload, main, {1: True, 2: False, 3: True}), [])

    def test_finale_validator_and_title_size(self):
        plan = inventory()
        scene = plan['sequences'][2]
        brand = comp.font_sentence(STYLE['brand_style'], STYLE['brand_color'])
        hold = 'Appears early in the opening portion and remains visible through its end.'
        rows = [{'asset_order': 1, 'function': 'Background.', 'temporal_placement': 'Spans.',
                 'spatial_layout': 'Fills the canvas.', 'clip_relations': 'None', 'effect_behavior': 'None'},
                {'asset_order': 2, 'function': 'Logo.', 'temporal_placement': hold,
                 'spatial_layout': 'Centered, above the vertical center, with a moderate horizontal and moderate vertical extent.',
                 'clip_relations': 'Above.', 'effect_behavior': 'Fades in briefly, then holds.'},
                {'asset_order': 3, 'function': 'Brand. ' + brand, 'temporal_placement': hold,
                 'spatial_layout': 'Centered, just below the logo, with a broad horizontal and short vertical extent.',
                 'clip_relations': 'Above.', 'effect_behavior': 'Fades in briefly, then holds.'}]
        check = comp.scene_validator(scene, plan['film_style'], 1)
        self.assertEqual(check(rows), [])
        # Placement is the planner's own; only the training extent wording and an early, held entrance are required.
        rows[2]['spatial_layout'] = 'Centered just below the logo.'
        self.assertTrue(any('extent' in e for e in check(rows)))
        rows[2]['spatial_layout'] = 'Centered, just below the logo, with a broad horizontal and short vertical extent.'
        rows[2]['temporal_placement'] = 'Appears in the latter half of the sequence.'
        self.assertTrue(any('delayed finale entrance' in e or 'visible to the end' in e for e in check(rows)))
        content = plan['sequences'][0]
        title = comp.font_sentence(STYLE['title_style'], STYLE['title_color'])
        crow = [{'asset_order': 1, 'function': 'Plate.', 'temporal_placement': 'Spans.', 'spatial_layout': 'Fills.',
                 'clip_relations': 'None', 'effect_behavior': 'None'},
                {'asset_order': 2, 'function': 'Title. ' + title, 'temporal_placement': 'Middle.',
                 'spatial_layout': 'In the lower-left region of the canvas, with a moderate horizontal and short vertical extent.',
                 'clip_relations': 'Above.', 'effect_behavior': 'None'},
                {'asset_order': 3, 'function': 'Leak.', 'temporal_placement': 'Middle.', 'spatial_layout': 'Fills.',
                 'clip_relations': 'Layered above the plate and below the title text.',
                 'effect_behavior': 'Reduced, partially transparent opacity; it fades in and fades out.'}]
        ccheck = comp.scene_validator(content, STYLE, 1)
        self.assertTrue(any('headline' in e for e in ccheck(crow)))
        crow[1]['spatial_layout'] = 'In the lower-left region of the canvas, with a broad horizontal and short vertical extent.'
        self.assertEqual(ccheck(crow), [])

    def test_decoration_rows_validated(self):
        plan = inventory()
        scene = plan['sequences'][0]
        title = comp.font_sentence(STYLE['title_style'], STYLE['title_color'])
        rows = [{'asset_order': 1, 'function': 'Plate.', 'temporal_placement': 'Spans the scene.',
                 'spatial_layout': 'Fills the canvas.', 'clip_relations': 'None',
                 'effect_behavior': 'None'},
                {'asset_order': 2, 'function': 'Title. ' + title, 'temporal_placement': 'Middle.',
                 'spatial_layout': 'In the lower-left region of the canvas, with a broad horizontal and short vertical extent.',
                 'clip_relations': 'Above.', 'effect_behavior': 'None'},
                {'asset_order': 3, 'function': 'Light leak.', 'temporal_placement': 'Middle.',
                 'spatial_layout': 'Fills the canvas.',
                 'clip_relations': 'Layered above the plate and below the title text.',
                 'effect_behavior': 'Screen blend at a reduced, partially transparent opacity; it fades in over '
                                    'the first portion and fades out during the final portion.'}]
        check = comp.scene_validator(scene, STYLE, 1)
        self.assertEqual(check(rows), [])
        rows[2]['clip_relations'] = 'Layered above everything.'
        rows[2]['effect_behavior'] = 'Screen blend at full opacity throughout.'
        self.assertEqual(sum('decoration' in e for e in check(rows)), 3)

    def test_orchestrator_checks_planned_timing_without_rewriting(self):
        calls = [{'tool': 'create_clip_from_project_item', 'args': {
                    'startTimeSeconds': 3.5, 'endTimeSeconds': 7.5, 'sourceInSeconds': 0, 'sourceOutSeconds': 4.0}},
                 {'tool': 'set_clip_opacity', 'args': {'opacity': 100}}]
        planned = {'start_seconds': 3.5, 'end_seconds': 7.5, 'source_in_seconds': 0.0, 'source_out_seconds': 4.0}
        self.assertEqual(orch.planned_timing_problems(calls, planned), [])
        calls[0]['args']['startTimeSeconds'] = 3.6      # inside the 0.15 s tolerance
        self.assertEqual(orch.planned_timing_problems(calls, planned), [])
        calls[0]['args']['endTimeSeconds'] = 6.0        # clearly off the plan
        problems = orch.planned_timing_problems(calls, planned)
        self.assertEqual(len(problems), 1)
        self.assertIn('endTimeSeconds', problems[0])
        self.assertEqual(calls[0]['args']['endTimeSeconds'], 6.0)   # predictions are never modified

    def test_prepare_only_stops_before_arrangement_and_preserves_editor_files(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, value in [('acquisition_plan.json', inventory()),
                                ('selected_acquisition_plan.json', inventory()),
                                ('planner_request.json', REQUEST)]:
                (out / name).write_text(json.dumps(value))
            (out / 'prepared_assets.json').write_text('existing editor bindings')
            material = out / 'source.mp4'
            material.write_bytes(b'media')
            def prepare(steps, *args, **kwargs):
                return {i: {'path': str(material), 'caption': 'Source evidence.'}
                        for i, s in enumerate(steps) if s['source']['type'] not in ('sequence', 'text')}, {}
            with patch.object(orch, 'prepare_assets', side_effect=prepare), \
                    patch('prproducer.creative_temporal_sources.probe_duration', return_value=10), \
                    patch.object(stage, 'structured_call', side_effect=AssertionError('Later planning must not run')):
                comp.collect('original query', 'comp_02', out, None, prepare_only=True)
            self.assertTrue((out / 'assets_ready.json').exists())
            self.assertTrue((out / 'acquisition_prepared_assets.json').exists())
            self.assertEqual((out / 'prepared_assets.json').read_text(), 'existing editor bindings')
            self.assertFalse((out / 'ready.json').exists())

    def test_plate_candidate_batches_are_not_cut_off_by_the_old_case_wide_six_attempt_limit(self):
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, value in [('acquisition_plan.json', inventory()),
                                ('retrieved_acquisition_plan.json', inventory()),
                                ('planner_request.json', REQUEST)]:
                (out / name).write_text(json.dumps(value))
            failure = ValueError('No acceptable video for asset 1; video generation disabled: wrong subject')
            with patch('prproducer.creative_visual_selection.select_visual_assets',
                       side_effect=[failure] * 7 + [[]]) as review, \
                    patch.object(comp, 'requery_plate') as requery, \
                    patch.object(orch, 'prepare_assets', return_value=({}, {})):
                comp.collect('original query', 'comp_02', out, 'unused', prepare_only=True)
            self.assertEqual(review.call_count, 8)
            self.assertEqual(requery.call_count, 7)

    def test_plate_rewrite_limit_remains_two_per_scene(self):
        import tempfile
        from pathlib import Path
        plan = inventory()
        plate = plan['sequences'][0]['assets'][0]
        plate['_fulfillment'] = {'mode': 'retrieve'}
        plate['_requeries'] = [{'rewrite': True}, {'rewrite': True}]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'after 2 rewrites'):
                comp.requery_plate(plan, plate['asset_order'], 'wrong subject', REQUEST, Path(tmp), 'unused', 3)

    def test_resumed_plate_archives_without_overwriting_existing_batch_directories(self):
        import tempfile
        from pathlib import Path
        plan = inventory()
        plate = plan['sequences'][0]['assets'][0]
        plate['_fulfillment'] = {'mode': 'retrieve'}
        plate['_requeries'] = [{'rewrite': True}]
        candidate = {'source_path': 'next.mp4'}
        plate['_requery_pool'] = [('local', candidate)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            key = 'seq_scene_1_1'
            for group in ('stock', 'reviews'):
                parent = out / 'assets' / group
                for name, content in [(key, 'current evidence'), (key + '.batch1', 'old evidence')]:
                    directory = parent / name
                    directory.mkdir(parents=True)
                    (directory / 'evidence.txt').write_text(content)
            comp.requery_plate(plan, 1, 'wrong subject', REQUEST, out, 'unused', 1)
            for group in ('stock', 'reviews'):
                parent = out / 'assets' / group
                self.assertEqual((parent / (key + '.batch1') / 'evidence.txt').read_text(), 'old evidence')
                archives = [p for p in parent.glob(key + '.batch1*') if p.name != key + '.batch1']
                self.assertEqual(len(archives), 1)
                self.assertEqual((archives[0] / 'evidence.txt').read_text(), 'current evidence')
            self.assertEqual(plate['_fulfillment']['local'], [candidate])


if __name__ == '__main__':
    unittest.main()
