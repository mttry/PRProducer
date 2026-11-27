import copy
import unittest

from renderer_source_assets import restore_missing_source_sequences


def sequence(node, name, clips):
    return {'name': name, 'project_item': {'node_id': node, 'is_sequence': True},
            'video_tracks': [{'index': 0, 'clips': clips}]}


def reference(media=''):
    return {'name': 'Text 01', 'start': {'seconds': .3337},
            'project_item': {'node_id': 'text', 'name': 'Text 01', 'is_sequence': False, 'media_path': media},
            'text_content': [], 'components': [{'match_name': 'AE.ADBE Motion', 'value': 'MODEL MOTION'}]}


class SourceAssetTests(unittest.TestCase):
    def test_only_known_opaque_pipeline_cache_is_rebuilt_when_explicitly_requested(self):
        child = sequence('text','Text 01',[{'text_content':['BLACK TEXT']}])
        media = '/data/case/pipeline/reverse/renders/sequence-text.base.raw.mp4'
        state = {'project':{'sequences':[sequence('parent','Element 01',[reference(media)])]}}
        self.assertEqual(restore_missing_source_sequences(state,{'project':{'sequences':[child]}}),[])
        result = restore_missing_source_sequences(state,{'project':{'sequences':[child]}},rebuild_opaque=True)
        self.assertTrue(result[0]['rebuild_opaque_source_cache'])
        self.assertTrue(state['project']['sequences'][0]['video_tracks'][0]['clips'][0]['project_item']['is_sequence'])
        self.assertEqual(state['project']['sequences'][0]['video_tracks'][0]['clips'][0]['project_item']['media_path'],media)
        own = {'project':{'sequences':[sequence('parent','Element 01',[reference('/data/my-video.mp4')])]}}
        self.assertEqual(restore_missing_source_sequences(own,{'project':{'sequences':[child]}},rebuild_opaque=True),[])
    def test_missing_asset_is_restored_without_replacing_parent_or_guessing_caption(self):
        clip = reference()
        clip['caption'] = 'Not the authoritative title'
        parent = sequence('parent', 'Element 01', [clip])
        state = {'project': {'sequences': [parent]}}
        child = sequence('text', 'Text 01', [{'text_content': ['SCARLETT YOUNG']}])
        source = {'project': {'sequences': [sequence('parent', 'Element 01', [{'name': 'wrong parent'}]), child]}}
        before_source = copy.deepcopy(source)
        records = restore_missing_source_sequences(state, source)
        self.assertIs(state['project']['sequences'][0], parent)
        self.assertEqual(parent['video_tracks'][0]['clips'][0]['start'], {'seconds': .3337})
        self.assertEqual(clip['components'][0]['value'], 'MODEL MOTION')
        self.assertTrue(clip['project_item']['is_sequence'])
        self.assertEqual(state['project']['sequences'][1]['video_tracks'][0]['clips'][0]['text_content'], ['SCARLETT YOUNG'])
        self.assertEqual(source, before_source)
        self.assertTrue(records[0]['imported_missing_sequence'])

    def test_existing_edited_source_sequence_is_never_overwritten(self):
        edited = sequence('text', 'Text 01', [{'text_content': ['MODEL TEXT']}])
        state = {'project': {'sequences': [sequence('parent', 'Element 01', [reference()]), edited]}}
        source = {'project': {'sequences': [sequence('text', 'Text 01', [{'text_content': ['ORIGINAL TEXT']}])]}}
        restore_missing_source_sequences(state, source)
        self.assertEqual(len(state['project']['sequences']), 2)
        self.assertEqual(edited['video_tracks'][0]['clips'][0]['text_content'], ['MODEL TEXT'])

    def test_decodable_media_and_duplicate_source_ids_are_not_replaced(self):
        child = sequence('text', 'Text 01', [{'text_content': ['ORIGINAL']}])
        state = {'project': {'sequences': [sequence('parent', 'Element 01', [reference('own.mp4')])]}}
        self.assertEqual(restore_missing_source_sequences(state, {'project': {'sequences': [child]}}), [])
        state = {'project': {'sequences': [sequence('parent', 'Element 01', [reference()])]}}
        self.assertEqual(restore_missing_source_sequences(state, {'project': {'sequences': [child, copy.deepcopy(child)]}}), [])
        self.assertEqual(len(state['project']['sequences']), 1)


if __name__ == '__main__':
    unittest.main()
