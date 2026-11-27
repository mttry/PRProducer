import unittest
from semantic_case_annotation.pipeline import recovered_track_clip


class RecoveredNestedAliasTest(unittest.TestCase):
    def test_uses_established_mapping_without_mutating_source(self):
        record = {'source_alias': 'clip-old', 'track_type': 'audio', 'track_index': 5,
                  'clip': {'name': 'Nested', 'project_item': {
                      'name': 'Nested', 'node_id': 'old', 'is_sequence': True}}}
        result = recovered_track_clip(record, 'sequence:parent', {'sequence:old': 'sequence:new'})
        self.assertEqual(result['project_item']['node_id'], 'new')
        self.assertEqual(record['clip']['project_item']['node_id'], 'old')
        self.assertEqual(result['sequenceAlias'], 'sequence:parent')

    def test_unknown_reference_is_not_guessed(self):
        record = {'source_alias': 'clip-old', 'track_type': 'video', 'track_index': 0,
                  'clip': {'project_item': {'node_id': 'unknown', 'is_sequence': True}}}
        result = recovered_track_clip(record, 'sequence:parent', {'sequence:old': 'sequence:new'})
        self.assertEqual(result['project_item']['node_id'], 'unknown')
