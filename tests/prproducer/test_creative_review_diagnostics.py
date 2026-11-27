import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from prproducer.creative_asset_grounding import ask, select_assets
from prproducer.creative_visual_selection import REVIEW_PROMPT, download_stock_videos


class ReviewDiagnosticsTests(unittest.TestCase):
    def test_malformed_json_preserves_finish_reason_and_raw_response(self):
        response = Mock()
        response.json.return_value = {'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"reason" "bad JSON"}'}}],
            'usage': {'completion_tokens': 200, 'prompt_tokens': 300}}
        with tempfile.TemporaryDirectory() as temp, patch('requests.Session.post', return_value=response), patch('plan._key', return_value='test'):
            with self.assertRaises(json.JSONDecodeError):
                ask('review', {}, diagnostic_dir=temp)
            path = next(Path(temp).glob('review_response_*.json'))
            record = json.loads(path.read_text())
            self.assertEqual(record['finish_reason'], 'stop')
            self.assertEqual(record['usage']['completion_tokens'], 200)
            self.assertEqual(record['parse_error']['message'], "Expecting ':' delimiter")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_foreground_prompt_does_not_reject_checkerboard_alone(self):
        self.assertIn('Do NOT reject a foreground', REVIEW_PROMPT)
        self.assertIn('set needs_cutout=true', REVIEW_PROMPT)
        self.assertIn('not background plates, effect overlays or masks', REVIEW_PROMPT)

    def test_audio_download_preserves_metadata_and_mp3(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [b'audio']
        with tempfile.TemporaryDirectory() as temp, patch('requests.Session.get', return_value=response):
            result = download_stock_videos({'stock': [{'source': 'mixkit', 'id': '3',
                'url': 'https://assets.mixkit.co/music/3/3.mp3', 'license': 'musicFree', 'name': 'Piano'}]}, Path(temp), media='audio')
            self.assertEqual(Path(result[0]['source_path']).suffix, '.mp3')
            self.assertEqual(result[0]['media_type'], 'audio')
            self.assertEqual(result[0]['license'], 'musicFree')

    def test_online_audio_reaches_existing_selector(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / 'assets'
            assets.mkdir()
            source = root / 'music.mp3'
            source.write_bytes(b'audio')
            candidate = {'source_path': str(source), 'source': 'mixkit', 'name': 'Piano', 'license': 'musicFree'}
            item = {'type': 'audio', 'asset_order': 1, '_fulfillment': {'mode': 'retrieve', 'local': [], 'stock': []}}
            with patch('prproducer.creative_visual_selection.download_stock_videos', return_value=[candidate]), patch(
                    'prproducer.creative_audio_caption_gemini.caption_audio', return_value={'caption': {'overall_description': 'gentle piano'}}), patch(
                    'prproducer.creative_asset_grounding.ask', return_value={'candidate_index': 0, 'reason': 'matching music'}) as reviewer:
                select_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, assets, 'db')
            self.assertEqual(reviewer.call_args.args[1]['candidates'][0]['source'], 'mixkit')
            self.assertIn('gentle piano', reviewer.call_args.args[1]['candidates'][0]['caption'])
            self.assertEqual(item['_fulfillment']['result']['license'], 'musicFree')


if __name__ == '__main__':
    unittest.main()
