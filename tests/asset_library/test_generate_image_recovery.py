import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests
from asset_library.generate import generate_image


MODEL = 'gemini-2.5-flash-image-preview'


def response(body, status=200):
    result = MagicMock(status_code=status, text='provider response')
    result.json.return_value = body
    return result


def image_response():
    return response({'candidates': [{'finishReason': 'STOP', 'content': {'parts': [
        {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(b'image').decode()}}]}}]})


class ImageRecoveryTest(unittest.TestCase):
    def run_generation(self, effects):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        target = Path(temporary.name) / 'image.png'
        session = MagicMock()
        session.post.side_effect = effects
        with patch('asset_library.generate._session', return_value=session), patch(
                'asset_library.generate._key', return_value='private-test-key'):
            result = generate_image('same original prompt', model=MODEL, out_path=target)
        return result, session, target

    def test_timeout_resubmits_same_request_once(self):
        result, session, target = self.run_generation([requests.ReadTimeout('timeout'), image_response()])
        self.assertEqual(session.post.call_count, 2)
        self.assertEqual(session.post.call_args_list[0], session.post.call_args_list[1])
        records = [json.loads(line) for line in Path(str(target) + '.generation_attempts.jsonl').read_text().splitlines()]
        self.assertEqual(records[0]['error'], 'timeout')
        self.assertEqual(records[1]['status'], 'image_received')
        self.assertNotIn('private-test-key', json.dumps(records))
        self.assertEqual(os.stat(str(target) + '.generation_attempts.jsonl').st_mode & 0o777, 0o600)

    def test_no_image_preserves_provider_reason_and_resubmits(self):
        no_image = response({'candidates': [{'finishReason': 'SAFETY', 'content': {
            'parts': [{'text': 'No image generated'}]}}], 'promptFeedback': {'blockReason': 'SAFETY'}})
        result, session, target = self.run_generation([no_image, image_response()])
        self.assertEqual(session.post.call_count, 2)
        records = [json.loads(line) for line in Path(str(target) + '.generation_attempts.jsonl').read_text().splitlines()]
        self.assertEqual(records[0]['response']['promptFeedback']['blockReason'], 'SAFETY')
        self.assertEqual(records[0]['error'], 'no_image')
        self.assertEqual(target.read_bytes(), b'image')

    def test_two_no_image_responses_stop(self):
        session = MagicMock()
        session.post.return_value = response({'candidates': []})
        with patch('asset_library.generate._session', return_value=session), patch(
                'asset_library.generate._key', return_value='test'):
            with self.assertRaisesRegex(RuntimeError, 'after one resubmission'):
                generate_image('prompt', model=MODEL)
        self.assertEqual(session.post.call_count, 2)

    def test_mixed_timeout_and_no_image_share_one_recovery_budget(self):
        for effects, exception in [([requests.ReadTimeout('timeout'), response({'candidates': []})], RuntimeError),
                                   ([response({'candidates': []}), requests.ReadTimeout('timeout')], requests.Timeout),
                                   ([requests.ReadTimeout('timeout'), requests.ReadTimeout('timeout')], requests.Timeout)]:
            session = MagicMock(); session.post.side_effect = effects
            with patch('asset_library.generate._session', return_value=session), patch(
                    'asset_library.generate._key', return_value='test'):
                with self.assertRaises(exception):
                    generate_image('prompt', model=MODEL)
            self.assertEqual(session.post.call_count, 2)

    def test_empty_inline_part_does_not_hide_later_valid_image(self):
        valid = image_response().json.return_value
        valid['candidates'][0]['content']['parts'].insert(0, {'inlineData': {'data': ''}})
        _, session, _ = self.run_generation([response(valid)])
        self.assertEqual(session.post.call_count, 1)

    def test_other_model_timeouts_are_unchanged(self):
        session = MagicMock(); session.post.side_effect = requests.ReadTimeout('timeout')
        with patch('asset_library.generate._session', return_value=session), patch(
                'asset_library.generate._key', return_value='test'):
            with self.assertRaises(requests.Timeout):
                generate_image('prompt', model='another-model')
        self.assertEqual(session.post.call_count, 1)

    def test_existing_http_retry_count_is_unchanged(self):
        session = MagicMock(); session.post.return_value = response({}, status=503)
        with patch('asset_library.generate._session', return_value=session), patch(
                'asset_library.generate._key', return_value='test'), patch('time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 503'):
                generate_image('prompt', model=MODEL)
        self.assertEqual(session.post.call_count, 3)


if __name__ == '__main__':
    unittest.main()
