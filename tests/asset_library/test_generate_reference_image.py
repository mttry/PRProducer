import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from asset_library.generate import generate_image


class ReferenceImageTest(unittest.TestCase):
    def test_gemini_receives_reference_pixels_and_diagnostics_redact_them(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / 'reference.jpg'
            reference.write_bytes(b'private-reference-pixels')
            output = Path(directory) / 'edited.png'
            session = MagicMock()
            session.post.return_value.status_code = 200
            session.post.return_value.json.return_value = {'candidates': [{'content': {'parts': [
                {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(b'edited').decode()}}
            ]}}]}
            with patch('asset_library.generate._session', return_value=session), patch(
                    'asset_library.generate._image_key', return_value='test-key'):
                generate_image('place product in scene', model='gemini-2.5-flash-image-preview',
                               reference_images=[reference], out_path=output)
            parts = session.post.call_args.kwargs['json']['contents'][0]['parts']
            self.assertEqual(parts[1], {'inlineData': {'mimeType': 'image/jpeg',
                             'data': base64.b64encode(reference.read_bytes()).decode()}})
            self.assertEqual(output.read_bytes(), b'edited')
            diagnostic = Path(str(output) + '.generation_attempts.jsonl').read_text()
            self.assertNotIn(base64.b64encode(reference.read_bytes()).decode(), diagnostic)
            self.assertNotIn('test-key', diagnostic)

    def test_unsupported_reference_route_fails_instead_of_silently_generating_from_text(self):
        with self.assertRaisesRegex(ValueError, 'reference'):
            generate_image('prompt', model='unverified-model', reference_images=['unused.jpg'])


if __name__ == '__main__':
    unittest.main()
