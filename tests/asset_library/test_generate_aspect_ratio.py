"""Aspect ratio must reach Gemini's structured image configuration."""
import base64
import unittest
from unittest.mock import MagicMock, patch

from asset_library.generate import generate_image


class AspectRatioTest(unittest.TestCase):
    def test_gemini_passes_explicit_landscape_ratio(self):
        session = MagicMock()
        session.post.return_value.status_code = 200
        session.post.return_value.json.return_value = {'candidates': [{'content': {'parts': [
            {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(b'image').decode()}}
        ]}}]}
        with patch('asset_library.generate._session', return_value=session), \
                patch('asset_library.generate._image_key', return_value='test'):
            generate_image('background', model='gemini-2.5-flash-image-preview', aspect_ratio='16:9')
        config = session.post.call_args.kwargs['json']['generationConfig']
        self.assertEqual(config['imageConfig']['aspectRatio'], '16:9')
        self.assertEqual(config['responseModalities'], ['TEXT', 'IMAGE'])


if __name__ == '__main__':
    unittest.main()
