import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prproducer.stock_fetch import fetch_to_path


class Response(io.BytesIO):
    """Minimal urlopen stand-in: a body plus headers, usable as a context manager."""

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class StockFetchTest(unittest.TestCase):
    def test_complete_download_is_written_once(self):
        body = b'x' * (3 << 20)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'media.mp4'
            with patch('prproducer.stock_fetch.urlopen',
                       return_value=Response(body, {'Content-Length': str(len(body))})):
                self.assertEqual(fetch_to_path('https://example.invalid/a.mp4', target), len(body))
            self.assertEqual(target.read_bytes(), body)
            self.assertFalse(target.with_name('media.mp4.partial').exists())

    def test_trickling_source_stops_at_the_deadline(self):
        """A socket timeout resets on every read, so only a wall-clock bound ends this."""
        body = b'y' * (4 << 20)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'media.mp4'
            with patch('prproducer.stock_fetch.urlopen', return_value=Response(body)):
                with self.assertRaises(IOError) as caught:
                    fetch_to_path('https://example.invalid/slow.mp4', target, deadline=1e-9)
            self.assertIn('exceeded', str(caught.exception))
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name('media.mp4.partial').exists())

    def test_non_positive_deadline_disables_the_bound(self):
        body = b'z' * (1 << 20)
        with tempfile.TemporaryDirectory() as directory:
            for index, value in enumerate((0, -1)):
                target = Path(directory) / f'media{index}.mp4'
                with patch('prproducer.stock_fetch.urlopen', return_value=Response(body)):
                    self.assertEqual(fetch_to_path('https://example.invalid/a.mp4', target,
                                                   deadline=value), len(body))

    def test_truncated_download_is_rejected(self):
        body = b'q' * (1 << 20)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'media.mp4'
            with patch('prproducer.stock_fetch.urlopen',
                       return_value=Response(body, {'Content-Length': str(len(body) + 1)})):
                with self.assertRaises(IOError):
                    fetch_to_path('https://example.invalid/a.mp4', target)
            self.assertFalse(target.exists())

    def test_existing_target_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'media.mp4'
            target.write_bytes(b'keep me')
            with self.assertRaises(FileExistsError):
                fetch_to_path('https://example.invalid/a.mp4', target)
            self.assertEqual(target.read_bytes(), b'keep me')


if __name__ == '__main__':
    unittest.main()
