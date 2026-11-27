import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prproducer.creative_package_audio import package_audio_candidate


class PackageAudioTest(unittest.TestCase):
    def test_json_spoken_preview_caption_resolves_unmarked_filename(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            unmarked = preview.with_name('music.mp3'); preview.rename(unmarked)
            candidate = {'source_path': str(unmarked), 'caption': json.dumps({
                'overall_description': "A male voice occasionally announces 'Preview'."})}
            result = package_audio_candidate(candidate, root/'cache', annotate=lambda *a, **k: {
                'duration_seconds': 30, 'caption': {'overall_description': 'Instrumental music'}})
            self.assertEqual(result['source_path'], str(package))

    def make_case(self, root):
        case = root / 'motion_array_download/123'
        preview = case / 'extracted/Pack/music-PREVIEW.mp3'
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b'preview bytes')
        package = case / 'package/123_mp3.mp3'
        package.parent.mkdir()
        package.write_bytes(b'different audio bytes')
        (case / 'metadata.json').write_text(json.dumps({'mp3': {
            'local_path': str(package), 'size': package.stat().st_size}}))
        return case, preview, package

    def test_package_uses_its_own_caption_duration_and_hash(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            candidate = {'source_path': str(preview), 'sha256': 'old-hash',
                         'caption': 'Preview spoken watermark', 'duration_seconds': 999,
                         'audio_transcript': 'Preview', 'score': 0.9}
            seen = []
            def annotate(source, cache_dir):
                seen.append(source)
                return {'duration_seconds': 42, 'caption': {'overall_description': 'Instrumental music'}}
            result = package_audio_candidate(candidate, root / 'cache', annotate=annotate)
            self.assertEqual(seen, [package])
            self.assertEqual(result['source_path'], str(package))
            self.assertEqual(result['duration_seconds'], 42)
            self.assertEqual(result['sha256'], hashlib.sha256(package.read_bytes()).hexdigest())
            self.assertIn('Instrumental music', result['caption'])
            self.assertNotIn('audio_transcript', result)
            self.assertNotIn('score', result)
            self.assertEqual(candidate['caption'], 'Preview spoken watermark')

    def test_missing_package_or_nonpreview_keeps_original(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            def forbidden(*args, **kwargs): self.fail('Must not annotate unavailable/unrelated audio')
            for candidate in [{'source_path': str(package)}, {'source_path': str(root/'other-PREVIEW.mp3')}]:
                self.assertIs(package_audio_candidate(candidate, root/'cache', annotate=forbidden), candidate)
            package.unlink()
            candidate = {'source_path': str(preview)}
            self.assertIs(package_audio_candidate(candidate, root/'cache', annotate=forbidden), candidate)

    def test_metadata_cannot_point_outside_the_project_package(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            (case/'metadata.json').write_text(json.dumps({'mp3': {'local_path': str(preview)}}))
            candidate = {'source_path': str(preview)}
            self.assertIs(package_audio_candidate(candidate, root/'cache', annotate=lambda *a, **k: self.fail()), candidate)

    def test_package_is_not_assumed_watermark_free(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            result = package_audio_candidate({'source_path': str(preview)}, root/'cache',
                annotate=lambda *a, **k: {'duration_seconds': 12, 'caption': {'overall_description': 'Spoken Preview watermark'}})
            self.assertIn('Spoken Preview watermark', result['caption'])

    def test_explicit_preview_speech_caption_resolves_unmarked_filename(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            unmarked=preview.with_name('simple-technology-logo.mp3');preview.rename(unmarked)
            candidate={'source_path':str(unmarked), 'caption': "A synthesized voice says 'preview' twice over a shimmering sound effect."}
            result=package_audio_candidate(candidate,root/'cache',annotate=lambda *a,**k: {
                'duration_seconds':5, 'caption':{'overall_description':'Synthesized sound effect'}})
            self.assertEqual(result['source_path'],str(package))

    def test_visual_preview_description_does_not_trigger_audio_replacement(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); case, preview, package = self.make_case(root)
            unmarked=preview.with_name('black.mov');preview.rename(unmarked)
            candidate={'source_path':str(unmarked),'caption':'The image in the preview is black.'}
            self.assertIs(package_audio_candidate(candidate,root/'cache',annotate=lambda *a,**k:self.fail()),candidate)


if __name__ == '__main__': unittest.main()
