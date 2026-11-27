import gzip
from pathlib import Path
import tempfile
import unittest

from render_premiere_state_with_ffmpeg import (
    restore_sequence_pixel_aspects,
    restore_track_mutes,
    track_is_muted,
)


class TrackMuteTests(unittest.TestCase):
    def test_bool_values(self):
        for value in (True, 'true', 1):
            self.assertTrue(track_is_muted({'is_muted': value}))
        for value in (False, 'false', 0, None):
            self.assertFalse(track_is_muted({'is_muted': value}))
        self.assertFalse(track_is_muted({'disabled': True}))

    def test_project_mapping_and_explicit_override(self):
        xml = b'''<Project>
        <Sequence ObjectUID="s"><TrackGroups><TrackGroup><Second ObjectRef="1"/></TrackGroup></TrackGroups></Sequence>
        <VideoTrackGroup ObjectID="1"><TrackGroup><Tracks><Track Index="0" ObjectURef="t"/></Tracks></TrackGroup><PixelAspectRatio>1920,1440</PixelAspectRatio></VideoTrackGroup>
        <VideoClipTrack ObjectUID="t"><ClipTrack><Track><IsMuted>true</IsMuted></Track></ClipTrack></VideoClipTrack>
        </Project>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.prproj'
            path.write_bytes(gzip.compress(xml))
            track = {'index': 0, 'clips': [{'disabled': False}]}
            sequences = [{'sequence_id': 's', 'video_tracks': [track]}]
            self.assertEqual(restore_track_mutes(sequences, path), 1)
            self.assertTrue(track['is_muted'])
            self.assertFalse(track['clips'][0]['disabled'])
            self.assertEqual(restore_sequence_pixel_aspects(sequences, path), 1)
            self.assertAlmostEqual(sequences[0]['pixel_aspect_ratio'], 4 / 3)
            self.assertEqual(restore_sequence_pixel_aspects(sequences, path), 0)
            track['is_muted'] = False
            self.assertEqual(restore_track_mutes(sequences, path), 0)
            self.assertFalse(track['is_muted'])
            sequences[0]['sequence_id'] = 'other'
            del track['is_muted']
            self.assertEqual(restore_track_mutes(sequences, path), 0)


if __name__ == '__main__':
    unittest.main()
