import tempfile
import unittest
from pathlib import Path

from render_premiere_state_with_ffmpeg import restore_track_mutes, restore_adjustment_layer_flags, restore_adjustment_flags_on_reassigned_tracks


XML = '''<PremiereData>
<Sequence ObjectUID="seq"><Name>Color 02</Name><TrackGroups><TrackGroup>
<Second ObjectRef="group"/></TrackGroup></TrackGroups></Sequence>
<VideoTrackGroup ObjectID="group"><TrackGroup><Tracks>
<Track Index="1" ObjectURef="track"/></Tracks></TrackGroup></VideoTrackGroup>
<VideoClipTrack ObjectUID="track"><ClipTrack><Track><IsMuted>true</IsMuted></Track></ClipTrack></VideoClipTrack>
</PremiereData>'''


class SourceMetadataTests(unittest.TestCase):
    def test_reassigned_track_recovers_only_clip_flag_not_position_or_effects(self):
        xml='''<Root>
        <Sequence ObjectUID="seq"><Name>S</Name><TrackGroups><TrackGroup><Second ObjectRef="g"/></TrackGroup></TrackGroups></Sequence>
        <VideoTrackGroup ObjectID="g"><TrackGroup><Tracks><Track Index="0" ObjectURef="t"/></Tracks></TrackGroup></VideoTrackGroup>
        <VideoClipTrack ObjectUID="t"><ClipTrack><ClipItems><TrackItems><TrackItem ObjectRef="i"/></TrackItems></ClipItems></ClipTrack></VideoClipTrack>
        <VideoClipTrackItem ObjectID="i"><ClipTrackItem><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><SubClip ObjectRef="sub"/></ClipTrackItem></VideoClipTrackItem>
        <SubClip ObjectID="sub"><Name>FHD</Name><Clip ObjectRef="clip"/></SubClip>
        <VideoClip ObjectID="clip"><Clip><Source ObjectRef="source"/></Clip><AdjustmentLayer>true</AdjustmentLayer></VideoClip>
        <VideoMediaSource ObjectID="source"><MediaSource><Media ObjectURef="media"/></MediaSource></VideoMediaSource>
        </Root>'''
        clip={'name':'FHD','start':{'seconds':0},'end':{'seconds':1},'components':[{'value':'PRED EFFECT'}],
              'project_item':{'synthetic_spec':{'media_uid':'media'}}}
        seq={'name':'S','video_tracks':[{'index':2,'clips':[clip]}]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source.prproj';path.write_text(xml)
            self.assertEqual(restore_adjustment_layer_flags([seq],path),0)
            self.assertEqual(restore_adjustment_flags_on_reassigned_tracks([seq],path),1)
        self.assertTrue(clip['_renderer_pr_adjustment_layer'])
        self.assertEqual(seq['video_tracks'][0]['index'],2)
        self.assertEqual(clip['components'],[{'value':'PRED EFFECT'}])

    def restore(self, sequence, xml=XML):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.prproj'
            path.write_text(xml)
            return restore_track_mutes([sequence], path)

    def test_missing_id_uses_unique_name_to_restore_track_mute(self):
        seq = {'name': 'Color 02', 'video_tracks': [{'index': 1, 'clips': [{'name': 'photo'}]}]}
        self.assertEqual(self.restore(seq), 1)
        self.assertTrue(seq['video_tracks'][0]['is_muted'])
        self.assertEqual(seq['video_tracks'][0]['clips'], [{'name': 'photo'}])
        self.assertNotIn('sequence_id', seq)

    def test_explicit_prediction_flag_is_not_overwritten(self):
        seq = {'name': 'Color 02', 'video_tracks': [{'index': 1, 'is_muted': False}]}
        self.assertEqual(self.restore(seq), 0)
        self.assertFalse(seq['video_tracks'][0]['is_muted'])

    def test_retained_but_unknown_id_is_not_replaced_by_name(self):
        seq = {'name': 'Color 02', 'sequence_id': 'different', 'video_tracks': [{'index': 1}]}
        self.assertEqual(self.restore(seq), 0)

    def test_duplicate_names_do_not_restore_metadata(self):
        duplicate = XML.replace('</PremiereData>',
            '<Sequence ObjectUID="other"><Name>Color 02</Name></Sequence></PremiereData>')
        seq = {'name': 'Color 02', 'video_tracks': [{'index': 1}]}
        self.assertEqual(self.restore(seq, duplicate), 0)


if __name__ == '__main__':
    unittest.main()
