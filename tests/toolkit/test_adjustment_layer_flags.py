import copy
import tempfile
import unittest
from pathlib import Path

from render_premiere_state_with_ffmpeg import PremiereRenderer, restore_adjustment_layer_flags


class AdjustmentFlagTests(unittest.TestCase):
    def test_color_matte_effect_does_not_imply_adjustment(self):
        for effect in ['AE.ADBE Ramp', 'AE.ADBE Tint', 'AE.ADBE Fast Blur']:
            clip = {'name': 'BG', 'project_item': {'generated_type': 'color_matte'},
                    'components': [{'match_name': effect}]}
            self.assertFalse(PremiereRenderer.is_adjustment_layer_clip(clip))
            clip['project_item']['generated_type'] = 'adjustment_layer'
            self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(clip))

    def test_clip_flags_are_not_inferred_from_shared_media_or_track_order(self):
        xml = '''<Project>
          <Sequence ObjectUID="seq"><TrackGroups><TrackGroup><Second ObjectRef="group"/></TrackGroup></TrackGroups></Sequence>
          <VideoTrackGroup ObjectID="group"><TrackGroup><Tracks><Track Index="0" ObjectURef="track"/></Tracks></TrackGroup></VideoTrackGroup>
          <VideoClipTrack ObjectUID="track"><ClipTrack><ClipItems><TrackItems>
            <TrackItem ObjectRef="item1"/><TrackItem ObjectRef="item2"/>
          </TrackItems></ClipItems></ClipTrack></VideoClipTrack>
          <VideoClipTrackItem ObjectID="item1"><ClipTrackItem><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><SubClip ObjectRef="sub1"/></ClipTrackItem></VideoClipTrackItem>
          <VideoClipTrackItem ObjectID="item2"><ClipTrackItem><TrackItem><Start>254016000000</Start><End>508032000000</End></TrackItem><SubClip ObjectRef="sub2"/></ClipTrackItem></VideoClipTrackItem>
          <SubClip ObjectID="sub1"><Clip ObjectRef="clip1"/><Name>Renamed adjustment</Name></SubClip>
          <SubClip ObjectID="sub2"><Clip ObjectRef="clip2"/><Name>BG</Name></SubClip>
          <VideoClip ObjectID="clip1"><Clip><Source ObjectRef="source"/></Clip><AdjustmentLayer>true</AdjustmentLayer></VideoClip>
          <VideoClip ObjectID="clip2"><Clip><Source ObjectRef="source"/></Clip></VideoClip>
          <VideoMediaSource ObjectID="source"><MediaSource><Media ObjectURef="shared-matte"/></MediaSource></VideoMediaSource>
        </Project>'''
        def clip(name, start, end):
            return {'name': name, 'start': {'seconds': start}, 'end': {'seconds': end},
                    'project_item': {'generated_type': 'color_matte',
                                     'synthetic_spec': {'media_uid': 'shared-matte'}}}
        adjusted = clip('Renamed adjustment', 0, 1)
        solid = clip('BG', 1, 2)
        changed = clip('Renamed adjustment', 3, 4)
        state = [{'sequence_id': 'seq', 'video_tracks': [{'index': 0, 'clips': [solid, changed, adjusted]}]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.prproj'
            path.write_text(xml)
            self.assertEqual(restore_adjustment_layer_flags(state, path), 2)
        self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(adjusted))
        self.assertFalse(PremiereRenderer.is_adjustment_layer_clip(solid))
        self.assertNotIn('_renderer_pr_adjustment_layer', changed)
        explicit = copy.deepcopy(solid)
        explicit['project_item']['name'] = 'Adjustment Layer'
        self.assertFalse(PremiereRenderer.is_adjustment_layer_clip(explicit))

    def test_clip_flag_restores_without_exported_media_uid_when_match_is_unique(self):
        xml = '''<Project>
          <Sequence ObjectUID="seq"><TrackGroups><TrackGroup><Second ObjectRef="group"/></TrackGroup></TrackGroups></Sequence>
          <VideoTrackGroup ObjectID="group"><TrackGroup><Tracks><Track Index="0" ObjectURef="track"/></Tracks></TrackGroup></VideoTrackGroup>
          <VideoClipTrack ObjectUID="track"><ClipTrack><ClipItems><TrackItems>
            <TrackItem ObjectRef="item"/>
          </TrackItems></ClipItems></ClipTrack></VideoClipTrack>
          <VideoClipTrackItem ObjectID="item"><ClipTrackItem><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><SubClip ObjectRef="sub"/></ClipTrackItem></VideoClipTrackItem>
          <SubClip ObjectID="sub"><Clip ObjectRef="clip"/><Name>Blur_1.png</Name></SubClip>
          <VideoClip ObjectID="clip"><Clip><Source ObjectRef="source"/></Clip><AdjustmentLayer>true</AdjustmentLayer></VideoClip>
          <VideoMediaSource ObjectID="source"><MediaSource><Media ObjectURef="media"/></MediaSource></VideoMediaSource>
        </Project>'''
        clip = {
            'name': 'Blur_1.png',
            'start': {'seconds': 0},
            'end': {'seconds': 1},
            'project_item': {'media_path': 'Footage/Blur_1.png'},
        }
        state = [{'sequence_id': 'seq', 'video_tracks': [{'index': 0, 'clips': [clip]}]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.prproj'
            path.write_text(xml)
            self.assertEqual(restore_adjustment_layer_flags(state, path), 1)
        self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(clip))


if __name__ == '__main__':
    unittest.main()
