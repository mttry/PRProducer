import json
import unittest
from unittest.mock import patch
from geometric_tool_call_converter_v2 import StateSizeIndex,ConversionError


def row(sequence,size,kind='generated_item'):
    state={'project':{'sequences':[{'name':sequence,'project_item':{'node_id':sequence},
        'frame_size':{'width':size[0],'height':size[1]},'video_tracks':[{'clips':[
            {'project_item':{'node_id':'item'}}]}]}]}}
    asset={'kind':kind,'projectItemAlias':'project-item:item','sourceDisplaySize':size}
    prompt='project_state_json:\n'+json.dumps(state)+'\nsource_asset_json:\n'+json.dumps(asset)
    return {'metadata':{'case_id':'case','sequence_name':sequence},
        'messages':[{'role':'user','content':prompt},{'role':'assistant','content':'{"ToolCalls":[]}'}]},state


class ScopedSizeIndexTests(unittest.TestCase):
    def test_generated_item_uses_each_sequence_canvas(self):
        index=StateSizeIndex();a,sa=row('landscape',[1920,1080]);b,sb=row('square',[1920,1920])
        index.add_row(a);index.add_row(b)
        self.assertEqual(index.for_state(a,sa)['item'],[1920,1080])
        self.assertEqual(index.for_state(b,sb)['item'],[1920,1920])
        self.assertEqual(index.conflicts,set())

    def test_duplicate_sequence_names_do_not_collide(self):
        index=StateSizeIndex();a,sa=row('seq-a',[1920,1080]);b,sb=row('seq-b',[3840,2160])
        for r,state in ((a,sa),(b,sb)):
            state['project']['sequences'][0]['name']='Duplicate Name'
            r['metadata']['sequence_name']='Duplicate Name'
            r['messages'][0]['content']='project_state_json:\n'+json.dumps(state)+'\nsource_asset_json:\n'+json.dumps({'kind':'generated_item','projectItemAlias':'project-item:item','sourceDisplaySize':[state['project']['sequences'][0]['frame_size'][k] for k in ('width','height')]})
            index.add_row(r)
        self.assertEqual(index.for_state(a,sa)['item'],[1920,1080])
        self.assertEqual(index.for_state(b,sb)['item'],[3840,2160])

    def test_intrinsic_media_conflict_still_rejected(self):
        index=StateSizeIndex();a,_=row('a',[1920,1080],'video');b,_=row('b',[1920,1920],'video')
        index.add_row(a)
        with self.assertRaises(ConversionError):index.add_row(b)

    def test_same_sequence_generated_conflict_still_rejected(self):
        index=StateSizeIndex();a,state=row('a',[1920,1080]);b,_=row('a',[1920,1920])
        index.add_row(a)
        with self.assertRaises(ConversionError):index.add_row(b)
        index.add_row(a)
        with self.assertRaisesRegex(ConversionError,'ambiguous'):index.for_state(a,state)

    def test_missing_nested_size_uses_original_sequence_not_parent(self):
        index=StateSizeIndex();a,state=row('parent',[1920,1080])
        clip=state['project']['sequences'][0]['video_tracks'][0]['clips'][0]
        clip['project_item']['is_sequence']=True
        with patch.object(index,'_original_sequence_size',return_value=[540,1080]) as original:
            self.assertEqual(index.for_state(a,state)['item'],[540,1080])
            original.assert_called_once_with(('case','item'))

    def test_missing_media_size_is_not_replaced_with_parent(self):
        index=StateSizeIndex();a,state=row('parent',[1920,1080])
        with patch.object(index,'_original_sequence_size') as original:
            self.assertEqual(index.for_state(a,state),{})
            original.assert_not_called()

    def test_native_graphic_without_item_uses_original_clip_frame(self):
        index=StateSizeIndex();a,state=row('parent',[1920,1080])
        clip=state['project']['sequences'][0]['video_tracks'][0]['clips'][0]
        clip.update(project_item=None,kind='graphic_clip',node_id='graphic')
        with patch.object(index,'_original_graphic_clip_size',return_value=[1680,300]) as original:
            self.assertEqual(index.for_state(a,state),{'clip:graphic':[1680,300]})
            original.assert_called_once_with('case','parent','graphic')


if __name__=='__main__':unittest.main()
