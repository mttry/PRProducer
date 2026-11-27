import base64
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from recover_shared_prproj_text import recover_shared_text,PrprojParser
from geometric_tool_call_converter_v2 import TextMeasurer


class SharedTextRecoveryTest(unittest.TestCase):
    def test_all_caps_realized_before_measurement_without_mutating_original(self):
        doc={'text':'Duis aute irie dolor','fontName':'Arial','capsOption':2}
        measurer=TextMeasurer()
        with patch.object(measurer,'font_path',return_value='font.ttf'):
            fixed=measurer.prepare_document(doc)
        self.assertEqual(fixed['text'],'DUIS AUTE IRIE DOLOR')
        self.assertNotIn('capsOption',fixed)
        self.assertEqual(doc['text'],'Duis aute irie dolor')
        self.assertEqual(doc['capsOption'],2)

    def fixture(self):
        payload={'mTextParam':{'mAlignment':0,'mWidth':0,'mHeight':0,'mStyleSheet':{'mText':'Hello',
                 'mFontName':{'mParamValues':[[0,'Arial']]},'mFontSize':{'mParamValues':[[0,100]]}}}}
        blob=base64.b64encode(b'\x00'*8+json.dumps(payload).encode('utf-16le')).decode()
        xml=f'''<PremiereData><Payload BinaryHash="text" Encoding="base64">{blob}</Payload>
        <Sequence ObjectUID="seq"><TrackGroups><TrackGroup><Second ObjectRef="g"/></TrackGroup></TrackGroups></Sequence>
        <VideoTrackGroup ObjectID="g"><TrackGroup><Tracks><Track Index="0" ObjectURef="track"/></Tracks></TrackGroup></VideoTrackGroup>
        <VideoClipTrack ObjectUID="track"><ClipTrack><ClipItems><TrackItems><TrackItem Index="0" ObjectRef="clip"/></TrackItems></ClipItems></ClipTrack></VideoClipTrack>
        <VideoClipTrackItem ObjectID="clip"><ClipTrackItem><TrackItem><Start>0</Start><End>254016000000</End></TrackItem><ComponentOwner><Components ObjectRef="chain"/></ComponentOwner></ClipTrackItem></VideoClipTrackItem>
        <VideoComponentChain ObjectID="chain"><ComponentChain><Components><Component ObjectRef="text"/></Components></ComponentChain></VideoComponentChain>
        <VideoFilterComponent ObjectID="text"><MatchName>AE.ADBE Text</MatchName><Component><Params><Param ObjectRef="param"/></Params></Component></VideoFilterComponent>
        <ArbVideoComponentParam ObjectID="param"><Name>Source Text</Name><StartKeyframeValue BinaryHash="text" Encoding="base64"/></ArbVideoComponentParam></PremiereData>'''
        state={'project':{'sequences':[{'name':'Title','sequence_id':'seq','video_tracks':[{'index':0,'clips':[{
              'index':0,'node_id':'native','start':{'seconds':0},'end':{'seconds':1},'duration':{'seconds':1}}]}]}]}}
        tools={'ToolCalls':[{'tool':'insert_graphic_clip','args':{'trackIndex':0,'startTimeSeconds':0,'durationSeconds':1}},
               {'tool':'add_graphic_text_layer','args':{'textDocument':{'text':''},'position':[.5,.8]}}]}
        row={'messages':[{'role':'user','content':'unchanged prompt'},{'role':'assistant','content':'<think>original</think>'+json.dumps(tools)}],
             'metadata':{'case_id':'test','sequence_name':'Title'}}
        return row,state,PrprojParser(Path('original.prproj'),xml.encode())

    def test_restores_document_without_changing_input_or_geometry(self):
        row,state,parser=self.fixture();original=copy.deepcopy(row)
        with patch('recover_shared_prproj_text.project_sources',return_value=(state,parser)):
            fixed,evidence=recover_shared_text(row)
        self.assertEqual(row,original)
        self.assertEqual(fixed['messages'][0],row['messages'][0])
        self.assertTrue(fixed['messages'][1]['content'].startswith('<think>original</think>'))
        call=json.loads(fixed['messages'][1]['content'].split('</think>')[-1])['ToolCalls'][1]
        self.assertEqual(call['args']['position'],[.5,.8])
        self.assertEqual(call['args']['textDocument']['text'],'Hello')
        self.assertEqual(call['args']['textDocument']['fontSize'],100)
        self.assertNotIn('rawSourceText',call['args']['textDocument'])
        self.assertNotIn('styleRuns',call['args']['textDocument'])
        self.assertEqual(evidence['changes'][0]['binaryHash'],'text')

    def test_mismatched_original_timing_does_not_guess(self):
        row,state,parser=self.fixture();state['project']['sequences'][0]['video_tracks'][0]['clips'][0]['end']['seconds']=2
        with patch('recover_shared_prproj_text.project_sources',return_value=(state,parser)):
            fixed,evidence=recover_shared_text(row)
        self.assertEqual(fixed,row);self.assertIsNone(evidence)


if __name__=='__main__':unittest.main()
