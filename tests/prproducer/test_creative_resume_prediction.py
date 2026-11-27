import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from prproducer.creative_resume_prediction import row_digest, predict_step
import json

class ResumePredictionTest(unittest.TestCase):
    def test_frozen_prediction_reused_only_for_identical_input(self):
        row={'messages':[{'role':'user','content':'edit'}]};client=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);response={'content':'{"ToolCalls":[]}','reasoning':'','finishReason':'stop','completionTokens':8}
            (d/'resume_prediction.json').write_text(json.dumps({'input_sha256':row_digest(row),'response':response}))
            self.assertEqual(predict_step(client,row,d,4096),response)
            client.infer_row.assert_not_called()
            with self.assertRaisesRegex(ValueError,'input'):predict_step(client,{'messages':[]},d,4096)

    def test_feedback_is_local_to_explicit_repair_step(self):
        row={'messages':[{'role':'user','content':'edit'}]};original=copy.deepcopy(row)
        client=Mock();client.infer_row.return_value=('fixed','stop',12);client.last_reasoning=''
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'prediction_repair_request.json').write_text(json.dumps({'input_sha256':row_digest(row),'previous_content':'bad','error':'keyframe columns require equal-length timeSeconds and values arrays'}))
            self.assertEqual(predict_step(client,row,d,4096)['content'],'fixed')
            actual,limit=client.infer_row.call_args.args
            self.assertEqual(row,original);self.assertEqual(limit,4096)
            self.assertFalse(any(m['role']=='assistant' for m in actual['messages']))
            self.assertIn('bad',actual['messages'][-1]['content'])
            self.assertIn('equal-length',actual['messages'][-1]['content'])
            self.assertTrue((d/'repair_input.json').exists())
        with tempfile.TemporaryDirectory() as tmp:
            predict_step(client,row,Path(tmp),4096)
            self.assertEqual(client.infer_row.call_args.args[0],row)
