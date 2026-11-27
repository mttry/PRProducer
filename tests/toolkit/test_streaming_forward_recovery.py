import json
import tempfile
import unittest
from pathlib import Path
from graphic_group_recovery import forward_step_records


class StreamingForwardTests(unittest.TestCase):
    def tearDown(self):forward_step_records.cache_clear()

    def test_recovery_fields_equal_standard_json_and_preserve_large_integers(self):
        steps=[{'index':1,'sequenceAlias':'sequence:s','sequenceName':'Scene',
            'gtToolCalls':[{'tool':'example','args':{'a':.123456789012345,'big':2**90,
                'values':[True,None,0,-1,1e-9]}}],
            'unusedState':{'veryLarge':'not retained'}}]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'forward.json'
            path.write_text(json.dumps({'unrelated':'metadata','steps':steps}))
            expected={s['index']:{k:s[k] for k in ('index','sequenceAlias','sequenceName','gtToolCalls')} for s in steps}
            self.assertEqual(forward_step_records(str(path)),expected)
            self.assertNotIn('unusedState',forward_step_records(str(path))[1])

    def test_duplicate_indices_are_explicit_failure(self):
        step={'index':1,'sequenceAlias':'sequence:s','sequenceName':'Scene','gtToolCalls':[]}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'forward.json';path.write_text(json.dumps({'steps':[step,step]}))
            with self.assertRaisesRegex(ValueError,'duplicate'):forward_step_records(str(path))


if __name__=='__main__':unittest.main()
