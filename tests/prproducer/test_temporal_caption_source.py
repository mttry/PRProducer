import tempfile
import unittest
from pathlib import Path
from prproducer.creative_temporal_sources import bind_caption_source


class CaptionSourceTests(unittest.TestCase):
    def test_identical_copied_media_rebinds_without_mutating_caption_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            old,new=Path(directory)/'old.mp3',Path(directory)/'new.mp3'
            old.write_bytes(b'same media');new.write_bytes(b'same media')
            record={'source':str(old),'caption':{'temporal_segments':[{'start':0,'end':1}]}}
            result=bind_caption_source(record,new)
            self.assertEqual(result['source'],str(new))
            self.assertEqual(record['source'],str(old))
            self.assertEqual(result['caption'],record['caption'])
            new.write_bytes(b'different media')
            with self.assertRaisesRegex(ValueError,'differs'):
                bind_caption_source(record,new)


if __name__=='__main__':unittest.main()
