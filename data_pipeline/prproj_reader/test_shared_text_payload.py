import base64
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET
from prproj_to_json import PrprojParser


def token(text):
    data = json.dumps({'mTextParam': {'mStyleSheet': {'mText': text,
                      'mFontName': {'mParamValues': [[0, 'Arial']]},
                      'mFontSize': {'mParamValues': [[0, 100]]}}}}).encode('utf-16le')
    return base64.b64encode(b'\x00'*8+data).decode()


class SharedTextPayloadTest(unittest.TestCase):
    def parse(self, blobs, inline=''):
        root=ET.Element('PremiereData')
        for value in blobs:
            e=ET.SubElement(root,'Payload',Encoding='base64',BinaryHash='shared');e.text=value
        param=ET.SubElement(root,'ArbVideoComponentParam',ObjectID='1')
        ET.SubElement(param,'Name').text='Source Text'
        ET.SubElement(param,'StartKeyframeValue',Encoding='base64',BinaryHash='shared').text=inline
        return PrprojParser(Path('test.prproj'),ET.tostring(root)),param

    def test_reference_restores_text_and_font(self):
        p,e=self.parse([token('hello')]);d=p.get_property_value(e,component_match_name='AE.ADBE Text')
        self.assertEqual((d['text'],d['font_name'],d['font_size']),('hello','Arial',100))
        self.assertEqual(d['source_binary_hash'],'shared')

    def test_inline_wins_and_other_components_unchanged(self):
        p,e=self.parse([token('shared')],token('inline'))
        self.assertEqual(p.get_property_value(e,component_match_name='AE.ADBE Text')['text'],'inline')
        p,e=self.parse([token('shared')])
        self.assertEqual(p.get_property_value(e,component_match_name='AE.ADBE Shape'),'')

    def test_missing_hash_remains_empty(self):
        p,e=self.parse([]);self.assertEqual(p.get_property_value(e,component_match_name='AE.ADBE Text'),'')

    def test_whitespace_duplicates_and_conflicts(self):
        t=token('hello');p,e=self.parse([t,t[:20]+'\n'+t[20:]])
        self.assertEqual(p.get_property_value(e,component_match_name='AE.ADBE Text')['text'],'hello')
        p,e=self.parse([t,token('different')])
        with self.assertRaisesRegex(ValueError,'Conflicting shared text'):
            p.get_property_value(e,component_match_name='AE.ADBE Text')


if __name__=='__main__':unittest.main()
