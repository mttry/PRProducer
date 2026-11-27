import copy
import unittest

from reexport_step_cot_implicit_bindings import (
    GRAPHIC_TEXT_DOCUMENT_KEYS,
    compact_graphic_text_documents,
)


class GraphicTextDocumentCompactionTests(unittest.TestCase):
    def test_keeps_only_requested_document_fields_and_preserves_outer_args(self):
        calls = [{"tool": "add_graphic_text_layer", "args": {
            "position": [0.1583, 0.5], "scale": 100, "rotation": 0,
            "opacity": 100, "maskSides": {"top": False},
            "textDocument": {
                "text": "WWW.YOURSITE.COM", "fontName": "Lato-Regular",
                "fontSize": 100, "fillColor": "#FFFFFF", "tracking": 81,
                "alignment": "center", "textMode": "point_text",
                "strokeColor": "#FFFFFF", "strokeWidth": 1,
                "strokeVisible": False, "fauxBold": False,
                "bounds": {"width": 0, "height": 0},
            },
        }}]
        outer = copy.deepcopy({key: value for key, value in calls[0]["args"].items()
                               if key != "textDocument"})
        result = compact_graphic_text_documents(calls)
        self.assertIs(result, calls)
        self.assertEqual(tuple(result[0]["args"]["textDocument"]), GRAPHIC_TEXT_DOCUMENT_KEYS)
        self.assertEqual({key: value for key, value in result[0]["args"].items()
                          if key != "textDocument"}, outer)

    def test_other_tools_are_unchanged(self):
        calls = [{"tool": "insert_graphic_clip", "args": {"scale": 100}}]
        self.assertEqual(compact_graphic_text_documents(calls), calls)


if __name__ == "__main__":
    unittest.main()
