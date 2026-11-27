from __future__ import annotations

import unittest

from prproj_to_json import infer_flatbuffer_style


class FlatbufferTextStyleTest(unittest.TestCase):
    def test_missing_font_index_uses_first_font_pool_entry(self) -> None:
        fonts = ["BebasNeueBold", "BebasNeueBook"]
        inferred = infer_flatbuffer_style(
            {"field_1": 134.0, "field_21": 20, "field_23": 20},
            fonts,
            fonts,
        )
        self.assertEqual(inferred["font_name"], "BebasNeueBold")
        self.assertEqual(inferred["font_size"], 134.0)
        self.assertEqual(inferred["fill_style_index"], 20)
        self.assertNotIn("fill_color", inferred)

    def test_explicit_font_index_selects_matching_pool_entry(self) -> None:
        fonts = ["BebasNeueBold", "BebasNeueBook"]
        inferred = infer_flatbuffer_style({"field_0": 1}, fonts, fonts)
        self.assertEqual(inferred["font_name"], "BebasNeueBook")

    def test_style_index_is_not_a_color(self) -> None:
        for index in (16, 20):
            with self.subTest(index=index):
                inferred = infer_flatbuffer_style(
                    {"field_21": index, "field_23": index}, [], []
                )
                self.assertEqual(inferred["fill_style_index"], index)
                self.assertTrue(inferred["fill_visible"])
                self.assertNotIn("fill_color", inferred)
                self.assertNotIn("fill_color_confidence", inferred)

    def test_separately_supported_fill_hint_is_preserved(self) -> None:
        inferred = infer_flatbuffer_style({"field_21": 8, "field_23": 20}, [], [])
        self.assertEqual(inferred["fill_color"], "#FFFFFF")
        self.assertEqual(inferred["fill_color_confidence"], "medium")


if __name__ == "__main__":
    unittest.main()
