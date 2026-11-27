import unittest
import xml.etree.ElementTree as ET

from json_to_tool_calls import is_adjustment_layer_item, normalize_generated_item_type
from prproj_to_json import PrprojParser, is_native_adjustment_layer


class AdjustmentLayerExportTest(unittest.TestCase):
    def test_native_flag_does_not_depend_on_clip_name(self):
        clip = ET.fromstring(
            "<VideoClip><Name>In - Out</Name><AdjustmentLayer>true</AdjustmentLayer></VideoClip>"
        )
        self.assertTrue(is_native_adjustment_layer(clip))

    def test_name_alone_is_not_adjustment_semantics(self):
        clip = ET.fromstring(
            "<VideoClip><Name>Adjustment Layer Lookalike</Name><AdjustmentLayer>false</AdjustmentLayer></VideoClip>"
        )
        self.assertFalse(is_native_adjustment_layer(clip))
        item = {"name": "Adjustment Layer Lookalike"}
        self.assertFalse(is_adjustment_layer_item(item))
        self.assertEqual(normalize_generated_item_type(item), "generated_item")

    def test_native_clip_flag_promotes_shared_project_item(self):
        root = {
            "node_id": "root",
            "children": [
                {"node_id": "adjustment", "name": "Renamed"},
                {"node_id": "ordinary", "name": "Adjustment Layer Lookalike"},
            ],
        }
        sequences = [{
            "video_tracks": [{"clips": [
                {"is_adjustment_layer": True, "project_item": {"node_id": "adjustment"}},
                {"is_adjustment_layer": False, "project_item": {"node_id": "ordinary"}},
            ]}],
            "audio_tracks": [],
        }]
        PrprojParser.promote_native_adjustment_layer_project_items(root, sequences)
        self.assertEqual(root["children"][0]["generated_type"], "adjustment_layer")
        self.assertNotIn("generated_type", root["children"][1])
        self.assertEqual(
            sequences[0]["video_tracks"][0]["clips"][0]["project_item"]["generated_type"],
            "adjustment_layer",
        )


if __name__ == "__main__":
    unittest.main()
