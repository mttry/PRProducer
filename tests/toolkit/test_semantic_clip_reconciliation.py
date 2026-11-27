import unittest

from semantic_case_annotation.pipeline import (
    match_track_clip_records,
    reconcile_source_track_clips,
    track_clip_inventory,
)


def sequence(alias, clips):
    return {
        "sequence_alias": alias,
        "sequence_name": "Example",
        "view": {"videoTracks": [{"index": 0, "clips": clips}]},
    }


def clip(alias, start, end, source="project-item:asset"):
    return {
        "alias": alias,
        "name": "Asset",
        "projectItemAlias": source,
        "startTimeSeconds": start,
        "endTimeSeconds": end,
    }


class SemanticClipReconciliationTests(unittest.TestCase):
    def test_same_node_one_frame_difference_is_not_recovered(self):
        source = sequence("sequence:s", [clip("clip:c", 49.733333, 54.733333)])
        clean = sequence("sequence:s", [clip("clip:c", 49.733333, 54.7)])
        result, report = reconcile_source_track_clips([clean], [source])
        clips = result[0]["view"]["videoTracks"][0]["clips"]
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["endTimeSeconds"], 54.7)
        self.assertEqual(report["recovered_track_clip_count"], 0)

    def test_same_node_larger_time_change_is_still_one_clip(self):
        source = sequence("sequence:s", [clip("clip:c", 0, 10)])
        clean = sequence("sequence:s", [clip("clip:c", 2, 4)])
        result, report = reconcile_source_track_clips([clean], [source])
        self.assertEqual(report["recovered_track_clip_count"], 0)
        self.assertEqual(len(track_clip_inventory(result[0]["view"])), 1)

    def test_different_node_same_slot_is_not_matched(self):
        source = sequence("sequence:s", [clip("clip:source", 0, 5, "project-item:one")])
        clean = sequence("sequence:s", [clip("clip:other", 0, 5, "project-item:two")])
        result, report = reconcile_source_track_clips([clean], [source])
        self.assertEqual(report["recovered_track_clip_count"], 1)
        self.assertEqual(len(track_clip_inventory(result[0]["view"])), 2)
        self.assertEqual(report["sequence_pairing"][0]["timeline_slot_matches"], 0)

    def test_reconstructed_node_id_can_match_same_content(self):
        source = sequence("sequence:s", [clip("clip:source", 0, 5)])
        clean = sequence("sequence:s", [clip("clip:reconstructed", 0, 5)])
        result, report = reconcile_source_track_clips([clean], [source])
        self.assertEqual(report["recovered_track_clip_count"], 0)
        self.assertEqual(len(track_clip_inventory(result[0]["view"])), 1)

    def test_recycled_node_id_does_not_override_asset_identity(self):
        source = sequence("sequence:s", [
            clip("clip:a", 0, 5, "project-item:black"),
            clip("clip:b", 0, 5, "project-item:smoke"),
        ])
        source["view"]["videoTracks"][0]["clips"][1]["name"] = "Smoke"
        clean = sequence("sequence:s", [
            clip("clip:b", 0, 5, "project-item:black"),
            clip("clip:c", 0, 5, "project-item:smoke"),
        ])
        clean["view"]["videoTracks"][0]["clips"][1]["name"] = "Smoke"
        source_records = track_clip_inventory(source["view"])
        clean_records = track_clip_inventory(clean["view"])
        missing, extra, matches = match_track_clip_records(source_records, clean_records)
        self.assertFalse(missing)
        self.assertFalse(extra)
        self.assertEqual({(source_records[m["source_index"]]["source_alias"],
                           clean_records[m["semantic_index"]]["source_alias"])
                          for m in matches},
                         {("clip:a", "clip:b"), ("clip:b", "clip:c")})

    def test_same_slot_same_source_but_different_name_is_not_matched(self):
        source = sequence("sequence:s", [clip("clip:one", 0, 5)])
        clean = sequence("sequence:s", [clip("clip:two", 0, 5)])
        clean["view"]["videoTracks"][0]["clips"][0]["name"] = "Different"
        result, report = reconcile_source_track_clips([clean], [source])
        self.assertEqual(report["recovered_track_clip_count"], 1)
        self.assertEqual(report["sequence_pairing"][0]["timeline_slot_matches"], 0)

    def test_missing_node_id_can_match_same_source_slot(self):
        source = track_clip_inventory(sequence("sequence:s", [clip("", 0, 5)])["view"])
        clean = track_clip_inventory(sequence("sequence:s", [clip("clip:c", 0, 5)])["view"])
        source[0]["source_alias"] = None
        missing, extra, matches = match_track_clip_records(source, clean)
        self.assertFalse(missing)
        self.assertFalse(extra)
        self.assertEqual(matches[0]["match_kind"], "exact")

    def test_real_overlap_of_different_nodes_remains_visible(self):
        source = sequence("sequence:s", [clip("clip:old", 0, 5), clip("clip:new", 4.1, 9)])
        clean = sequence("sequence:s", [clip("clip:old", 0, 5), clip("clip:new", 4.1, 9)])
        result, report = reconcile_source_track_clips([clean], [source])
        self.assertEqual(report["recovered_track_clip_count"], 0)
        self.assertEqual(len(track_clip_inventory(result[0]["view"])), 2)


if __name__ == "__main__":
    unittest.main()
