from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from render_premiere_state_with_ffmpeg import (
    PremiereRenderer,
    decode_aemask_path,
    generated_text_style_value,
    text_transform_values,
)

from ffmpeg_online_rl_env import (
    FFmpegOnlineRLConfig,
    FFmpegOnlineRLEnvironment,
    RenderablePremiereState,
    empty_renderable_state,
    enforce_training_frame_count,
    prune_state_to_sequence_dependencies,
    render_args,
    repair_legacy_atomic_calls,
    training_media_profile,
    video_ssim,
)


def sample_state() -> dict:
    return {
        "project": {
            "name": "sample",
            "root_item": {
                "name": "root",
                "node_id": "root",
                "children": [
                    {
                        "name": "asset.png",
                        "node_id": "asset1",
                        "media_path": "/tmp/asset.png",
                        "is_sequence": False,
                        "children": [],
                    },
                    {
                        "name": "Main",
                        "node_id": "seq1",
                        "media_path": "",
                        "is_sequence": True,
                        "children": [],
                    },
                ],
            },
            "sequences": [
                {
                    "index": 0,
                    "name": "Main",
                    "sequence_id": "seq1",
                    "frame_size": {"width": 1920, "height": 1080},
                    "project_item": {"name": "Main", "node_id": "seq1", "is_sequence": True},
                    "video_tracks": [{"index": 0, "id": 1, "clips": []}],
                    "audio_tracks": [],
                }
            ],
        }
    }


class RenderablePremiereStateTest(unittest.TestCase):
    def test_environment_restores_implicit_create_bindings_before_ffmpeg_state(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state_path = root / "state.json"
            state_path.write_text(json.dumps(sample_state()), encoding="utf-8")
            environment = FFmpegOnlineRLEnvironment(
                FFmpegOnlineRLConfig(
                    state_json=state_path,
                    sequence="seq1",
                    media_root=root,
                    output_dir=root / "out",
                    dry_run=True,
                )
            )
            result = environment.step(
                {
                    "toolCalls": [
                        {
                            "tool": "create_clip_from_project_item",
                            "args": {
                                "name": "asset.png",
                                "trackType": "video",
                                "trackIndex": 0,
                                "startTimeSeconds": 0,
                                "sourceInSeconds": 0,
                                "sourceOutSeconds": 1,
                            },
                        },
                        {
                            "tool": "set_clip_opacity",
                            "args": {"clipAlias": "clip:new1", "opacity": 70},
                        },
                    ]
                },
                default_sequence_alias="sequence:seq1",
                default_project_item_alias="project-item:asset1",
                render_observation=False,
            )
            self.assertEqual(result["appliedCalls"], 3)
            self.assertNotIn("clip:new1", environment.state.clips_by_alias)
            clip = next(iter(environment.state.clips_by_alias.values()))
            self.assertEqual(clip["project_item"]["node_id"], "asset1")

    def test_insert_followups_cannot_modify_an_existing_clip(self) -> None:
        from implicit_tool_call_bindings import complete_implicit_create_bindings

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state_path = root / "state.json"
            state_path.write_text(json.dumps(sample_state()), encoding="utf-8")
            environment = FFmpegOnlineRLEnvironment(
                FFmpegOnlineRLConfig(
                    state_json=state_path,
                    sequence="seq1",
                    media_root=root,
                    output_dir=root / "out",
                    dry_run=True,
                )
            )
            create = {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:existing",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "startTimeSeconds": 0,
                    "sourceInSeconds": 0,
                    "sourceOutSeconds": 1,
                },
            }
            environment.state.apply_call(create)
            action = [
                {**create, "args": {**create["args"], "startTimeSeconds": 2}},
                {"tool": "set_clip_opacity", "args": {"clipAlias": "clip:existing", "opacity": 70}},
            ]
            first = complete_implicit_create_bindings(
                action,
                existing_clip_aliases=environment.state.clips_by_alias,
                bind_insert_to_new_clip=True,
            )
            second = complete_implicit_create_bindings(
                first,
                existing_clip_aliases=environment.state.clips_by_alias,
                bind_insert_to_new_clip=True,
            )
            self.assertEqual(first, second)
            result = environment.step(
                {"toolCalls": first},
                render_observation=False,
            )
            self.assertEqual(result["ignoredCalls"], 0)
            self.assertEqual(len(environment.state.clips_by_alias), 2)
            self.assertEqual(environment.state.clips_by_alias["clip:existing"]["components"], [])
            new_alias = first[0]["args"]["clipAlias"]
            self.assertIn(new_alias, environment.state.clips_by_alias)
            self.assertNotEqual(new_alias, "clip:existing")
            opacity = next(
                component
                for component in environment.state.clips_by_alias[new_alias]["components"]
                if component["display_name"] == "Opacity"
            )
            self.assertEqual(opacity["properties"][0]["value"], 70)

    def test_insert_binding_uses_step_source_not_predicted_aliases(self) -> None:
        from implicit_tool_call_bindings import complete_implicit_create_bindings

        def action(predicted_clip: str, predicted_source: str) -> list[dict]:
            return [
                {"tool": "create_clip_from_project_item", "args": {
                    "clipAlias": predicted_clip,
                    "sequenceAlias": "sequence:wrong",
                    "projectItemAlias": predicted_source,
                    "trackType": "video", "trackIndex": 2,
                    "startTimeSeconds": 0, "sourceInSeconds": 0,
                    "sourceOutSeconds": 2,
                }},
                {"tool": "set_clip_motion", "args": {
                    "clipAlias": predicted_clip, "scale": 75,
                }},
            ]

        expected = complete_implicit_create_bindings(
            action("clip:old", "project-item:wrong"),
            default_sequence_alias="sequence:seq1",
            default_project_item_alias="project-item:asset1",
            existing_clip_aliases={"clip:old"},
            bind_insert_to_new_clip=True,
        )
        alternate = complete_implicit_create_bindings(
            action("clip:other", "project-item:another"),
            default_sequence_alias="sequence:seq1",
            default_project_item_alias="project-item:asset1",
            existing_clip_aliases={"clip:old"},
            bind_insert_to_new_clip=True,
        )
        self.assertEqual(expected, alternate)
        self.assertEqual(expected[0]["args"]["sequenceAlias"], "sequence:seq1")
        self.assertEqual(expected[0]["args"]["projectItemAlias"], "project-item:asset1")
        self.assertNotEqual(expected[0]["args"]["clipAlias"], "clip:old")
        self.assertEqual(expected[1]["args"]["clipAlias"], expected[0]["args"]["clipAlias"])

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state_path = root / "state.json"
            state_path.write_text(json.dumps(sample_state()), encoding="utf-8")
            environment = FFmpegOnlineRLEnvironment(
                FFmpegOnlineRLConfig(
                    state_json=state_path,
                    sequence="seq1",
                    media_root=root,
                    output_dir=root / "out",
                    dry_run=True,
                )
            )
            result = environment.step(
                {"toolCalls": action("clip:old", "project-item:wrong")},
                default_sequence_alias="sequence:seq1",
                default_project_item_alias="project-item:asset1",
                render_observation=False,
            )
            self.assertEqual(result["ignoredCalls"], 0)
            self.assertGreaterEqual(result["appliedCalls"], 2)
            clip = environment.state.clips_by_alias[expected[0]["args"]["clipAlias"]]
            self.assertEqual(clip["project_item"]["node_id"], "asset1")
            self.assertEqual(clip["components"][0]["properties"][1]["value"], 75)

    def test_decoded_generated_text_style_fields_take_precedence(self) -> None:
        source = {
            "font_name": "Lato-Bold",
            "fill_color": "#E29550",
            "style": {
                "font_name": {"value": "sans-serif"},
                "fill_color": {"value": "#FFFFFF"},
            },
        }
        self.assertEqual(
            generated_text_style_value(source, "font_name", "fallback"),
            "Lato-Bold",
        )
        self.assertEqual(
            generated_text_style_value(source, "fill_color", "#000000"),
            "#E29550",
        )

    def test_online_renderer_supplies_nested_alpha_default(self) -> None:
        config = FFmpegOnlineRLConfig(
            state_json=Path("/tmp/state.json"),
            sequence="sequence:seq1",
            media_root=Path("/tmp/media"),
            output_dir=Path("/tmp/output"),
        )
        args = render_args(config, config.state_json, config.output_dir, config.sequence)
        self.assertFalse(args.nested_prerender_black_alpha)
        self.assertTrue(args.prefer_decoded_internal_titles)

    def test_text_transform_uses_explicit_opacity_index_not_anchor_offset(self) -> None:
        position, scale, opacity = text_transform_values(
            {
                "properties": [
                    {"index": 2, "value": [-0.23858845233917, 0.38917407393456]},
                    {"index": 4, "value": 100},
                    {"index": 5, "value": False},
                    {"index": 6, "value": 0},
                    {"index": 7, "value": 73},
                    {"index": 8, "value": [-0.47700500488281, 0]},
                ]
            }
        )
        self.assertEqual(position, [-0.23858845233917, 0.38917407393456])
        self.assertEqual(scale, 100.0)
        self.assertEqual(opacity, 73.0)

    def test_core_reset_preserves_non_target_nested_sequences(self) -> None:
        state = sample_state()
        nested = copy.deepcopy(state["project"]["sequences"][0])
        nested["name"] = "Nested"
        nested["sequence_id"] = "seq2"
        nested["project_item"] = {"name": "Nested", "node_id": "seq2", "is_sequence": True}
        nested["video_tracks"][0]["clips"] = [{"name": "kept", "node_id": "kept"}]
        state["project"]["sequences"].append(nested)
        state["project"]["sequences"][0]["video_tracks"][0]["clips"] = [
            {"name": "removed", "node_id": "removed"}
        ]
        reset = empty_renderable_state(state, empty_sequences={"sequence:seq1"})
        self.assertEqual(reset["project"]["sequences"][0]["video_tracks"][0]["clips"], [])
        self.assertEqual(
            reset["project"]["sequences"][1]["video_tracks"][0]["clips"][0]["name"],
            "kept",
        )

    def test_render_state_pruning_keeps_transitive_nested_sequence(self) -> None:
        state = sample_state()
        child = copy.deepcopy(state["project"]["sequences"][0])
        child["name"] = "Nested"
        child["sequence_id"] = "seq2"
        child["project_item"] = {"name": "Nested", "node_id": "seq2", "is_sequence": True}
        unrelated = copy.deepcopy(child)
        unrelated["name"] = "Unused"
        unrelated["sequence_id"] = "seq3"
        unrelated["project_item"] = {"name": "Unused", "node_id": "seq3", "is_sequence": True}
        state["project"]["sequences"][0]["video_tracks"][0]["clips"] = [
            {
                "name": "Nested",
                "project_item": {"name": "Nested", "node_id": "seq2", "is_sequence": True},
            }
        ]
        state["project"]["sequences"].extend([child, unrelated])
        pruned = prune_state_to_sequence_dependencies(state, "sequence:seq1")
        self.assertEqual(
            [sequence["name"] for sequence in pruned["project"]["sequences"]],
            ["Main", "Nested"],
        )

    def test_clip_motion_opacity_and_keyframes_are_renderable(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        calls = [
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "startTimeSeconds": 1,
                    "sourceInSeconds": 0,
                    "sourceOutSeconds": 4,
                },
            },
            {
                "tool": "set_clip_motion",
                "args": {
                    "clipAlias": "clip:new1",
                    "position": [0.25, 0.75],
                    "scale": 50,
                    "rotation": 15,
                    "anchorPoint": [0.1, 0.2],
                    "cropLeft": 10,
                    "keyframesByProperty": {
                        "position": [
                            {"timeSeconds": 0, "value": [0.25, 0.75], "interpolation": "5"},
                            {"timeSeconds": 2, "value": [0.5, 0.5], "interpolation": "5"},
                        ]
                    },
                },
            },
            {
                "tool": "set_clip_opacity",
                "args": {"clipAlias": "clip:new1", "opacity": 70, "blendMode": "normal"},
            },
        ]
        self.assertEqual(state.apply_calls(calls), (3, 0))
        clip = state.clips_by_alias["clip:new1"]
        self.assertEqual(clip["start"]["seconds"], 1.0)
        self.assertEqual(clip["end"]["seconds"], 5.0)
        motion, opacity = clip["components"]
        self.assertEqual(motion["match_name"], "AE.ADBE Motion")
        self.assertEqual(motion["properties"][0]["keyframes"][1]["time"]["seconds"], 2.0)
        self.assertEqual(motion["properties"][4]["value"], 15)
        self.assertEqual(motion["properties"][7]["value"], 10)
        self.assertEqual(opacity["properties"][1]["value"], 18)

    def test_graphic_text_builds_renderer_text_component(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        calls = [
            {
                "tool": "insert_graphic_clip",
                "args": {
                    "clipAlias": "clip:text1",
                    "sequenceAlias": "sequence:seq1",
                    "trackIndex": 1,
                    "startTimeSeconds": 0,
                    "durationSeconds": 3,
                },
            },
            {
                "tool": "add_graphic_text_layer",
                "args": {
                    "clipAlias": "clip:text1",
                    "componentAlias": "component:text1",
                    "textDocument": {
                        "text": "hello",
                        "fontName": "sans-serif",
                        "fontSize": 80,
                        "fillColor": "#FF0000",
                        "alignment": "center",
                    },
                    "position": [0.5, 0.5],
                },
            },
        ]
        self.assertEqual(state.apply_calls(calls), (2, 0))
        component = state.clips_by_alias["clip:text1"]["components"][0]
        self.assertEqual(component["match_name"], "AE.ADBE Text")
        source = component["properties"][0]["value"]
        self.assertEqual(source["text"], "hello")
        self.assertEqual(source["style"]["fill_color"]["value"], "#FF0000")

    def test_implicit_graphic_insert_restores_runtime_aliases(self) -> None:
        from implicit_tool_call_bindings import complete_implicit_create_bindings

        state = RenderablePremiereState(sample_state(), empty=True)
        calls = complete_implicit_create_bindings([
            {"tool": "insert_graphic_clip", "args": {
                "trackIndex": 0, "startTimeSeconds": 0,
                "durationSeconds": 2, "name": "Graphic"}},
            {"tool": "add_graphic_text_layer", "args": {
                "textDocument": {"text": "hello", "fillColor": "#FF0000"}}},
        ], default_sequence_alias="sequence:seq1")
        self.assertEqual(state.apply_calls(calls), (2, 0))
        clip_alias = calls[0]["args"]["clipAlias"]
        self.assertEqual(calls[1]["args"]["clipAlias"], clip_alias)
        self.assertEqual(calls[0]["args"]["sequenceAlias"], "sequence:seq1")
        self.assertEqual(state.clips_by_alias[clip_alias]["components"][0]
                         ["properties"][0]["value"]["style"]["fill_color"]["value"], "#FF0000")

    def test_graphic_text_preserves_inline_position_keyframes(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        calls = [
            {
                "tool": "insert_graphic_clip",
                "args": {
                    "clipAlias": "clip:text1",
                    "sequenceAlias": "sequence:seq1",
                    "trackIndex": 1,
                    "startTimeSeconds": 0,
                    "durationSeconds": 3,
                },
            },
            {
                "tool": "add_graphic_text_layer",
                "args": {
                    "clipAlias": "clip:text1",
                    "textDocument": {"text": "moving"},
                    "position": {
                        "timeSeconds": [0, 1, 2],
                        "values": [[0.2, 0.5], [0.5, 0.5], [0.8, 0.5]],
                        "interpolation": "0",
                    },
                },
            },
        ]

        self.assertEqual(state.apply_calls(calls), (2, 0))
        transform = state.clips_by_alias["clip:text1"]["components"][0]["properties"][1]
        position = next(prop for prop in transform["properties"] if prop["index"] == 2)
        self.assertEqual([frame["value"] for frame in position["keyframes"]], [
            [0.2, 0.5], [0.5, 0.5], [0.8, 0.5],
        ])
        self.assertEqual(position["keyframes"][1]["time"]["seconds"], 1.0)

    def test_insert_graphic_clip_gets_renderable_generated_project_item(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        applied = state.apply_call(
            {
                "tool": "insert_graphic_clip",
                "args": {
                    "clipAlias": "clip:shape1",
                    "sequenceAlias": "sequence:seq1",
                    "sourceProjectItemAlias": "project-item:new-shape",
                    "trackIndex": 0,
                    "startTimeSeconds": 0,
                    "durationSeconds": 1,
                    "name": "Shape",
                },
            }
        )
        self.assertTrue(applied)
        project_item = state.clips_by_alias["clip:shape1"]["project_item"]
        self.assertEqual(project_item["node_id"], "new-shape")
        self.assertEqual(project_item["generated_type"], "graphic_generated_item")

    def test_rich_clip_project_item_wins_over_shallow_tree_item(self) -> None:
        payload = sample_state()
        payload["project"]["sequences"][0]["video_tracks"][0]["clips"] = [
            {
                "name": "Generated",
                "node_id": "old-clip",
                "project_item": {
                    "name": "Generated",
                    "node_id": "asset1",
                    "media_path": "",
                    "generated_type": "graphic_generated_item",
                    "generated_components": [{"match_name": "AE.ADBE Shape"}],
                },
            }
        ]
        state = RenderablePremiereState(payload, empty=False)
        project_item = state.project_items_by_alias["project-item:asset1"]
        self.assertEqual(project_item["generated_type"], "graphic_generated_item")
        self.assertEqual(len(project_item["generated_components"]), 1)

    def test_legacy_matte_display_track_is_recovered(self) -> None:
        original = [
            {
                "tool": "apply_clip_component_snapshot",
                "args": {
                    "clipAlias": "clip:a",
                    "componentSnapshot": {
                        "matchName": "AE.ADBE Legacy Key Track Matte",
                        "properties": [{"value": 5}, {"value": 0}, {"value": False}],
                    },
                },
            }
        ]
        atomic = [
            {
                "tool": "apply_track_matte_component",
                "args": {"clipAlias": "clip:a", "matteVideoTrackIndex": None},
            }
        ]
        repaired = repair_legacy_atomic_calls(original, atomic)
        self.assertEqual(repaired[0]["args"]["matteVideoTrackIndex"], 4)
        self.assertIsNone(atomic[0]["args"]["matteVideoTrackIndex"])

    def test_typed_effect_keeps_canonical_component_when_renderer_may_skip_it(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        state.apply_call(
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "durationSeconds": 1,
                },
            }
        )
        applied = state.apply_call(
            {
                "tool": "apply_wave_warp_effect",
                "args": {
                    "clipAlias": "clip:new1",
                    "componentAlias": "component:wave",
                    "waveHeight": 30,
                },
            }
        )
        self.assertTrue(applied)
        component = state.components_by_alias["component:wave"]
        self.assertEqual(component["match_name"], "AE.ADBE Wave Warp")
        self.assertEqual(component["display_name"], "Wave Warp")
        self.assertEqual(component["properties"][0]["value"], 30)

    def test_unknown_effect_tool_remains_opaque(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        state.apply_call(
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "durationSeconds": 1,
                },
            }
        )
        state.apply_call(
            {
                "tool": "apply_not_a_real_effect",
                "args": {"clipAlias": "clip:new1", "componentAlias": "component:unknown"},
            }
        )
        self.assertEqual(
            state.components_by_alias["component:unknown"]["match_name"],
            "ONLINE.UNSUPPORTED.apply_not_a_real_effect",
        )

    def test_set_matte_builds_premiere_property_indices(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        state.apply_call(
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "durationSeconds": 1,
                },
            }
        )
        applied = state.apply_call(
            {
                "tool": "apply_set_matte_effect",
                "args": {
                    "clipAlias": "clip:new1",
                    "componentAlias": "component:matte",
                    "matteReference": 3,
                    "useForMatte": 2,
                    "ifLayerSizesDiffer": True,
                },
            }
        )
        self.assertTrue(applied)
        component = state.components_by_alias["component:matte"]
        self.assertEqual(component["match_name"], "AE.ADBE Set Matte2")
        self.assertEqual(
            [(item["index"], item["value"]) for item in component["properties"]],
            [(0, 3), (1, 2), (3, True)],
        )

    def test_track_matte_keeps_online_zero_based_index_when_track_id_collides(self) -> None:
        payload = sample_state()
        payload["project"]["sequences"][0]["video_tracks"] = [
            {"index": index, "id": track_id, "clips": []}
            for index, track_id in enumerate([1, 2, 3, 7, 10, 11, 12])
        ]
        state = RenderablePremiereState(payload, empty=False)
        target = {
            "name": "target", "node_id": "target", "components": []
        }
        state.sequences_by_alias["sequence:seq1"]["video_tracks"][5]["clips"].append(target)
        state.clips_by_alias["clip:target"] = target
        self.assertTrue(state.apply_call({
            "tool": "apply_track_matte_component",
            "args": {
                "clipAlias": "clip:target",
                "componentAlias": "component:matte",
                "matteVideoTrackIndex": 6,
                "compositeUsing": "matte_alpha",
                "reverse": False,
            },
        }))
        component = state.components_by_alias["component:matte"]
        matte_prop = component["properties"][0]
        self.assertEqual(matte_prop["value"], 6)
        self.assertEqual(matte_prop["value_semantics"], "zero_based_track_index")

        renderer = object.__new__(PremiereRenderer)
        renderer.warn = lambda *args, **kwargs: None
        resolved = renderer.track_matte(
            state.sequences_by_alias["sequence:seq1"], target, "test"
        )
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved[0], 6)

    def test_track_matte_mask_follows_consumer_motion(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.warn = lambda *args, **kwargs: None
        clip = {
            "components": [{
                "match_name": "AE.ADBE Motion",
                "properties": [
                    {"index": 0, "value": [0.6, 0.5], "keyframes": [
                        {"time": {"seconds": 0}, "value": [0.6, 0.5]},
                        {"time": {"seconds": 1}, "value": [0.5, 0.5]},
                    ]},
                    {"index": 1, "value": 100},
                    {"index": 3, "value": True},
                    {"index": 4, "value": 0},
                    {"index": 5, "value": [0.5, 0.5]},
                ],
            }],
        }
        filters = ["[0:v]drawbox=x=20:y=40:w=20:h=20:color=white:t=fill,format=gray[mask]"]
        output = renderer.transform_track_matte_with_consumer_motion(
            "mask", clip, 100, 100, filters, "test_matte", "test"
        )
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "color=black:s=100x100:r=1:d=2", "-filter_complex", ";".join(filters),
                "-map", f"[{output}]", "-frames:v", "2", "-f", "rawvideo",
                "-pix_fmt", "gray", "-",
            ],
            check=True, capture_output=True,
        )
        self.assertEqual(len(result.stdout), 2 * 100 * 100)
        self.assertLess(result.stdout[50 * 100 + 25], 10)
        self.assertGreater(result.stdout[50 * 100 + 45], 245)
        self.assertGreater(result.stdout[100 * 100 + 50 * 100 + 25], 245)
        self.assertLess(result.stdout[100 * 100 + 50 * 100 + 45], 10)

    def test_static_opacity_ellipse_mask_is_decoded_and_applied(self) -> None:
        encoded = (
            "MmNpbgIAAAABAAAABAAAAAEAAAA0M/s+AACAPkawjz4AAIA+EFszPwAAgD4BAAAA"
            "AQAAAO/uXj8AAAA/7+5eP7xOuT7v7l4/olgjPwEAAAABAAAANDP7PgAAQD8QWzM/"
            "AABAP0awjz4AAEA/AQAAAAEAAAAiIuI9AAAAPyIi4j2iWCM/IiLiPbxOuT4BAAAA"
        )
        vertices = decode_aemask_path({"raw_base64": encoded})
        self.assertIsNotNone(vertices)
        self.assertEqual(len(vertices), 4)
        self.assertAlmostEqual(vertices[0]["anchor"][0], 0.490625, places=6)

        clip = {
            "frame_size": {"width": 1920, "height": 1080},
            "components": [
                {
                    "match_name": "AE.ADBE Opacity",
                    "properties": [],
                    "subcomponents": [
                        {
                            "match_name": "AE.ADBE AEMask",
                            "properties": [
                                {"index": 7, "value": {"raw_base64": encoded}},
                                {"index": 8, "value": 460.218475341797},
                                {
                                    "index": 2,
                                    "properties": [
                                        {"index": 10, "value": 186.200500488281},
                                        {"index": 11, "value": True},
                                        {"index": 12, "value": 2},
                                    ],
                                },
                            ],
                        }
                    ],
                }
            ],
        }
        renderer = object.__new__(PremiereRenderer)
        renderer.warn = lambda *args, **kwargs: None
        recorded = []
        renderer.record_effect = lambda *args, **kwargs: recorded.append((args, kwargs))
        filters: list[str] = []
        result = renderer.apply_opacity_masks(
            "source", clip, filters, "clip", "Main/V5/Vignette", 640, 360
        )
        self.assertEqual(result, "clip_opacity_mask")
        self.assertIn("1-((max(0,min(1", filters[0])
        self.assertEqual(recorded[0][1]["adapter"], "static_elliptical_opacity_mask")

    def test_keyframed_only_opacity_mask_path_is_decoded(self) -> None:
        encoded = (
            "MmNpbgIAAAABAAAABAAAAAEAAAA0M/s+AACAPkawjz4AAIA+EFszPwAAgD4BAAAA"
            "AQAAAO/uXj8AAAA/7+5eP7xOuT7v7l4/olgjPwEAAAABAAAANDP7PgAAQD8QWzM/"
            "AABAP0awjz4AAEA/AQAAAAEAAAAiIuI9AAAAPyIi4j2iWCM/IiLiPbxOuT4BAAAA"
        )
        clip = {
            "frame_size": {"width": 1920, "height": 1080},
            "components": [{
                "match_name": "AE.ADBE Opacity",
                "properties": [],
                "subcomponents": [{
                    "match_name": "AE.ADBE AEMask",
                    "properties": [{
                        "index": 7,
                        "keyframes": [
                            {"time": {"seconds": 0}, "value": {"raw_base64": encoded}},
                            {"time": {"seconds": 1}, "value": {"raw_base64": encoded}},
                        ],
                    }],
                }],
            }],
        }
        renderer = object.__new__(PremiereRenderer)
        renderer.args = type("Args", (), {"fps": 15})()
        renderer.warn = lambda *args, **kwargs: None
        recorded = []
        renderer.record_effect = lambda *args, **kwargs: recorded.append((args, kwargs))
        renderer.interpolation_expr = lambda *args, vector_index=None, **kwargs: (
            ["0.4", "0.6", "0.3", "0.7"][vector_index]
        )
        filters: list[str] = []
        result = renderer.apply_opacity_masks(
            "source", clip, filters, "clip", "Frame/V1/Shot", 640, 360
        )
        self.assertEqual(result, "clip_opacity_mask")
        self.assertEqual(recorded[0][1]["adapter"], "animated_elliptical_opacity_mask")

    def test_localized_shifted_opacity_mask_controls_are_applied(self) -> None:
        encoded = (
            "MmNpbgIAAAABAAAABAAAAAEAAAA0M/s+AACAPkawjz4AAIA+EFszPwAAgD4BAAAA"
            "AQAAAO/uXj8AAAA/7+5eP7xOuT7v7l4/olgjPwEAAAABAAAANDP7PgAAQD8QWzM/"
            "AABAP0awjz4AAEA/AQAAAAEAAAAiIuI9AAAAPyIi4j2iWCM/IiLiPbxOuT4BAAAA"
        )
        clip = {
            "frame_size": {"width": 1920, "height": 1080},
            "components": [{
                "match_name": "AE.ADBE Opacity",
                "properties": [],
                "subcomponents": [{
                    "match_name": "AE.ADBE AEMask",
                    "properties": [
                        {"index": 5, "value": {"raw_base64": encoded}},
                        {"index": 6, "value": 338.0},
                        {"index": 2, "properties": [
                            {"index": 8, "value": 0.0},
                            {"index": 9, "value": True},
                            {"index": 10, "value": 2},
                        ]},
                    ],
                    "internal_properties": [{"index": 7, "value": 45.0}],
                }],
            }],
        }
        renderer = object.__new__(PremiereRenderer)
        renderer.warn = lambda *args, **kwargs: None
        renderer.record_effect = lambda *args, **kwargs: None
        filters = []
        renderer.apply_opacity_masks(
            "source", clip, filters, "clip", "Bg/V4/ven", 640, 360
        )
        self.assertIn("1-((max(0,min(1", filters[0])
        self.assertIn(")*0.45", filters[0])
        self.assertIn("225.333333", filters[0])

    def test_renamed_adjustment_layer_is_not_treated_as_solid_color_matte(self) -> None:
        clip = {
            "name": "Logo Colorize",
            "project_item": {
                "name": "Logo Colorize",
                "generated_type": "color_matte",
                "media_path": "",
                "is_sequence": False,
            },
            "components": [
                {"match_name": "AE.ADBE Opacity", "properties": []},
                {"match_name": "AE.ADBE Motion", "properties": []},
                {"match_name": "AE.ADBE Tint", "properties": []},
            ],
        }
        self.assertFalse(PremiereRenderer.is_adjustment_layer_clip(clip))
        clip["_renderer_pr_adjustment_layer"] = True
        self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(clip))

        clip["components"][0]["subcomponents"] = [
            {"match_name": "AE.ADBE AEMask", "properties": []}
        ]
        self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(clip))

    def test_transform_decodes_compact_keyframe_columns(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        state.apply_call(
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "durationSeconds": 2,
                },
            }
        )
        applied = state.apply_call(
            {
                "tool": "apply_transform_effect",
                "args": {
                    "clipAlias": "clip:new1",
                    "componentAlias": "component:transform",
                    "variant": "geometry2",
                    "position": [0.5, 0.5],
                    "sampling": "bilinear",
                    "keyframesByProperty": {
                        "position": {
                            "timeSeconds": [0, 1],
                            "values": [[0.25, 0.5], [0.5, 0.5]],
                            "interpolation": "5",
                            "inVelocity": [0.1, 0.0],
                        }
                    },
                },
            }
        )
        self.assertTrue(applied)
        component = state.components_by_alias["component:transform"]
        self.assertEqual(component["match_name"], "AE.ADBE Geometry2")
        self.assertEqual([item["index"] for item in component["properties"]], [0, 1, 3, 4, 5, 6, 7, 8, 10, 11])
        position = component["properties"][1]
        self.assertEqual(position["keyframes"][1]["time"]["seconds"], 1.0)
        self.assertEqual(position["keyframes"][0]["value"], [0.25, 0.5])
        self.assertEqual(position["keyframes"][0]["curve"]["in_velocity"], 0.1)
        self.assertEqual(component["properties"][-1]["value"], 0)

    def test_typed_effect_preserves_component_index_from_internal_alias(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        self.assertTrue(state.apply_call({
            "tool": "create_clip_from_project_item",
            "args": {
                "clipAlias": "clip:new1",
                "sequenceAlias": "sequence:seq1",
                "projectItemAlias": "project-item:asset1",
                "trackType": "video",
                "trackIndex": 0,
                "durationSeconds": 2,
            },
        }))
        self.assertTrue(state.apply_call({
            "tool": "apply_crop_effect",
            "args": {
                "clipAlias": "clip:new1",
                "componentAlias": "component:clip_new1:2:AE.ADBE_AECrop",
                "right": 65,
            },
        }))
        self.assertTrue(state.apply_call({
            "tool": "apply_transform_effect",
            "args": {
                "clipAlias": "clip:new1",
                "componentAlias": "component:clip_new1:3:AE.ADBE_Geometry",
                "variant": "geometry",
            },
        }))
        components = state.clips_by_alias["clip:new1"]["components"]
        self.assertEqual(
            [(item["match_name"], item["index"]) for item in components],
            [("AE.ADBE AECrop", 2), ("AE.ADBE Geometry", 3)],
        )

    def test_typed_effect_rejects_non_object_keyframes_without_crashing(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        self.assertTrue(
            state.apply_call(
                {
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "clipAlias": "clip:new1",
                        "sequenceAlias": "sequence:seq1",
                        "projectItemAlias": "project-item:asset1",
                        "trackType": "video",
                        "trackIndex": 0,
                        "durationSeconds": 2,
                    },
                }
            )
        )
        applied = state.apply_call(
            {
                "tool": "apply_transform_effect",
                "args": {
                    "clipAlias": "clip:new1",
                    "componentAlias": "component:transform",
                    "keyframesByProperty": "not-an-object",
                },
            }
        )
        self.assertFalse(applied)
        self.assertNotIn("component:transform", state.components_by_alias)
        self.assertIn(
            {
                "tool": "apply_transform_effect",
                "reason": "invalid_keyframes_by_property",
            },
            state.ignored_reasons,
        )

    def test_training_profile_preserves_ratio_within_pixel_budgets(self) -> None:
        state = sample_state()
        sequence = state["project"]["sequences"][0]
        sequence["frame_size"] = {"width": 3840, "height": 2160}
        sequence["video_tracks"][0]["clips"] = [
            {"end": {"seconds": 7.007}, "disabled": False}
        ]
        config = FFmpegOnlineRLConfig(
            state_json=Path("state.json"),
            sequence="Main",
            media_root=Path("media"),
            output_dir=Path("output"),
            training_profile=True,
        )
        profile = training_media_profile(state, "Main", config)
        self.assertEqual(profile["samplingFPS"], 1.0)
        self.assertEqual(profile["renderFPS"], 1.0)
        self.assertEqual(profile["sampledFrames"], 7)
        self.assertEqual(profile["outputDimensions"], [416, 234])
        self.assertGreaterEqual(profile["perFramePixels"], 37_632)
        self.assertLessEqual(profile["perFramePixels"], 99_568)
        self.assertLessEqual(profile["sampledTotalPixels"], 5_880_000)

        sequence["video_tracks"][0]["clips"][0]["end"]["seconds"] = 120
        long_profile = training_media_profile(state, "Main", config)
        self.assertEqual(long_profile["sampledFrames"], 64)
        self.assertAlmostEqual(long_profile["renderFPS"], 64 / 120)
        self.assertLessEqual(long_profile["perFramePixels"], 5_880_000 // 64)
        self.assertLessEqual(long_profile["sampledTotalPixels"], 5_880_000)

        sequence["video_tracks"][0]["clips"][0]["end"]["seconds"] = 2
        short_profile = training_media_profile(state, "Main", config)
        self.assertEqual(short_profile["sampledFrames"], 4)
        self.assertEqual(short_profile["renderFPS"], 2.0)

        sequence["frame_size"] = {"width": 1080, "height": 1920}
        sequence["video_tracks"][0]["clips"][0]["end"]["seconds"] = 7.007
        vertical_profile = training_media_profile(state, "Main", config)
        self.assertEqual(vertical_profile["sourceDimensions"], [1080, 1920])
        self.assertEqual(vertical_profile["outputDimensions"], [234, 416])
        self.assertEqual(vertical_profile["perFramePixels"], 97_344)

        # A relatively-prime source ratio must not fall below the lower pixel
        # budget merely because its next exact even multiple is too large.
        sequence["frame_size"] = {"width": 710, "height": 960}
        coprime_profile = training_media_profile(state, "Main", config)
        self.assertGreaterEqual(coprime_profile["perFramePixels"], 37_632)
        self.assertLessEqual(coprime_profile["perFramePixels"], 99_568)
        fitted_width, fitted_height = coprime_profile["outputDimensions"]
        self.assertLess(abs(fitted_width / fitted_height - 710 / 960), 0.01)

        sequence["frame_size"] = {"width": 1080, "height": 1920}

        sequence["video_tracks"][0]["clips"][0]["end"]["seconds"] = 3.5035
        fractional_short_profile = training_media_profile(state, "Main", config)
        self.assertEqual(fractional_short_profile["requestedFramesAtSamplingFPS"], 3)
        self.assertEqual(fractional_short_profile["sampledFrames"], 4)
        self.assertAlmostEqual(
            fractional_short_profile["renderFPS"],
            4 / 3.5035,
        )

        alias_profile = training_media_profile(state, "sequence:seq1", config)
        self.assertEqual(alias_profile["sourceDimensions"], [1080, 1920])


    def test_ensure_effect_applies_inline_properties_in_one_call(self) -> None:
        state = RenderablePremiereState(sample_state(), empty=True)
        calls = [
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:new1",
                    "sequenceAlias": "sequence:seq1",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "video",
                    "trackIndex": 0,
                    "startTimeSeconds": 0,
                    "sourceInSeconds": 0,
                    "sourceOutSeconds": 2,
                },
            },
            {
                "tool": "ensure_clip_effect",
                "args": {
                    "clipAlias": "clip:new1",
                    "matchName": "AE.ADBE Alpha Glow",
                    "displayName": "Alpha Glow",
                    "Glow": 12,
                    "Brightness": 90,
                },
            },
        ]
        self.assertEqual(state.apply_calls(calls), (2, 0))
        component = state.clips_by_alias["clip:new1"]["components"][0]
        self.assertEqual(component["match_name"], "AE.ADBE Alpha Glow")
        self.assertEqual(
            {item["display_name"]: item["value"] for item in component["properties"]},
            {"Glow": 12, "Brightness": 90},
        )


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
class VisualRewardTest(unittest.TestCase):
    def test_training_profile_frame_count_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "three-frames.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x180:r=4",
                    "-frames:v",
                    "3",
                    "-pix_fmt",
                    "yuv420p",
                    str(video),
                ],
                check=True,
            )
            result = enforce_training_frame_count(
                video,
                expected_frames=4,
                fps=4.0,
                ffmpeg="ffmpeg",
                ffprobe="ffprobe",
                preset="veryfast",
                crf=23,
            )
            self.assertTrue(result["applied"])
            self.assertEqual(result["framesBefore"], 3)
            self.assertEqual(result["framesAfter"], 4)

    def test_identical_video_has_unit_ssim(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "sample.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=320x180:r=8:d=1",
                    "-pix_fmt",
                    "yuv420p",
                    str(video),
                ],
                check=True,
            )
            result = video_ssim(video, video, width=160, fps=4)
            self.assertIsNone(result.get("error"))
            self.assertAlmostEqual(result["score"], 1.0, places=6)

    def test_local_color_metric_detects_small_wrong_color(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / "red.mp4", Path(temporary) / "blue.mp4"]
            for path, color in zip(paths, ("red", "blue")):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        (
                            "color=c=black:s=320x180:r=8:d=1,"
                            f"drawbox=x=140:y=70:w=40:h=40:color={color}:t=fill"
                        ),
                        "-pix_fmt",
                        "yuv420p",
                        str(path),
                    ],
                    check=True,
                )
            result = video_ssim(paths[0], paths[1], width=160, fps=4)
            self.assertLess(result["localColorScore"], result["meanColorScore"])
            self.assertLess(result["score"], result["ssim"])

    def test_vertical_reward_comparison_keeps_vertical_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "vertical.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=green:s=180x320:r=8:d=1",
                    "-pix_fmt",
                    "yuv420p",
                    str(video),
                ],
                check=True,
            )
            result = video_ssim(video, video, width=160, fps=4)
            self.assertEqual(result["referenceDimensions"], [180, 320])
            self.assertEqual(result["comparisonDimensions"], [90, 160])
            self.assertTrue(result["aspectRatioMatch"])
            self.assertAlmostEqual(result["score"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
