from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from render_premiere_state_with_ffmpeg import (
    PremiereRenderer,
    clip_keyframe_time_offset,
    ffmpeg_command_prefix,
    fontconfig_pattern,
    lumetri_prop,
    parse_args,
    text_box_anchor_x,
)


class FFmpegCommandSafetyTest(unittest.TestCase):
    def test_clip_local_effect_keyframes_use_source_in_not_timeline_start(self) -> None:
        for start, source_in, keys, expected_local in (
            (5.005, 0.0, (0.0, 1.001), (0.0, 1.001)),
            (5.5417, 5.5417, (6.6371, 8.8333), (1.0954, 3.2916)),
        ):
            clip = {
                "start": {"seconds": start},
                "in_point": {"seconds": source_in},
                "components": [{"properties": [{"keyframes": [
                    {"time": {"seconds": key}} for key in keys
                ]}]}],
            }
            sequence_offset = clip_keyframe_time_offset(clip)
            local_offset = sequence_offset + start
            self.assertAlmostEqual(local_offset, source_in)
            for key, local in zip(keys, expected_local):
                self.assertAlmostEqual(key - local_offset, local, places=4)

    def test_strict_state_rejects_external_nested_or_project_sources(self) -> None:
        root = Path(__file__).resolve().parent
        required = [
            "--state-json", str(root / "test_render_premiere_state_with_ffmpeg.py"),
            "--sequence", "root",
            "--output-dir", str(root),
            "--media-root", str(root),
            "--strict-state-json",
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(required + ["--prproj", str(root / "project.prproj")])
            with self.assertRaises(SystemExit):
                parse_args(required + ["--nested-render-root", str(root)])

    def test_inserted_music_extends_full_duration_and_builds_audio_graph(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.resolved_media = {}
        renderer.warnings = []
        renderer._warning_keys = set()
        music = Path("/media/package/music.mp3")
        renderer.resolve_media = lambda _path: music
        renderer.has_audio_stream = lambda _path: True
        sequence = {
            "name": "Lower Thirds",
            "video_tracks": [{"clips": [{"end": {"seconds": 93.026}}]}],
            "audio_tracks": [{
                "index": 15,
                "clips": [{
                    "name": "music.mp3",
                    "start": {"seconds": 0},
                    "end": {"seconds": 120.687},
                    "in_point": {"seconds": 0},
                    "project_item": {"media_path": "/original/package/music.mp3"},
                }],
            }],
        }
        self.assertEqual(renderer.sequence_duration(sequence, full=False), 93.026)
        duration = renderer.sequence_duration(sequence, full=True)
        self.assertEqual(duration, 120.687)
        argv: list[str] = []
        filters: list[str] = []
        label = renderer.build_audio_graph(sequence, duration, argv, filters)
        self.assertEqual(label, "audio_out")
        self.assertIn(str(music), argv)
        self.assertIn("[audio_out]", "\n".join(filters))
        self.assertEqual(renderer.warnings, [])

    def test_postscript_bold_font_requests_bold_fontconfig_style(self) -> None:
        self.assertEqual(fontconfig_pattern("Arial-BoldMT"), "Arial-BoldMT:style=Bold")
        self.assertEqual(fontconfig_pattern("ArialMT"), "ArialMT")

    def test_lumetri_whites_uses_basic_correction_not_hdr_whites(self) -> None:
        component = {
            "properties": [
                {"index": 8, "display_name": "HDR 白色", "value": 100},
                {"index": 23, "display_name": "白色", "value": -100},
            ]
        }

        selected = lumetri_prop(component, 3, 23, ("whites", "白色"))

        self.assertIsNotNone(selected)
        self.assertEqual(selected["index"], 23)
        self.assertEqual(selected["value"], -100)

    def test_lumetri_basic_applies_tone_and_preserves_alpha(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        component = {
            "match_name": "AE.ADBE Lumetri",
            "index": 2,
            "properties": [
                {"index": 19, "display_name": "曝光", "value": -5},
                {"index": 23, "display_name": "白色", "value": -100},
            ],
        }
        filters: list[str] = []

        output = renderer.apply_lumetri_basic(
            "source", component, filters, "clip", "clip/AE.ADBE Lumetri", 0.0
        )

        graph = "\n".join(filters)
        self.assertIn("pow(2,max(-10,min(10,-5)))", graph)
        self.assertIn("alphaextract", graph)
        self.assertIn("alphamerge", graph)
        self.assertEqual(output, "clip_lumetri")
        self.assertEqual(renderer.effect_usage[0]["fidelity"], "approximate")

    def test_text_box_horizontal_anchor_follows_alignment(self) -> None:
        self.assertEqual(text_box_anchor_x(120.0, 300.0, "left"), 120.0)
        self.assertEqual(text_box_anchor_x(120.0, 300.0, "center"), 270.0)
        self.assertEqual(text_box_anchor_x(120.0, 300.0, "right"), 420.0)

    def test_linear_wipe_90_degrees_projects_along_horizontal_axis(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.proxy_scale = 1.0
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        component = {
            "match_name": "AE.ADBE Linear Wipe",
            "index": 2,
            "properties": [
                {"index": 0, "value": 50.0},
                {"index": 1, "value": 90.0},
                {"index": 2, "value": 0.0},
            ],
        }
        filters: list[str] = []

        renderer.apply_linear_wipe(
            "source", component, filters, "clip", "clip/AE.ADBE Linear Wipe", 0.0
        )

        graph = "\n".join(filters)
        self.assertIn("(X-W/2)*cos((90-(90))*PI/180)", graph)
        self.assertIn("(Y-H/2)*sin((90-(90))*PI/180)", graph)

    def test_nested_prerender_is_used_only_when_supplied_and_present(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = root / "sequence-000f4252.base.raw.mp4"
            expected.write_bytes(b"render")
            renderer = object.__new__(PremiereRenderer)
            renderer.nested_render_root = root
            renderer.nested_prerenders = {}
            renderer.warnings = []
            renderer._warning_keys = set()
            sequence = {
                "name": "Logo Block",
                "project_item": {"node_id": "000f4252"},
            }

            self.assertEqual(renderer.nested_prerender(sequence), expected)
            self.assertEqual(
                renderer.nested_prerenders,
                {"000f4252": str(expected)},
            )

            renderer.nested_render_root = None
            self.assertIsNone(renderer.nested_prerender(sequence))

    def test_masked_nested_cache_requires_alpha_verification_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = root / "sequence-000f4252.base.raw.mp4"
            expected.write_bytes(b"render")
            renderer = object.__new__(PremiereRenderer)
            renderer.nested_render_root = root
            renderer.nested_prerenders = {}
            renderer.warnings = []
            renderer._warning_keys = set()
            sequence = {
                "name": "Masked Child",
                "project_item": {"node_id": "000f4252"},
                "video_tracks": [
                    {
                        "clips": [
                            {
                                "project_item": {"is_sequence": False},
                                "components": [
                                    {
                                        "match_name": "AE.ADBE Opacity",
                                        "subcomponents": [
                                            {"match_name": "AE.ADBE AEMask"}
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
            renderer.by_node = {}
            renderer.by_name = {}
            self.assertIsNone(renderer.nested_prerender(sequence))
            marker = expected.with_name(expected.name + ".alpha-verified.json")
            marker.write_text("{}")
            self.assertEqual(renderer.nested_prerender(sequence), expected)

    def test_drop_shadow_preserves_straight_alpha_source(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.proxy_scale = 1.0
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        component = {
            "match_name": "AE.ADBE Drop Shadow",
            "index": 2,
            "properties": [
                {"index": 0, "value": "#000000"},
                {"index": 1, "value": 153.0},
                {"index": 2, "value": 135.0},
                {"index": 3, "value": 10.0},
                {"index": 4, "value": 20.0},
                {"index": 5, "value": False},
            ],
        }
        filters: list[str] = []

        output = renderer.apply_drop_shadow(
            "source",
            component,
            filters,
            "clip",
            "clip/AE.ADBE Drop Shadow",
            0.0,
            1920,
            1080,
            1.0,
        )

        graph = "\n".join(filters)
        self.assertNotIn("format=auto", graph)
        self.assertEqual(graph.count("format=rgb:alpha=straight"), 1)
        self.assertNotIn("shadow_canvas", graph)
        self.assertIn("format=rgba", filters[-1])
        self.assertEqual(output, "clip_drop_shadow")

    def test_prefix_is_noninteractive_and_fails_on_decode_errors(self) -> None:
        prefix = ffmpeg_command_prefix("ffmpeg", "error", overwrite=True)
        self.assertIn("-xerror", prefix)
        self.assertIn("-nostdin", prefix)
        self.assertEqual(prefix[-1], "-y")

    def test_gif_input_repeats_stream_without_image2_loop_option(self) -> None:
        renderer = PremiereRenderer.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=1.0)
        argv: list[str] = []
        renderer.add_input(argv, Path("animated.gif"), 3.5, 0.0, True)
        self.assertIn("-stream_loop", argv)
        self.assertNotIn("-loop", argv)
        self.assertNotIn("-framerate", argv)

    def test_known_corrupt_looped_png_is_reencoded_for_reliable_looping(self) -> None:
        candidates = [
            Path(
                "/data/creativepr_sources/982614/"
                "extracted/Youtube Channel Intro/Premiere Pro/Footage/Points.png"
            ),
            Path(
                "/data/creativepr_sources/982614/"
                "extracted/Youtube Channel Intro/Premiere Pro/Footage/Points.png"
            ),
        ]
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            self.skipTest("case 982614 corrupt-PNG regression asset is unavailable")
        with self.subTest(source=source), tempfile.TemporaryDirectory() as temporary:
            renderer = PremiereRenderer.__new__(PremiereRenderer)
            renderer.args = SimpleNamespace(fps=1.0)
            renderer.output_dir = Path(temporary)
            renderer.warnings = []
            renderer._warning_keys = set()
            renderer._normalized_still_inputs = {}
            argv: list[str] = []
            renderer.add_input(argv, source, 2.0, 0.0, True)
            normalized = Path(argv[argv.index("-i") + 1])
            self.assertNotEqual(normalized, source)
            self.assertTrue(normalized.is_file())
            self.assertTrue(
                any(
                    warning["code"] == "malformed_png_still_reencoded"
                    for warning in renderer.warnings
                )
            )
            command = [
                *ffmpeg_command_prefix("ffmpeg", "error", overwrite=True),
                *argv,
                "-f",
                "null",
                "-t",
                "2",
                "-",
            ]
            started = time.monotonic()
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertLess(time.monotonic() - started, 5)

    def test_still_whose_junk_tail_ends_with_iend_is_still_reencoded(self) -> None:
        """Trailing junk that itself ends with ``IEND`` must not read as healthy.

        This is the shape produced when a smaller PNG is written over a larger
        one without truncating: the residual tail is the end of the old image,
        so the file ends with a well-formed ``IEND`` while the bytes after the
        first ``IEND`` start mid-chunk.  Inspecting only the file tail passes
        such a still through unchanged and FFmpeg's ``-loop 1`` then fails on
        the second frame with ``Invalid PNG signature``.
        """
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            small = root / "small.png"
            Image.new("RGBA", (16, 16), (10, 20, 30, 255)).save(small, format="PNG")
            large = root / "large.png"
            noise = bytes((index * 37 + 11) % 256 for index in range(220 * 220 * 4))
            Image.frombytes("RGBA", (220, 220), noise).save(large, format="PNG")
            head = small.read_bytes()
            body = large.read_bytes()
            self.assertLess(len(head), len(body))

            corrupt = root / "corrupt.png"
            corrupt.write_bytes(head + body[len(head) :])
            iend = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
            self.assertTrue(corrupt.read_bytes().endswith(iend))

            output_dir = root / "out"
            output_dir.mkdir()
            renderer = PremiereRenderer.__new__(PremiereRenderer)
            renderer.args = SimpleNamespace(fps=1.0)
            renderer.output_dir = output_dir
            renderer.warnings = []
            renderer._warning_keys = set()
            renderer._normalized_still_inputs = {}
            argv: list[str] = []
            renderer.add_input(argv, corrupt, 2.0, 0.0, True)

            normalized = Path(argv[argv.index("-i") + 1])
            self.assertNotEqual(normalized, corrupt)
            self.assertTrue(normalized.is_file())
            self.assertTrue(
                any(
                    warning["code"] == "malformed_png_still_reencoded"
                    for warning in renderer.warnings
                )
            )
            result = subprocess.run(
                [
                    *ffmpeg_command_prefix("ffmpeg", "error", overwrite=True),
                    *argv,
                    "-f",
                    "null",
                    "-t",
                    "2",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_dynamic_geometry_on_small_source_uses_fixed_canvas(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=1.2)
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        component = {
            "match_name": "AE.ADBE Geometry2",
            "index": 1,
            "properties": [
                {"index": 0, "value": [0.5, 0.5]},
                {"index": 1, "value": [0.5, 0.5]},
                {"index": 2, "value": False},
                {
                    "index": 3,
                    "value": 100.0,
                    "keyframes": [
                        {"time": 0.0, "value": 100.0},
                        {"time": 0.6667, "value": 210.0},
                    ],
                },
                {"index": 4, "value": 100.0},
                {"index": 5, "value": 0.0},
                {"index": 6, "value": 0.0},
                {"index": 7, "value": 0.0},
                {"index": 8, "value": 100.0},
                {"index": 10, "value": 0.0},
                {"index": 11, "value": 0},
            ],
        }
        filters: list[str] = []

        output, output_width, output_height, output_scale = (
            renderer.apply_geometry_effect(
                "source",
                component,
                filters,
                "clip",
                "clip/AE.ADBE Geometry2",
                0.0,
                192,
                20,
                416,
                234,
                3.3333,
                1.0,
            )
        )

        graph = "\n".join(filters)
        self.assertIn("[source]geq=", graph)
        self.assertNotIn("eval=frame", graph)
        self.assertEqual((output_width, output_height, output_scale), (416, 234, 1.0))
        self.assertTrue(output.endswith("_geometry_affine"))
        self.assertFalse(
            any(
                warning["code"] == "geometry_dynamic_dimensions_framesync_approximation"
                for warning in renderer.warnings
            )
        )

    def test_adjustment_layer_detection_does_not_capture_nested_sequence(self) -> None:
        native = {
            "name": "FHD",
            "project_item": {
                "name": "Adjustment Layer",
                "is_sequence": False,
                "media_path": None,
            },
        }
        nested = {
            "name": "Adjustment Layer",
            "project_item": {
                "name": "Adjustment Layer",
                "is_sequence": True,
                "media_path": None,
            },
        }
        self.assertTrue(PremiereRenderer.is_adjustment_layer_clip(native))
        self.assertFalse(PremiereRenderer.is_adjustment_layer_clip(nested))

    def test_project_media_basenames_handle_windows_paths(self) -> None:
        root = {
            "children": [
                {"media_path": r"C:\\Project\\Images\\Image 01.jpg"},
                {"media_path": "/project/images/Image 02.jpg"},
            ]
        }
        self.assertEqual(
            PremiereRenderer._collect_project_media_basenames(root),
            {"image 01.jpg", "image 02.jpg"},
        )

    def test_adjustment_layer_processes_lower_composite_and_gates_timing(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        renderer.adjustment_layers = []
        renderer.proxy_scale = 1.0
        clip = {
            "name": "FHD",
            "start": {"seconds": 0.5},
            "end": {"seconds": 1.5},
            "in_point": {"seconds": 0.0},
            "project_item": {
                "name": "Adjustment Layer",
                "is_sequence": False,
                "media_path": None,
            },
            "components": [
                {
                    "match_name": "AE.ADBE Motion",
                    "index": 0,
                    "properties": [
                        {"index": 0, "value": [0.5, 0.5]},
                        {"index": 1, "value": 100.0},
                        {"index": 2, "value": 100.0},
                        {"index": 3, "value": True},
                        {"index": 4, "value": 0.0},
                        {"index": 5, "value": [0.5, 0.5]},
                    ],
                },
                {
                    "match_name": "AE.ADBE Opacity",
                    "index": 1,
                    "properties": [
                        {"index": 0, "value": 50.0},
                        {"index": 1, "value": 18},
                    ],
                },
                {
                    "match_name": "AE.ADBE Brightness & Contrast 2",
                    "display_name": "Brightness & Contrast",
                    "index": 2,
                    "properties": [
                        {"index": 0, "value": 25.0},
                        {"index": 1, "value": 10.0},
                    ],
                },
            ],
        }
        filters: list[str] = []

        output = renderer.apply_adjustment_layer(
            "lower_composite",
            {"name": "Sequence", "index": 3},
            2,
            0,
            clip,
            320,
            180,
            2.0,
            filters,
        )

        graph = "\n".join(filters)
        self.assertIn("[lower_composite]split=2", graph)
        self.assertIn("eq=brightness=", graph)
        self.assertIn("gte(T,0.5)*lt(T,1.5)", graph)
        self.assertIn("/100", graph)
        self.assertTrue(output.endswith("_output"))
        self.assertEqual(len(renderer.adjustment_layers), 1)
        self.assertEqual(
            renderer.adjustment_layers[0]["supported_effects"],
            ["AE.ADBE Brightness & Contrast 2"],
        )

    def test_adjustment_distortion_adapters_emit_dynamic_pixel_maps(self) -> None:
        renderer = object.__new__(PremiereRenderer)
        renderer.args = SimpleNamespace(fps=30.0)
        renderer.warnings = []
        renderer._warning_keys = set()
        renderer.effect_usage = []
        renderer._effect_usage_keys = set()
        renderer.proxy_scale = 0.5

        filters: list[str] = []
        mirror = {
            "match_name": "AE.ADBE Mirror",
            "index": 1,
            "properties": [
                {"index": 0, "value": [0.75, 0.5]},
                {"index": 1, "value": 0.0},
            ],
        }
        replicate = {
            "match_name": "AE.ADBE Replicate",
            "index": 2,
            "properties": [{"index": 0, "value": 2}],
        }
        wave = {
            "match_name": "AE.ADBE Wave Warp",
            "index": 3,
            "properties": [
                {"index": 0, "value": 1},
                {"index": 1, "value": 20.0},
                {"index": 2, "value": 100.0},
                {"index": 3, "value": 90.0},
                {"index": 4, "value": 1.0},
                {"index": 5, "value": 9},
                {"index": 6, "value": 0.0},
            ],
        }
        corner = {
            "match_name": "AE.ADBE Corner Pin",
            "index": 4,
            "properties": [
                {"index": 0, "value": [0.0, 0.0]},
                {"index": 1, "value": [1.0, 0.0]},
                {
                    "index": 2,
                    "value": [0.0, 1.0],
                    "keyframes": [
                        {"time": {"seconds": 3600.0}, "value": [0.0, 1.0]},
                        {"time": {"seconds": 3601.0}, "value": [0.0, 2.0]},
                    ],
                },
                {"index": 3, "value": [1.0, 1.0]},
            ],
        }
        lens = {
            "match_name": "PR.ADBE Lens Distortion",
            "index": 5,
            "properties": [
                {
                    "index": 0,
                    "value": 0.0,
                    "keyframes": [
                        {"time": {"seconds": 3600.0}, "value": 0.0},
                        {"time": {"seconds": 3601.0}, "value": -50.0},
                    ],
                },
                {"index": 1, "value": 0.0},
                {"index": 2, "value": 0.0},
                {"index": 3, "value": 0.0},
                {"index": 4, "value": 0.0},
            ],
        }

        current = renderer.apply_mirror(
            "source", mirror, filters, "fx0", "clip/mirror", 3600.0
        )
        current = renderer.apply_replicate(
            current, replicate, filters, "fx1", "clip/replicate", 3600.0
        )
        current = renderer.apply_wave_warp(
            current, wave, filters, "fx2", "clip/wave", 3600.0
        )
        current = renderer.apply_corner_pin(
            current, corner, filters, "fx3", "clip/corner", 3600.0
        )
        current = renderer.apply_lens_distortion(
            current, lens, filters, "fx4", "clip/lens", 3600.0
        )

        graph = "\n".join(filters)
        self.assertIn("fx0_mirror", graph)
        self.assertIn("mod(X*", graph)
        self.assertIn("sin(2*PI", graph)
        self.assertIn("fx3_corner_pin", graph)
        self.assertIn("fx4_lens_distortion", graph)
        self.assertIn("lt(T,1)", graph)
        self.assertTrue(current.endswith("_lens_distortion"))
        self.assertEqual(len(renderer.effect_usage), 5)


if __name__ == "__main__":
    unittest.main()
