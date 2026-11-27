#!/usr/bin/env python3

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from patch_prproj_media_paths import patch_paths


class PatchPrprojMediaPathsTest(unittest.TestCase):
    def test_patches_windows_and_unix_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "Footage" / "clip one.mp4"
            image = root / "Images" / "still.jpg"
            video.parent.mkdir(parents=True)
            image.parent.mkdir(parents=True)
            video.touch()
            image.touch()
            text = (
                '<Path>C:\\Legacy\\Footage\\clip one.mp4</Path>'
                '<Path>/old/project/Images/still.jpg</Path>'
            )

            patched, replacements = patch_paths(
                text,
                media_index={
                    video.name.lower(): [video],
                    image.name.lower(): [image],
                },
                search_root=root,
            )

            self.assertIn(video.as_posix(), patched)
            self.assertIn(image.as_posix(), patched)
            self.assertEqual(len(replacements), 2)

    def test_does_not_scan_across_large_opaque_blob(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            text = "<Blob>" + ("opaque/" * 100_000) + "clip.mp4</Blob>"

            patched, replacements = patch_paths(
                text,
                media_index={},
                search_root=root,
            )

            self.assertEqual(patched, text)
            self.assertEqual(replacements, [])


if __name__ == "__main__":
    unittest.main()
