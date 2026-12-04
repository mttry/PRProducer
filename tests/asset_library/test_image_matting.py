import unittest
import json
import tempfile
from pathlib import Path
from PIL import Image
from image_matting import alpha_stats, needs_cutout, cutout_file, prepare_image


class ImageMattingTest(unittest.TestCase):
    def test_scope(self):
        logo = {"type": "image", "asset_class": "semantic", "function": "Gold M logo"}
        self.assertTrue(needs_cutout(logo))
        self.assertFalse(needs_cutout(dict(logo, type="video")))
        self.assertFalse(needs_cutout(dict(logo, asset_class="effect")))
        self.assertFalse(needs_cutout(dict(logo, function="red landscape background")))
        self.assertTrue(needs_cutout({'type': 'image', 'asset_class': 'effect',
                                     'prompt': 'gold ornaments isolated on a plain white background'}))
        self.assertTrue(needs_cutout({'type': 'image', 'asset_class': 'effect',
                                     'prompt': 'Isolated festive corner decoration on a plain transparent or white background'}))

    def test_real_alpha(self):
        self.assertEqual(alpha_stats(Image.new("RGBA", (2, 2), (255,255,255,255)))["transparent_fraction"], 0)
        self.assertEqual(alpha_stats(Image.new("RGBA", (2, 2), (255,255,255,0)))["transparent_fraction"], 1)

    def test_existing_alpha_is_not_reprocessed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            target = Path(directory) / "output.png"
            Image.new("RGBA", (2, 2), (255,255,255,128)).save(source)
            metadata = cutout_file(source, target)
            self.assertEqual(metadata["mode"], "existing_alpha")
            self.assertEqual(metadata["path"], str(source))
            self.assertFalse(target.exists())

    def test_cached_cutout_is_the_editor_source(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "logo.png"
            output = directory / "logo.cutout.png"
            Image.new("RGB", (2, 2), "white").save(source)
            image = Image.new("RGBA", (2, 2), (255,0,0,255))
            image.putpixel((0,0), (0,0,0,0))
            image.save(output)
            output.with_suffix(".json").write_text(json.dumps({"path": str(output)}))
            item = {"type": "image", "asset_class": "semantic", "function": "logo"}
            self.assertEqual(prepare_image(item, source, directory), output)
            self.assertEqual(item["_fulfillment"]["image_postprocessing"]["path"], str(output))
            with Image.open(source) as original:
                self.assertEqual(original.mode, "RGB")

    def test_opaque_cached_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "logo.png"
            output = directory / "logo.cutout.png"
            Image.new("RGBA", (2, 2), (255,255,255,255)).save(output)
            output.with_suffix(".json").write_text(json.dumps({"path": str(output)}))
            with self.assertRaises(ValueError):
                prepare_image({"type": "image", "asset_class": "semantic", "function": "logo"}, source, directory)

    def test_cached_cutout_is_not_rejected_by_color_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "logo.png"
            output = directory / "logo.cutout.png"
            original = Image.new("RGB", (10, 10), "white")
            original.putpixel((5,5), (180,90,20))
            original.save(source)
            result = Image.new("RGBA", original.size, (0,0,0,0))
            result.putpixel((4,4), (180,90,20,255))
            result.save(output)
            output.with_suffix(".json").write_text(json.dumps({"path": str(output)}))
            item = {"type": "image", "asset_class": "semantic", "function": "logo"}
            self.assertEqual(prepare_image(item, source, directory), output)

    def test_subject_cropped_to_its_own_edges_is_accepted(self):
        """Cropping can leave a subject opaque all round; the canvas stats are the proof."""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "logo.png"
            output = directory / "logo.cutout.png"
            Image.new("RGB", (10, 10), "white").save(source)
            Image.new("RGBA", (2, 2), (180,90,20,255)).save(output)
            output.with_suffix(".json").write_text(json.dumps(
                {"path": str(output), "alpha_min": 0, "alpha_max": 255}))
            item = {"type": "image", "asset_class": "semantic", "function": "logo"}
            self.assertEqual(prepare_image(item, source, directory), output)


if __name__ == "__main__":
    unittest.main()
