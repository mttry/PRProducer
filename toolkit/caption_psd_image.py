"""Read the embedded PSD composite without rebuilding its layer effects."""
from pathlib import Path


def open_psd_preview(source: Path):
    from psd_tools import PSDImage

    image = PSDImage.open(source).topil()
    if image is None:
        raise ValueError(f"missing_embedded_psd_preview: {source}")
    return image
