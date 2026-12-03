"""Read one frame of an image or a video for measurement (luminance, colour, visibility)."""
import subprocess


def media_frame(path, fraction=.5, size=(192, 108)):
    """Read an image, or an actual video frame at `fraction` of its duration, as a small RGB image."""
    from PIL import Image, UnidentifiedImageError
    try:
        return Image.open(path).convert('RGB').resize(size)
    except (UnidentifiedImageError, OSError):
        duration = float(subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
            timeout=60))
        seconds = max(0., min(duration - .01, duration * fraction))
        raw = subprocess.check_output(
            ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-ss', str(seconds), '-i', str(path),
             '-frames:v', '1', '-vf', f'scale={size[0]}:{size[1]}', '-pix_fmt', 'rgb24',
             '-threads', '1', '-f', 'rawvideo', '-'], timeout=90)
        if len(raw) != size[0] * size[1] * 3:
            raise ValueError('Video background frame could not be decoded')
        return Image.frombytes('RGB', size, raw)
