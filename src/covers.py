from __future__ import annotations

import base64
import hashlib
import io
import math
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.branding import BrandSpec
from src.logger import get_logger

logger = get_logger(__name__)

COVER_SIZE = 640
BG_HEX = "#0E0F12"
TEXT_PRIMARY = "#F4F2EE"
TEXT_MUTED = "#9A9FA8"
MAX_BASE64_BYTES = 256 * 1024  # 262,144 bytes
DEFAULT_COVERS_DIR = Path("covers")

_BOLD_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)
_REG_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
_MONO_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return (230, 213, 184)
    return int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _safe_filename(internal_key: str, preset: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", internal_key).strip("_").lower()
    return f"{preset}_{slug}.jpg"


def compute_cover_hash(spec: BrandSpec, preset: str) -> str:
    payload = "|".join([
        "v3-cover-1",
        preset,
        spec.internal_key,
        spec.display_name,
        spec.folder_group,
        spec.catalog_code,
        spec.accent_hex,
        spec.subtitle,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _add_film_grain(img: Image.Image, rng: random.Random, strength: int = 9) -> Image.Image:
    """Applies subtle matte film grain without bloating JPEG size."""
    noise = Image.new("L", (COVER_SIZE // 2, COVER_SIZE // 2))
    pixels = [128 + rng.randint(-strength, strength) for _ in range((COVER_SIZE // 2) ** 2)]
    noise.putdata(pixels)
    noise = noise.resize((COVER_SIZE, COVER_SIZE), Image.Resampling.BILINEAR)
    # Soft blend toward mid-grey grain
    grain_rgb = Image.merge("RGB", (noise, noise, noise))
    return Image.blend(img, grain_rgb, alpha=0.06)


def _draw_geometric_art(
    base: Image.Image,
    accent_rgb: tuple[int, int, int],
    rng: random.Random,
    pattern_idx: int,
) -> Image.Image:
    overlay = Image.new("RGBA", (COVER_SIZE, COVER_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Soft radial ambient glow anchored toward the upper-right
    glow = Image.new("RGBA", (COVER_SIZE, COVER_SIZE), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gx = rng.randint(360, 560)
    gy = rng.randint(120, 320)
    for r in range(280, 20, -24):
        alpha = int(18 * (1.0 - r / 300.0))
        gdraw.ellipse((gx - r, gy - r, gx + r, gy + r), fill=(*accent_rgb, max(2, alpha)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=28))
    base = Image.alpha_composite(base.convert("RGBA"), glow)

    if pattern_idx == 0:
        # Concentric vinyl sleeve rings
        cx, cy = 470, 240
        for idx in range(9):
            r = 55 + idx * 32
            alpha = 190 if idx % 3 == 0 else 75
            width = 3 if idx == 0 else 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(*accent_rgb, alpha), width=width)
        draw.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), fill=(*accent_rgb, 220))

    elif pattern_idx == 1:
        # Minimal equalizer / waveform bars
        x_start = 48
        bar_w = 14
        gap = 12
        baseline = 290
        for i in range(21):
            phase = i * 0.45 + rng.uniform(0.0, 0.4)
            h = int(28 + 115 * abs(math.sin(phase)) * rng.uniform(0.55, 1.0))
            alpha = 215 if i % 4 == 0 else 105
            x0 = x_start + i * (bar_w + gap)
            draw.rounded_rectangle(
                (x0, baseline - h, x0 + bar_w, baseline + int(h * 0.28)),
                radius=4,
                fill=(*accent_rgb, alpha),
            )

    elif pattern_idx == 2:
        # Swiss Bauhaus grid
        origin_x, origin_y = 330, 68
        cell = 62
        gap = 12
        for row in range(4):
            for col in range(4):
                x0 = origin_x + col * (cell + gap)
                y0 = origin_y + row * (cell + gap)
                pick = rng.random()
                if pick < 0.28:
                    draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=(*accent_rgb, 200))
                elif pick < 0.52:
                    draw.ellipse((x0, y0, x0 + cell, y0 + cell), fill=(*accent_rgb, 115))
                else:
                    draw.rectangle((x0, y0, x0 + cell, y0 + cell), outline=(*accent_rgb, 75), width=2)

    elif pattern_idx == 3:
        # Diagonal horizon lines
        for i in range(13):
            offset = i * 38 - 120
            alpha = 210 if i in (3, 7) else 80
            width = 4 if i == 3 else 2
            draw.line([(0, 320 + offset), (COVER_SIZE, 60 + offset)], fill=(*accent_rgb, alpha), width=width)
        draw.ellipse((460, 110, 560, 210), fill=(*accent_rgb, 185))

    else:
        # Minimalist split disc & hairline axis
        cx, cy = 445, 225
        r = 148
        draw.pieslice((cx - r, cy - r, cx + r, cy + r), start=180, end=360, fill=(*accent_rgb, 185))
        draw.pieslice((cx - r, cy - r, cx + r, cy + r), start=0, end=180, outline=(*accent_rgb, 110), width=3)
        draw.line([(48, cy), (592, cy)], fill=(*accent_rgb, 150), width=2)
        draw.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=(14, 15, 18, 255), outline=(*accent_rgb, 220), width=3)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _wrap_title(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [text]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _compress_under_limit(img: Image.Image) -> bytes:
    """Adaptive JPEG compression loop guaranteeing base64 payload <= 262,144 bytes."""
    rgb_img = img.convert("RGB") if img.mode != "RGB" else img
    for quality in range(92, 28, -4):
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling="4:2:0")
        jpeg_bytes = buf.getvalue()
        if len(base64.b64encode(jpeg_bytes)) <= MAX_BASE64_BYTES:
            return jpeg_bytes

    raise ValueError(
        f"Unable to compress {COVER_SIZE}x{COVER_SIZE} cover image below "
        f"{MAX_BASE64_BYTES} base64 bytes."
    )


def generate_cover_image(spec: BrandSpec, preset: str = "studio") -> tuple[bytes, str]:
    """Renders a 640x640 minimalist vinyl-sleeve JPEG cover and returns (jpeg_bytes, cover_hash)."""
    cover_hash = compute_cover_hash(spec, preset)
    seed_int = int(hashlib.sha256(f"{spec.internal_key}:{preset}".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed_int)

    accent_rgb = _hex_to_rgb(spec.accent_hex)
    base = Image.new("RGB", (COVER_SIZE, COVER_SIZE), _hex_to_rgb(BG_HEX))
    base = _draw_geometric_art(base, accent_rgb, rng, pattern_idx=seed_int % 5)
    base = _add_film_grain(base, rng, strength=9)

    draw = ImageDraw.Draw(base)

    # Subtle outer frame line for editorial print feel
    draw.rectangle((24, 24, COVER_SIZE - 24, COVER_SIZE - 24), outline=(48, 52, 60), width=1)

    # Top-left catalog code
    mono_small = _load_font(_MONO_FONT_CANDIDATES, 18)
    draw.text((48, 44), f"CAT · {spec.catalog_code}", font=mono_small, fill=accent_rgb)

    # Top-right accent dot
    draw.ellipse((COVER_SIZE - 64, 48, COVER_SIZE - 48, 64), fill=accent_rgb)

    # Clean divider above title block
    draw.line([(48, 396), (COVER_SIZE - 48, 396)], fill=(62, 67, 76), width=1)
    draw.line([(48, 396), (144, 396)], fill=accent_rgb, width=3)

    # Auto-sized title wrapping so long titles never clip
    max_text_w = COVER_SIZE - 96
    title_font = _load_font(_BOLD_FONT_CANDIDATES, 62)
    lines = _wrap_title(draw, spec.display_name, title_font, max_text_w)
    for size in (62, 54, 48, 42, 36):
        title_font = _load_font(_BOLD_FONT_CANDIDATES, size)
        lines = _wrap_title(draw, spec.display_name, title_font, max_text_w)
        if len(lines) <= 2 and all(draw.textbbox((0, 0), ln, font=title_font)[2] <= max_text_w for ln in lines):
            break

    y = 418
    line_step = int(title_font.size * 1.12) if hasattr(title_font, "size") else 44
    for ln in lines[:2]:
        draw.text((48, y), ln, font=title_font, fill=_hex_to_rgb(TEXT_PRIMARY))
        y += line_step

    # Subtle subtitle
    sub_font = _load_font(_REG_FONT_CANDIDATES, 19)
    draw.text((48, max(y + 4, 520)), spec.subtitle, font=sub_font, fill=_hex_to_rgb(TEXT_MUTED))

    # Bottom-left folder tag (strip numeric prefix / parenthetical for sleek label)
    folder_label = spec.folder_group.split("·", 1)[-1].split("(", 1)[0].strip().upper()
    draw.text((48, COVER_SIZE - 56), folder_label, font=mono_small, fill=accent_rgb)

    # Bottom-right edition mark
    preset_label = preset.upper()
    bbox = draw.textbbox((0, 0), preset_label, font=mono_small)
    draw.text((COVER_SIZE - 48 - (bbox[2] - bbox[0]), COVER_SIZE - 56), preset_label, font=mono_small, fill=_hex_to_rgb(TEXT_MUTED))

    jpeg_bytes = _compress_under_limit(base)
    return jpeg_bytes, cover_hash


def generate_and_save_cover(
    spec: BrandSpec,
    preset: str = "studio",
    output_dir: str | Path = DEFAULT_COVERS_DIR,
) -> tuple[bytes, str, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpeg_bytes, cover_hash = generate_cover_image(spec, preset=preset)
    out_path = out_dir / _safe_filename(spec.internal_key, preset)
    out_path.write_bytes(jpeg_bytes)
    return jpeg_bytes, cover_hash, out_path
