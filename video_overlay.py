"""Burn move and human-confirmed technique labels into exported video frames."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]
LIMB_LABELS = {"left_hand": "LEFT HAND", "right_hand": "RIGHT HAND", "left_foot": "LEFT FOOT", "right_foot": "RIGHT FOOT"}


@lru_cache(maxsize=12)
def _font(size: int):
    for path in FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _wrap_note(note: str, font, max_width: int) -> list[str]:
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = []
    current = ""
    for char in note:
        candidate = current + char
        if current and measure.textbbox((0, 0), candidate, font=font)[2] > max_width:
            lines.append(current.strip())
            current = char
        else:
            current = candidate
    if current.strip():
        lines.append(current.strip())
    return lines


def draw_move_overlay(frame: np.ndarray, move: dict, index: int, count: int, time_ms: int, tag_names: dict[str, str]) -> np.ndarray:
    width, height = frame.shape[1], frame.shape[0]
    scale = max(0.65, min(width / 720, 1.35))
    pad = round(14 * scale)
    x0, y0 = pad, pad
    card_width = min(width - 2 * pad, round(590 * scale))
    title_font, body_font, tag_font = _font(round(25 * scale)), _font(round(18 * scale)), _font(round(16 * scale))
    note_font = _font(round(17 * scale))
    tags = [tag_names.get(tag, tag.replace("_", " ")) for tag in move.get("tags", [])]
    # Keep the badge compact, while fitting up to eight confirmed terms.
    tag_rows: list[list[tuple[str, int]]] = [[]]
    row_width = 0
    max_row_width = card_width - 2 * pad
    for tag in tags:
        tag = tag[:32]
        text_width = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), tag, font=tag_font)[2]
        chip_width = min(max_row_width, text_width + 20 * scale)
        if row_width + chip_width + 7 * scale > max_row_width and tag_rows[-1]:
            tag_rows.append([])
            row_width = 0
        tag_rows[-1].append((tag, round(chip_width)))
        row_width += chip_width + 7 * scale
    tag_height = len(tag_rows) * round(30 * scale) if tags else 0
    note_lines = _wrap_note(move.get("note", ""), note_font, card_width - 2 * pad)
    note_height = len(note_lines) * round(23 * scale)
    card_height = round(116 * scale) + tag_height + note_height
    base = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    shade = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shade)
    draw.rounded_rectangle((x0, y0, x0 + card_width, y0 + card_height), radius=round(15 * scale), fill=(9, 19, 30, 225), outline=(255, 190, 65, 230), width=max(2, round(2 * scale)))
    draw.rectangle((x0 + pad, y0 + round(58 * scale), x0 + card_width - pad, y0 + round(60 * scale)), fill=(73, 96, 112, 180))
    base = Image.alpha_composite(base, shade)
    draw = ImageDraw.Draw(base)
    draw.text((x0 + pad, y0 + round(8 * scale)), f"MOVE {index + 1:02} / {count:02}", font=title_font, fill=(255, 190, 65, 255))
    limb = LIMB_LABELS.get(move.get("limb"), "MOVEMENT")
    target = move.get("target_hold_id") or "?"
    detail = f"{limb}  >  {target}"
    draw.text((x0 + pad, y0 + round(65 * scale)), detail, font=body_font, fill=(245, 250, 252, 255))
    tag_y = y0 + round(99 * scale)
    for row in tag_rows if tags else []:
        tag_x = x0 + pad
        for tag, chip_width in row:
            draw.rounded_rectangle((tag_x, tag_y, tag_x + chip_width, tag_y + round(25 * scale)), radius=round(8 * scale), fill=(24, 125, 153, 255))
            draw.text((tag_x + round(8 * scale), tag_y + round(2 * scale)), tag, font=tag_font, fill=(255, 255, 255, 255))
            tag_x += chip_width + round(7 * scale)
        tag_y += round(30 * scale)
    note_y = y0 + round(100 * scale) + tag_height
    for line in note_lines:
        draw.text((x0 + pad, note_y), line, font=note_font, fill=(222, 242, 246, 255))
        note_y += round(23 * scale)
    progress = max(0.0, min(1.0, (time_ms - move["start_ms"]) / max(1, move["end_ms"] - move["start_ms"])))
    bar_left, bar_right = x0 + pad, x0 + card_width - pad
    bar_top = y0 + card_height - round(9 * scale)
    draw.rounded_rectangle((bar_left, bar_top, bar_right, bar_top + round(4 * scale)), radius=2, fill=(59, 78, 91, 255))
    if progress > 0:
        draw.rounded_rectangle((bar_left, bar_top, max(bar_left + 2, bar_left + round((bar_right - bar_left) * progress)), bar_top + round(4 * scale)), radius=2, fill=(255, 190, 65, 255))
    return cv2.cvtColor(np.asarray(base.convert("RGB")), cv2.COLOR_RGB2BGR)
