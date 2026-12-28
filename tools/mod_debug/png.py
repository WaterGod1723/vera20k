"""Small dependency-free PNG/BGRA helpers and contact-sheet composition."""
from __future__ import annotations

from pathlib import Path
import json
import struct
import zlib

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


class ImageError(Exception):
    pass


def write_png_rgb(path: Path | str, width: int, height: int,
                  pixels: bytes | bytearray | memoryview) -> None:
    """Write an 8-bit RGB PNG from packed RGB bytes, row by row."""
    if len(pixels) != width * height * 3:
        raise ImageError("RGB pixel buffer length does not match dimensions")
    rows = bytearray()
    stride = width * 3
    for y in range(height):
        rows.append(0)
        rows.extend(pixels[y * stride:(y + 1) * stride])

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', crc)

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(
        PNG_SIGNATURE
        + chunk(b'IHDR', header)
        + chunk(b'IDAT', zlib.compress(bytes(rows), 6))
        + chunk(b'IEND', b'')
    )


def read_png(path: Path | str) -> tuple[int, int, bytearray]:
    """Read a non-interlaced 8-bit PNG as RGB bytes."""
    data = Path(path).read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ImageError(f"{path} is not a PNG")
    offset = len(PNG_SIGNATURE)
    width = height = 0
    color_type = 0
    palette: list[tuple[int, int, int]] = []
    idat = bytearray()
    while offset + 8 <= len(data):
        length = struct.unpack('>I', data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if kind == b'IHDR':
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack('>IIBBBBB', body))
            if bit_depth != 8:
                raise ImageError(f"{path}: only 8-bit PNGs are supported (got {bit_depth})")
            if compression != 0 or filter_method != 0 or interlace != 0:
                raise ImageError(f"{path}: unsupported PNG encoding")
        elif kind == b'PLTE':
            palette = [(body[i], body[i + 1], body[i + 2])
                       for i in range(0, len(body) - 2, 3)]
        elif kind == b'IDAT':
            idat.extend(body)
        elif kind == b'IEND':
            break
    if width <= 0 or height <= 0:
        raise ImageError(f"{path}: missing IHDR")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ImageError(f"{path}: unsupported PNG color type {color_type}")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    if len(raw) < height * (stride + 1):
        raise ImageError(f"{path}: truncated PNG data")
    bpp = max(1, channels)
    previous = bytearray(stride)
    rgb = bytearray(width * height * 3)
    pos = 0
    out_pos = 0
    for y in range(height):
        filter_type = raw[pos]
        pos += 1
        row = bytearray(raw[pos:pos + stride])
        pos += stride
        if filter_type == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif filter_type == 2:
            for i in range(stride):
                row[i] = (row[i] + previous[i]) & 0xFF
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = previous[i]
                c = previous[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + pred) & 0xFF
        elif filter_type != 0:
            raise ImageError(f"{path}: bad PNG row filter {filter_type}")
        previous = row
        if color_type == 2:
            rgb[out_pos:out_pos + width * 3] = row
            out_pos += width * 3
        elif color_type == 6:
            for x in range(width):
                rgb[out_pos:out_pos + 3] = row[x * 4:x * 4 + 3]
                out_pos += 3
        elif color_type == 0:
            for x in range(width):
                value = row[x]
                rgb[out_pos:out_pos + 3] = bytes((value, value, value))
                out_pos += 3
        elif color_type == 4:
            for x in range(width):
                value = row[x * 2]
                rgb[out_pos:out_pos + 3] = bytes((value, value, value))
                out_pos += 3
        elif color_type == 3:
            for x in range(width):
                index = row[x]
                if index >= len(palette):
                    raise ImageError(f"{path}: palette index out of range")
                rgb[out_pos:out_pos + 3] = bytes(palette[index])
                out_pos += 3
    return width, height, rgb


def bgra_to_rgb(raw: bytes | bytearray, width: int, height: int) -> bytearray:
    if len(raw) < width * height * 4:
        raise ImageError("BGRA frame is shorter than its dimensions")
    rgb = bytearray(width * height * 3)
    rgb[0::3] = raw[2:width * height * 4:4]
    rgb[1::3] = raw[1:width * height * 4:4]
    rgb[2::3] = raw[0:width * height * 4:4]
    return rgb


def load_capture_frame(directory: Path | str) -> tuple[dict, int, int, bytearray]:
    directory = Path(directory)
    manifest_path = directory / 'capture.json'
    if not manifest_path.is_file():
        raise ImageError(f"{directory} is not a capture folder (no capture.json)")
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    frame = manifest.get('frame') or {}
    width = int(frame.get('width', 0))
    height = int(frame.get('height', 0))
    file_name = frame.get('file_name') or 'frame.bgra'
    if width <= 0 or height <= 0:
        raise ImageError(f"{directory}: capture has no frame dimensions")
    raw = (directory / file_name).read_bytes()
    stride = int(frame.get('row_stride', width * 4))
    if stride != width * 4:
        rows = bytearray()
        for y in range(height):
            rows.extend(raw[y * stride:y * stride + width * 4])
        raw = rows
    return manifest, width, height, bgra_to_rgb(raw, width, height)


def load_image(source: Path | str) -> tuple[dict | None, int, int, bytearray]:
    """Load a capture folder or image file as RGB."""
    path = Path(source)
    if path.is_dir():
        return load_capture_frame(path)
    if path.suffix.casefold() == '.bgra':
        raise ImageError(f"{path}: pass the capture folder that holds capture.json, or a PNG")
    width, height, rgb = read_png(path)
    return None, width, height, rgb


def crop_scale(rgb: bytes | bytearray, width: int, height: int,
               x0: int, y0: int, crop_width: int, crop_height: int,
               scale: int = 1, background: tuple[int, int, int] = (0, 0, 0)
               ) -> tuple[int, int, bytearray]:
    """Crop a rectangle (clamped) and nearest-neighbour upscale it."""
    scale = max(1, int(scale))
    crop_width = max(1, int(crop_width))
    crop_height = max(1, int(crop_height))
    x0, y0 = int(x0), int(y0)
    out = bytearray(crop_width * scale * crop_height * scale * 3)
    bg = bytes(background)
    for y in range(crop_height):
        sy = y0 + y
        for x in range(crop_width):
            sx = x0 + x
            if 0 <= sx < width and 0 <= sy < height:
                offset = (sy * width + sx) * 3
                pixel = rgb[offset:offset + 3]
            else:
                pixel = bg
            for dy in range(scale):
                row = ((y * scale + dy) * crop_width * scale + x * scale) * 3
                for dx in range(scale):
                    pos = row + dx * 3
                    out[pos:pos + 3] = pixel
    return crop_width * scale, crop_height * scale, out


# 5x7 bitmap font, enough for frame labels and coordinates.
_FONT_SOURCE = {
    ' ': ["     ", "     ", "     ", "     ", "     ", "     ", "     "],
    '0': [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "],
    '1': ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    '2': [" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"],
    '3': ["#####", "   # ", "  #  ", "   # ", "    #", "#   #", " ### "],
    '4': ["   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "],
    '5': ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
    '6': [" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "],
    '7': ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "],
    '8': [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
    '9': [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "],
    'A': [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    'B': ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
    'C': [" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "],
    'D': ["###  ", "#  # ", "#   #", "#   #", "#   #", "#  # ", "###  "],
    'E': ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
    'F': ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
    'G': [" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"],
    'H': ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    'I': [" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    'J': ["  ###", "   # ", "   # ", "   # ", "   # ", "#  # ", " ##  "],
    'K': ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
    'L': ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
    'M': ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
    'N': ["#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"],
    'O': [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    'P': ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
    'Q': [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
    'R': ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
    'S': [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
    'T': ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
    'U': ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    'V': ["#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "],
    'W': ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
    'X': ["#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"],
    'Y': ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
    'Z': ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
    ':': ["     ", "  #  ", "  #  ", "     ", "  #  ", "  #  ", "     "],
    '.': ["     ", "     ", "     ", "     ", "     ", " ##  ", " ##  "],
    ',': ["     ", "     ", "     ", "     ", " ##  ", "  #  ", " #   "],
    '-': ["     ", "     ", "     ", "#####", "     ", "     ", "     "],
    '_': ["     ", "     ", "     ", "     ", "     ", "     ", "#####"],
    '+': ["     ", "  #  ", "  #  ", "#####", "  #  ", "  #  ", "     "],
    '/': ["    #", "    #", "   # ", "  #  ", " #   ", "#    ", "#    "],
    '=': ["     ", "     ", "#####", "     ", "#####", "     ", "     "],
    '(': ["   # ", "  #  ", " #   ", " #   ", " #   ", "  #  ", "   # "],
    ')': [" #   ", "  #  ", "   # ", "   # ", "   # ", "  #  ", " #   "],
    '[': [" ### ", " #   ", " #   ", " #   ", " #   ", " #   ", " ### "],
    ']': [" ### ", "   # ", "   # ", "   # ", "   # ", "   # ", " ### "],
    '?': [" ### ", "#   #", "    #", "   # ", "  #  ", "     ", "  #  "],
    'TICK': None,
}
_FONT = {key: value for key, value in _FONT_SOURCE.items() if value is not None}


def _draw_text(rgb: bytearray, width: int, height: int, x: int, y: int,
               text: str, scale: int, color: tuple[int, int, int],
               background: tuple[int, int, int]) -> None:
    text = text.upper()
    glyph_width = 6 * scale
    total_width = glyph_width * len(text) + scale
    height_needed = 9 * scale
    for py in range(max(0, y), min(height, y + height_needed)):
        for px in range(max(0, x), min(width, x + total_width)):
            off = (py * width + px) * 3
            rgb[off:off + 3] = bytes(background)
    for index, char in enumerate(text):
        glyph = _FONT.get(char, _FONT['?'])
        gx = x + scale + index * glyph_width
        for row in range(7):
            line = glyph[row]
            for col in range(5):
                if line[col] == '#':
                    for dy in range(scale):
                        for dx in range(scale):
                            px = gx + col * scale + dx
                            py = y + scale + row * scale + dy
                            if 0 <= px < width and 0 <= py < height:
                                off = (py * width + px) * 3
                                rgb[off:off + 3] = bytes(color)


def contact_sheet(cells: list[tuple[str, int, int, bytes | bytearray]],
                  columns: int = 3, padding: int = 6, label_scale: int = 2,
                  background: tuple[int, int, int] = (18, 18, 18)) -> tuple[int, int, bytearray, list[dict]]:
    """Compose labelled cells into a grid image.

    ``cells`` are ``(label, width, height, rgb)``.  Cells may differ in size;
    each is centred in a common slot.
    """
    if not cells:
        raise ImageError("a contact sheet needs at least one image")
    columns = max(1, min(int(columns), len(cells)))
    rows = (len(cells) + columns - 1) // columns
    cell_w = max(item[1] for item in cells)
    cell_h = max(item[2] for item in cells)
    label_h = 9 * label_scale + 2
    slot_w = cell_w + padding * 2
    slot_h = cell_h + label_h + padding * 2
    sheet_w = columns * slot_w
    sheet_h = rows * slot_h
    sheet = bytearray(sheet_w * sheet_h * 3)
    bg = bytes(background)
    sheet[:] = bg * (sheet_w * sheet_h)
    border = bytes((70, 70, 70))
    metadata = []
    for index, (label, width, height, rgb) in enumerate(cells):
        col = index % columns
        row = index // columns
        sx0 = col * slot_w
        sy0 = row * slot_h
        # Slot border.
        for x in range(sx0, sx0 + slot_w):
            for y in (sy0, sy0 + slot_h - 1):
                off = (y * sheet_w + x) * 3
                sheet[off:off + 3] = border
        for y in range(sy0, sy0 + slot_h):
            for x in (sx0, sx0 + slot_w - 1):
                off = (y * sheet_w + x) * 3
                sheet[off:off + 3] = border
        _draw_text(sheet, sheet_w, sheet_h, sx0 + padding, sy0 + padding,
                   label, label_scale, (245, 245, 245), background)
        draw_x = sx0 + padding + max(0, (cell_w - width) // 2)
        draw_y = sy0 + padding + label_h + max(0, (cell_h - height) // 2)
        for y in range(height):
            src = y * width * 3
            dst = ((draw_y + y) * sheet_w + draw_x) * 3
            sheet[dst:dst + width * 3] = rgb[src:src + width * 3]
        metadata.append({
            "index": index,
            "label": label,
            "column": col,
            "row": row,
            "x": draw_x,
            "y": draw_y,
            "width": width,
            "height": height,
        })
    return sheet_w, sheet_h, sheet, metadata


def stitch_outputs(sources: list[tuple[str, int, int, bytes | bytearray, str]],
                   output: Path | str, columns: int = 3, padding: int = 6,
                   label_scale: int = 2) -> dict:
    """Write a contact sheet; ``sources`` are (label, w, h, rgb, name)."""
    cells = [(label, width, height, rgb) for label, width, height, rgb, _ in sources]
    sheet_w, sheet_h, sheet, metadata = contact_sheet(
        cells, columns=columns, padding=padding, label_scale=label_scale)
    write_png_rgb(output, sheet_w, sheet_h, sheet)
    for entry, source in zip(metadata, sources):
        entry["source"] = source[4]
    return {"output": str(Path(output).resolve()), "width": sheet_w, "height": sheet_h,
            "columns": columns, "cells": metadata}
