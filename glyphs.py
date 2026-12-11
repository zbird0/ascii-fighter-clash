"""glyphs — character-grid helpers for the code-field renderer.

  cell_size(font_px, aspect)     pixel size of one character cell
  Grid                           character codes + colours for a cols × rows grid
  GlyphAtlas(font, px, aspect)   cached glyph bitmaps; .render(grid, background) → RGB image
  edges(field, aspect)           Sobel gradient (magnitude, gx, gy), corrected for tall cells
  thin_edges(mag, gx, gy, t)     non-maximum suppression → one-cell-wide edge mask
  edge_chars(gx, gy)             slope → one of - \\ | /
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LINE_HEIGHT = 1.15

FONT_CANDIDATES = ("DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf",
                   "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Menlo.ttc")


def cell_size(font_px, aspect):
    """(width, height) of one cell in pixels."""
    h = max(4, int(round(font_px * LINE_HEIGHT)))
    return max(2, int(round(h * aspect))), h


class Grid:
    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.ch = np.zeros((rows, cols), np.uint32)
        self.rgb = np.zeros((rows, cols, 3), np.uint8)


def _font(name, px):
    for f in ([name] if name else []) + list(FONT_CANDIDATES):
        if not f:
            continue
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            continue
    raise SystemExit("No monospaced font found. Set FIGHT_FONT to a .ttf/.ttc path (DejaVu Sans Mono, Consolas, Menlo).")


class GlyphAtlas:
    """Glyph coverage bitmaps (0..1) per code point, rendered once and cached."""

    def __init__(self, font, font_px, aspect):
        self.font = _font(font if font and os.path.exists(font) else None, font_px)
        self.w, self.h = cell_size(font_px, aspect)
        ref = self.font.getbbox("M")                                  # centre capitals vertically in the cell
        self.y_off = int(round((self.h - (ref[3] - ref[1])) / 2 - ref[1]))
        self.tiles = {0: np.zeros((self.h, self.w), np.float32)}

    def tile(self, code):
        t = self.tiles.get(code)
        if t is None:
            img = Image.new("L", (self.w, self.h), 0)
            d = ImageDraw.Draw(img)
            c = chr(code)
            box = d.textbbox((0, 0), c, font=self.font)
            x = int(round((self.w - (box[2] - box[0])) / 2 - box[0]))
            d.text((x, self.y_off), c, fill=255, font=self.font)
            t = np.asarray(img, np.float32) / 255.0
            self.tiles[code] = t
        return t

    def render(self, grid, background=(0, 0, 0)):
        """Grid → (rows*h, cols*w, 3) uint8 image."""
        codes, inv = np.unique(grid.ch, return_inverse=True)
        stack = np.stack([self.tile(int(c)) for c in codes])
        alpha = stack[inv.reshape(grid.ch.shape)]                      # rows, cols, h, w
        bg = np.asarray(background, np.float32)
        delta = grid.rgb.astype(np.float32) - bg
        out = alpha[..., None] * delta[:, :, None, None, :] + bg + 0.5
        out = out.transpose(0, 2, 1, 3, 4).reshape(grid.rows * self.h, grid.cols * self.w, 3)
        return np.clip(out, 0, 255).astype(np.uint8)


def edges(field, aspect=1.0):
    """Sobel gradient of a scalar field. gx: +right, gy: +down; gx is divided by the cell aspect."""
    f = np.asarray(field, np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) / aspect
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    return np.hypot(gx, gy), gx, gy


def thin_edges(mag, gx, gy, threshold=0.0):
    """Keep cells that are at least as strong as both neighbours along the gradient (non-maximum suppression)."""
    m = np.pad(np.asarray(mag, np.float64), 1)
    c = m[1:-1, 1:-1]
    direction = np.round((np.degrees(np.arctan2(gy, gx)) % 180.0) / 45.0).astype(int) % 4
    neighbours = {0: ((1, 0), (1, 2)), 1: ((0, 0), (2, 2)), 2: ((0, 1), (2, 1)), 3: ((0, 2), (2, 0))}
    keep = np.zeros(c.shape, bool)
    for k, ((ay, ax), (by, bx)) in neighbours.items():
        a = m[ay:ay + c.shape[0], ax:ax + c.shape[1]]
        b = m[by:by + c.shape[0], bx:bx + c.shape[1]]
        keep |= (direction == k) & (c >= a) & (c >= b)
    return keep & (c > threshold)


_EDGE = np.array([ord(ch) for ch in "-\\|/"], np.uint32)


def edge_chars(gx, gy):
    """Gradient direction → the glyph that runs along the edge (perpendicular to the gradient)."""
    ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    return _EDGE[((ang + 22.5) // 45).astype(int) % 4]
