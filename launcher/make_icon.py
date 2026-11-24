"""Draws the launcher icon (face-scan glyph) -> launcher/FaceEngine.ico"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([8, 8, S - 8, S - 8], radius=56, fill=(22, 27, 38, 255))
c = (64, 210, 255, 255)
w, m, L = 14, 44, 52  # stroke, margin, corner length: viewfinder brackets
for x0, y0, dx, dy in ((m, m, 1, 1), (S - m, m, -1, 1), (m, S - m, 1, -1), (S - m, S - m, -1, -1)):
    d.line([(x0, y0), (x0 + dx * L, y0)], fill=c, width=w)
    d.line([(x0, y0), (x0, y0 + dy * L)], fill=c, width=w)
    d.ellipse([x0 - w / 2, y0 - w / 2, x0 + w / 2, y0 + w / 2], fill=c)
# head + shoulders silhouette
d.ellipse([S / 2 - 36, 72, S / 2 + 36, 152], fill=(235, 240, 248, 255))
d.chord([S / 2 - 70, 160, S / 2 + 70, 280], 180, 360, fill=(235, 240, 248, 255))
# scan line
d.rectangle([62, 124, S - 62, 130], fill=(64, 210, 255, 220))
out = Path(__file__).with_name("FaceEngine.ico")
img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(out)
