"""Generate the README banner (assets/sand_banner_light.png, assets/sand_banner_dark.png).

    python banner.py [OUT_DIR]

Draws the pixel-art logo (assets/logo_dune_sand.png), the name, the tagline and soft dunes on a rounded
1600 x 400 panel, once per theme. Writes sand_banner_<theme>.png to OUT_DIR (default: this directory);
copy them to ../../assets/ to update the README. Needs Pillow and the Helvetica Neue system font (macOS).
"""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(HERE, '..', '..', 'assets', 'logo_dune_sand.png')
HN = '/System/Library/Fonts/HelveticaNeue.ttc'
W, H, R, SS = 1600, 400, 40, 2
TAGLINE = 'Thinking-on accuracy from thinking-off drafts'
SUBLINE = 'Steerable Activation Nudge Decoding  ·  MLX on Apple Silicon'
THEMES = {
    'light': dict(bg=(0xF5, 0xF0, 0xE4), word=(0x1A, 0x1C, 0x2C), tag=(0x5D, 0x27, 0x5D), sub=(0x6B, 0x63, 0x58),
                  dune=(0xFF, 0xCD, 0x75), dune_a=(110, 70), accent=(0xEF, 0x7D, 0x57)),
    'dark': dict(bg=(0x22, 0x1E, 0x1A), word=(0xF4, 0xEB, 0xD9), tag=(0xFF, 0xCD, 0x75), sub=(0xB8, 0xAE, 0x9F),
                 dune=(0xFF, 0xCD, 0x75), dune_a=(26, 16), accent=(0xEF, 0x7D, 0x57)),
}


def font(i, s):
    return ImageFont.truetype(HN, s, index=i)


def smoothstep(e0, e1, x):
    u = min(1, max(0, (x - e0) / (e1 - e0)))
    return u * u * (3 - 2 * u)


def render(t, logo):
    big = Image.new('RGBA', (W * SS, H * SS), t['bg'] + (255,))
    # soft dunes along the bottom right
    lay = Image.new('RGBA', big.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for amp, base, a, ph, e0 in [(34, 300, t['dune_a'][1], 0, 1120), (26, 336, t['dune_a'][0], 1.3, 1000)]:
        pts = []
        for x in range(0, W * SS + 1, 8):
            xx = x / SS
            curve = base - amp * math.cos((xx - 1400) / 300 * math.pi + ph)
            w = smoothstep(e0, e0 + 360, xx)
            pts.append((x, (H + 4 - w * (H + 4 - curve)) * SS))
        pts += [(W * SS, H * SS), (0, H * SS)]
        d.polygon(pts, fill=t['dune'] + (a,))
    big = Image.alpha_composite(big, lay)
    d = ImageDraw.Draw(big)
    # logo (pixel art: 32 art px -> 9 px each = 288)
    ls = 288
    lg = logo.resize((ls * SS, ls * SS), Image.NEAREST)
    lx, ly = 64, (H - ls) // 2
    big.alpha_composite(lg, (lx * SS, ly * SS))
    tx = lx + ls + 56
    fw, ft, fs = font(1, 150 * SS), font(10, 44 * SS), font(0, 25 * SS)
    wb = d.textbbox((0, 0), 'SAND', font=fw)
    top = 76
    d.text((tx * SS, top * SS - wb[1]), 'SAND', font=fw, fill=t['word'])
    # accent rule
    ry = top + (wb[3] - wb[1]) / SS + 26
    d.rounded_rectangle([tx * SS, ry * SS, (tx + 72) * SS, (ry + 6) * SS], radius=3 * SS, fill=t['accent'])
    tb = d.textbbox((0, 0), TAGLINE, font=ft)
    ty = ry + 24
    d.text((tx * SS, ty * SS - tb[1]), TAGLINE, font=ft, fill=t['tag'])
    sb = d.textbbox((0, 0), 'Steerable Activation Nudge Decoding', font=fs)
    sy = ty + (tb[3] - tb[1]) / SS + 18
    d.text((tx * SS, sy * SS - sb[1]), SUBLINE, font=fs, fill=t['sub'])
    im = big.resize((W, H), Image.LANCZOS)
    mask = Image.new('L', (W * 4, H * 4), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W * 4 - 1, H * 4 - 1], radius=R * 4, fill=255)
    im.putalpha(mask.resize((W, H), Image.LANCZOS))
    return im


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else HERE
    os.makedirs(out, exist_ok=True)
    logo = Image.open(LOGO).convert('RGBA')
    for name, t in THEMES.items():
        p = os.path.join(out, f'sand_banner_{name}.png')
        render(t, logo).save(p, optimize=True)
        print(p)


if __name__ == '__main__':
    main()
