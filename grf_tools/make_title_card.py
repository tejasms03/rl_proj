"""El Clásico loading card for the demo: 1280x1024 32-bit BMP in the same format as loading01.bmp.
Drawn at 5:4: the engine shows menu pages at 5:4 in the middle of the window (main.cpp:160)."""
import sys, struct
from PIL import Image, ImageDraw, ImageFont, ImageFilter

DATA, OUT, PREVIEW = sys.argv[1], sys.argv[2], sys.argv[3]
W, H = 1280, 1024
NAVY, BLAU, GRANA, GOLD, WHITE = (8, 14, 38), (0, 77, 152), (165, 0, 68), (212, 175, 55), (245, 245, 245)
AV = "/System/Library/Fonts/Avenir Next.ttc"
def font(size, idx): return ImageFont.truetype(AV, size, index=idx)   # 0 bold, 8 heavy, 7 regular (Avenir Next faces)

img = Image.new("RGB", (W, H), NAVY)
d = ImageDraw.Draw(img)
# right half: Barcelona stripes (the human plays Real Madrid on the left)
for i, x in enumerate(range(W // 2, W, 64)):
    d.rectangle([x, 0, x + 63, H], fill=BLAU if i % 2 == 0 else GRANA)
# left half: Madrid white
d.rectangle([0, 0, W // 2, H], fill=WHITE)
# dark band across the middle for the title
band = Image.new("RGBA", (W, 400), (8, 14, 38, 235))
img.paste(band, (0, 312), band)
d = ImageDraw.Draw(img)
d.line([(0, 312), (W, 312)], fill=GOLD, width=4); d.line([(0, 712), (W, 712)], fill=GOLD, width=4)

def centred(text, y, f, fill, x=W // 2):
    w = d.textlength(text, font=f); d.text((x - w / 2, y), text, font=f, fill=fill)

def faces(path):
    from PIL import ImageFont as F
    return [F.truetype(path, 40, index=i).getname() for i in range(12)]

centred("EL CLÁSICO", 350, font(120, 8), WHITE)
centred("REAL MADRID", 535, font(52, 0), WHITE, W // 4 + 20)
centred("vs", 538, font(46, 7), GOLD)
centred("FC BARCELONA", 535, font(52, 0), WHITE, 3 * W // 4 - 20)
centred("TOUCHLINE  ·  A COACH AI FOR 11-A-SIDE FOOTBALL", 630, font(26, 7), (190, 190, 200))

img.save(PREVIEW)
# squeeze to 1280x1024 and write in loading01.bmp's exact format (header copied, BGRA, bottom-up)
sq = img.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
r, g, b, a = sq.split()
a = Image.new("L", sq.size, 255)
pix = Image.merge("RGBA", (b, g, r, a)).tobytes()
hdr = open(f"{DATA}/media/menu/main/loading01.bmp", "rb").read(138)
assert len(pix) == 1280 * 1024 * 4
open(OUT, "wb").write(hdr + pix)
print("ok", OUT)
