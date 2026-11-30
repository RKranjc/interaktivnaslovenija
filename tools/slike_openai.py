"""Sličice z OpenAI GPT Image: tools/slike_openai.json -> <mapa>/<ime>.webp (+ pregled.png).

Vsaka sličica se nariše z referenčnimi slikami (obstoječa grafika igre) kot vzorcem sloga,
s prozornim ozadjem. Narišejo se samo manjkajoče (ali vse, če "znova": true).
Na koncu nastane <mapa>/pregled.png – vse sličice na eni sliki, za hiter pregled.
"""
import base64, io, json, os, sys
from openai import OpenAI
from PIL import Image

CFG = json.load(open('tools/slike_openai.json', encoding='utf-8'))
cl = OpenAI()

SLOG = (
    "Hand-painted 2D cartoon game art for young children, warm and cozy, colored-pencil / crayon texture, "
    "clear dark-brown outlines, soft painted shading, rounded chunky friendly shapes, light from the top-left. "
    "Exactly one object, centered, filling most of the frame, fully visible (nothing cut off). "
    "Transparent background, no ground, no shadow, no text, no frame."
)


def referenca(poti=None):
    files = []
    for p in (poti if poti is not None else CFG.get('referenca', [])):
        im = Image.open(p).convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        b = io.BytesIO(); bg.convert('RGB').save(b, 'PNG'); b.seek(0)
        b.name = os.path.basename(p).rsplit('.', 1)[0] + '.png'
        files.append(b)
    return files


SLOG_OZADJE = (
    "Hand-painted 2D cartoon background for a children's game, warm and cozy, colored-pencil / crayon texture, "
    "soft painted shading, gentle rounded shapes, light from the top-left, calm colors so that game objects stand out. "
    "No text, no frame, no characters unless asked."
)


def narisi(prompt, ozadje=False, lik=None):
    if lik:
        full = ("Redraw EXACTLY the same character as in the first attached image – same species, colors, markings, "
                "proportions, outline and drawing style – only change its pose as described. Draw: " + prompt + "\n\n" + SLOG)
    else:
        full = ("The attached images are ONLY a style reference – match their drawing style, outlines, texture and colors, "
            "but do NOT draw their subjects. Draw: " + prompt + "\n\n" + (SLOG_OZADJE if ozadje else SLOG))
    napaka = None
    for model in CFG['modeli']:
        try:
            refs = referenca([lik] + CFG.get('referenca', [])[:1]) if lik else referenca()
            kw = dict(model=model, prompt=full, size='1536x1024' if ozadje else '1024x1024',
                      quality=CFG.get('kakovost', 'medium'), background='opaque' if ozadje else 'transparent',
                      output_format='png')
            r = cl.images.edit(image=refs, **kw) if refs else cl.images.generate(**kw)
            print(f'   model: {model}')
            return base64.b64decode(r.data[0].b64_json)
        except Exception as e:  # model ne obstaja ali ne podpira prozornosti -> naslednji
            napaka = e
            print(f'   {model}: {e}')
    raise napaka


def obreži(png, out, maks=512):
    im = Image.open(io.BytesIO(png)).convert('RGBA')
    bbox = im.getchannel('A').point(lambda a: 255 if a > 8 else 0).getbbox()
    if bbox:
        im = im.crop(bbox)
    im.thumbnail((maks, maks), Image.LANCZOS)
    im.save(out, 'WEBP', quality=90, method=6)


def pregled(mapa, imena):
    ims = [(n, Image.open(f'{mapa}/{n}.webp').convert('RGBA')) for n in imena if os.path.exists(f'{mapa}/{n}.webp')]
    ims = [x for x in ims if x[1].width < 1000]  # ozadja ne gredo v pregled
    if not ims:
        return
    c, s = 4, 260
    vr = (len(ims) + c - 1) // c
    sheet = Image.new('RGBA', (c * s, vr * s), (255, 255, 255, 255))
    for i, (_, im) in enumerate(ims):
        im = im.copy(); im.thumbnail((s - 20, s - 20))
        x, y = (i % c) * s + (s - im.width) // 2, (i // c) * s + (s - im.height) // 2
        sheet.alpha_composite(im, (x, y))
    sheet.convert('RGB').save(f'{mapa}/pregled.png')


def main():
    if not os.environ.get('OPENAI_API_KEY'):
        sys.exit('Ni API ključa (secret ZVOK)')
    mapa = CFG['mapa']
    os.makedirs(mapa, exist_ok=True)
    imena = []
    for s in CFG['slike']:
        imena.append(s['ime'])
        out = f"{mapa}/{s['ime']}.webp"
        if os.path.exists(out) and not CFG.get('znova') and s['ime'] not in CFG.get('popravi', []):
            continue
        print(f"-> {s['ime']}")
        if s.get('ozadje'):
            Image.open(io.BytesIO(narisi(s['prompt'], True))).convert('RGB').save(out, 'WEBP', quality=86, method=6)
        else:
            obreži(narisi(s['prompt'], lik=s.get('lik')), out)
    pregled(mapa, imena)


main()
