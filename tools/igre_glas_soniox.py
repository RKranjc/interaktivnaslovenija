"""Učne igre – glas Soniox TTS: igre/<igra>/fraze.json -> igre/<igra>/zvok.mp3 + zvok.json.

Uporaba: python tools/igre_glas_soniox.py igre/mat1 [igre/...]
Nastavitve glasu so v igre/glas.json (model, glas, jezik, hitrost). Soniox je klasičen TTS:
isti glas da vedno isti glas, zato se vsak stavek posname posebej (brez kosov in rezanja).
Posname samo manjkajoče ali spremenjene stavke v <mapa>/zvok/<ključ>.mp3; če se glas v
igre/glas.json spremeni, posname vse znova. Na koncu vse združi v <mapa>/zvok.mp3 + zvok.json.
"""
import json, os, subprocess, sys, time, urllib.request, urllib.error

CFG = json.load(open('igre/glas.json', encoding='utf-8'))
KEY = os.environ.get('SONIOX_API_KEY', '')
URL, GAP = 'https://tts-rt.soniox.com/tts', 0.3


def tts(text):
    body = {'model': CFG.get('model', 'tts-rt-v2'), 'language': CFG.get('jezik', 'sl'), 'voice': CFG['glas'],
            'audio_format': 'wav', 'text': text}
    if CFG.get('hitrost', 1.0) != 1.0:
        body['speed'] = CFG['hitrost']
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST',
                                 headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json',
                                          'User-Agent': 'interaktivnaslovenija/1.0'})  # brez tega Cloudflare zavrne (1010)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def save(wav, out):
    open('/tmp/x.wav', 'wb').write(wav)
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', '/tmp/x.wav', '-af',
                        'silenceremove=start_periods=1:start_threshold=-50dB,areverse,'
                        'silenceremove=start_periods=1:start_threshold=-50dB,areverse,'
                        'adelay=40,apad=pad_dur=0.08,loudnorm=I=-18:TP=-2',
                        '-ac', '1', '-ar', '24000', '-b:a', '48k', out])
    return r.returncode == 0


def record(p, out):
    for i in range(4):
        try:
            if save(tts(p['t']), out):
                print(f"{p['k']:18} ok  «{p['t']}»", flush=True)
                return True
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors='ignore')[:300]
            print(f"{p['k']} napaka {e.code}: {msg}", flush=True)
            if e.code in (401, 402, 403):
                sys.exit('Ustavljam: napačen API ključ ali ni kredita (secret SONIOX).')
        except Exception as e:
            print(f"{p['k']} napaka: {e}", flush=True)
        time.sleep(3 * (i + 1))
    return False


def zdruzi(mapa, keys):
    files = [f'{mapa}/zvok/{k}.mp3' for k in keys if os.path.exists(f'{mapa}/zvok/{k}.mp3')]
    idx, t, inputs, filt = {}, GAP, [], []
    for i, f in enumerate(files):
        pcm = subprocess.check_output(['ffmpeg', '-loglevel', 'error', '-i', f, '-f', 's16le', '-ac', '1', '-ar', '24000', '-'])
        d = len(pcm) / 2 / 24000
        idx[os.path.basename(f)[:-4]] = [round(t, 3), round(d, 3)]
        t += d + GAP
        inputs += ['-i', f]
        filt.append(f'[{i}:a]aresample=24000,aformat=channel_layouts=mono,apad=pad_dur={GAP}[a{i}]')
    lead = f'anullsrc=r=24000:cl=mono,atrim=0:{GAP}[s]'
    concat = '[s]' + ''.join(f'[a{i}]' for i in range(len(files))) + f'concat=n={len(files) + 1}:v=0:a=1[o]'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', *inputs, '-filter_complex', ';'.join([lead] + filt + [concat]),
                    '-map', '[o]', '-ac', '1', '-ar', '24000', '-b:a', '56k', f'{mapa}/zvok.mp3'], check=True)
    json.dump(idx, open(f'{mapa}/zvok.json', 'w', encoding='utf-8'), separators=(',', ':'))
    print(mapa, len(idx), 'posnetkov,', round(t, 1), 's', flush=True)


if not KEY:
    sys.exit('Ni API ključa: dodaj GitHub secret SONIOX.')
glas_id = f"soniox/{CFG.get('model', 'tts-rt-v2')}/{CFG['glas']}/{CFG.get('hitrost', 1.0)}"
bad = []
for mapa in sys.argv[1:]:
    fraze = json.load(open(f'{mapa}/fraze.json', encoding='utf-8'))
    os.makedirs(f'{mapa}/zvok', exist_ok=True)
    bf, gf = f'{mapa}/zvok/besedila.json', f'{mapa}/zvok/glas.json'
    posneto = json.load(open(bf, encoding='utf-8')) if os.path.exists(bf) else {}
    if (json.load(open(gf)) if os.path.exists(gf) else {}).get('id') != glas_id:
        print(f'{mapa}: nov glas {glas_id} – snemam vse znova', flush=True)
        posneto = {}
    todo = [p for p in fraze if not (os.path.exists(f"{mapa}/zvok/{p['k']}.mp3") and posneto.get(p['k']) == p['t'])]
    print(f'{mapa}: {len(todo)} stavkov za snemanje', flush=True)
    for p in todo:
        if record(p, f"{mapa}/zvok/{p['k']}.mp3"):
            posneto[p['k']] = p['t']
        else:
            bad.append(f"{mapa}:{p['k']}")
        json.dump(posneto, open(bf, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    json.dump({'id': glas_id}, open(gf, 'w'))
    for f in os.listdir(f'{mapa}/zvok'):  # pobriši posnetke stavkov, ki jih ni več
        if f.endswith('.mp3') and f[:-4] not in {p['k'] for p in fraze}:
            os.remove(f'{mapa}/zvok/{f}')
    zdruzi(mapa, [p['k'] for p in fraze])
print('Ni uspelo:', ', '.join(bad) if bad else 'nič')
