"""Vzorci glasov Soniox za izbiro: vsak glas prebere isto besedilo -> igre/vzorci-glasov/<glas>.mp3."""
import json, os, subprocess, sys, urllib.request

KEY = os.environ.get('SONIOX_API_KEY', '')
if not KEY:
    sys.exit('Ni API ključa: dodaj GitHub secret SONIOX.')
# brez User-Agent Cloudflare zavrne zahtevo (napaka 1010)
H = {'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json', 'User-Agent': 'interaktivnaslovenija/1.0'}
BESEDILO = 'Bravo, tako je! Koliko jabolk je v košari? Kaj se začne na glas M, kot mama? Zlatorog pleza vedno višje.'

# poskusi dobiti seznam vgrajenih glasov (ženski); sicer znan nabor
glasovi = []
for url in ('https://tts-rt.soniox.com/models', 'https://api.soniox.com/v1/tts/models'):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=30) as r:
            d = json.loads(r.read())
        print('modeli z', url, json.dumps(d)[:1500])
        for m in d.get('models', d if isinstance(d, list) else []):
            if m.get('id', m.get('name')) == 'tts-rt-v2':
                glasovi = [v['id'] for v in m.get('voices', []) if v.get('gender') == 'female']
        if glasovi:
            break
    except Exception as e:
        print('seznam glasov ni na voljo:', url, e)
if not glasovi:
    glasovi = ['Maya', 'Nina', 'Emma', 'Claire', 'Grace', 'Mina', 'Annika', 'Bianca']
glasovi = glasovi[:int(os.environ.get('NAJVEC', '12'))]
os.makedirs('igre/vzorci-glasov', exist_ok=True)
for g in glasovi:
    body = {'model': 'tts-rt-v2', 'language': 'sl', 'voice': g, 'audio_format': 'wav', 'text': BESEDILO}
    try:
        with urllib.request.urlopen(urllib.request.Request('https://tts-rt.soniox.com/tts', data=json.dumps(body).encode(), headers=H, method='POST'), timeout=60) as r:
            open('/tmp/v.wav', 'wb').write(r.read())
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', '/tmp/v.wav', '-ac', '1', '-b:a', '64k', f'igre/vzorci-glasov/{g}.mp3'], check=True)
        print('ok', g)
    except urllib.error.HTTPError as e:
        print('napaka', g, e.code, e.read().decode(errors='ignore')[:300])
    except Exception as e:
        print('napaka', g, e)
