"""Soniox TTS – testni posnetki za primerjavo glasov (zlogi/zvok_test/sx-<glas>/).

Izbere do 3 ženske in 3 moške glasove modela, ki govori slovensko, in posname isti
testni nabor kot pri OpenAI + nekaj stavkov iz Moje Slovenije. Okolje: SONIOX_API_KEY.
"""
import json, os, sys, requests

KEY = os.environ['SONIOX_API_KEY']
H = {'Authorization': f'Bearer {KEY}'}
CFG = json.load(open('tools/zlogi_openai.json', encoding='utf-8'))
FR = {p['k']: p for p in json.load(open('zlogi/fraze.json', encoding='utf-8'))}

r = requests.get('https://api.soniox.com/v1/tts-models', headers=H, timeout=60)
r.raise_for_status()
models = r.json()['models']
json.dump(models, open('zlogi/zvok_test/soniox_modeli.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
sl = [m for m in models if any(l['code'] == 'sl' for l in m.get('languages', []))] or models
model = max(sl, key=lambda m: m['id'])  # najnovejši (npr. tts-rt-v2)
print('model:', model['id'], '| glasov:', len(model['voices']))
for v in model['voices']:
    print(f"  {v['id']:12} {v.get('gender', '?'):7} {v.get('description', '')[:90]}")

want = CFG.get('soniox_glasovi') or []
if not want:
    f = [v['id'] for v in model['voices'] if v.get('gender') == 'female'][:3]
    m = [v['id'] for v in model['voices'] if v.get('gender') == 'male'][:3]
    want = f + m

pick = [FR[k] for k in CFG['test_kljuci']]
pick += [{'k': f's-{i + 1}', 't': t} for i, t in enumerate(CFG.get('test_stavki', []))]
pick += [{'k': f'm-{i + 1}', 't': t} for i, t in enumerate(CFG.get('test_slovenija', []))]

ok = 0
for g in want:
    d = f'zlogi/zvok_test/sx-{g}'
    os.makedirs(d, exist_ok=True)
    for p in pick:
        body = {'model': model['id'], 'language': 'sl', 'voice': g, 'audio_format': 'mp3',
                'sample_rate': 24000, 'bitrate': 64000, 'text': p['t'], 'speed': CFG.get('soniox_hitrost', 1.0)}
        for i in range(3):
            r = requests.post('https://tts-rt.soniox.com/tts', headers=H, json=body, timeout=120)
            if r.ok and r.content:
                open(f"{d}/{p['k']}.mp3", 'wb').write(r.content)
                ok += 1
                break
            print(g, p['k'], 'napaka', r.status_code, r.text[:200], flush=True)
            if r.status_code in (401, 402, 403):
                sys.exit('Ustavljam: napačen ključ ali ni kredita.')
    print('posnet glas', g, flush=True)

s = json.load(open('zlogi/zvok_test/seznam.json', encoding='utf-8'))
s['glasovi'] = ['coral-nov'] + [f'sx-{g}' for g in want]
s['fraze'] = [[p['k'], p['t'].rstrip('.')] for p in pick]
json.dump(s, open('zlogi/zvok_test/seznam.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('posnetkov:', ok)
