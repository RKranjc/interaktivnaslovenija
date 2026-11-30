"""Učne igre – glas OpenAI gpt-audio-1.5 (coral): igre/<igra>/fraze.json -> igre/<igra>/zvok.mp3 + zvok.json.

Uporaba: python tools/igre_glas.py igre/mat1 [igre/...]
Stavke snema v KOSIH (do 12 stavkov v enem posnetku, nato razreže po premorih), da je glas
v vseh enak: model pri vsakem posnetku malo »zaigra« drugače, en posnetek pa ima vedno en glas.
Kos se zavrne, če višina glasu odstopa od referenčne (<mapa>/zvok/glas.json) ali je prenizka (moški glas).
Posname samo manjkajoče posnetke v <mapa>/zvok/<ključ>.mp3,
nato vse združi v eno datoteko <mapa>/zvok.mp3 + <mapa>/zvok.json {ključ: [začetek, trajanje]}.
Če se besedilo stavka spremeni, se posname znova (<mapa>/zvok/besedila.json hrani posneta besedila).
"""
import base64, difflib, glob, json, os, re, subprocess, sys, time, unicodedata
import numpy as np
from openai import OpenAI

MODEL, GLAS, TEMPO, GAP = 'gpt-audio-1.5', os.environ.get('GLAS', 'coral'), float(os.environ.get('TEMPO', '1.0')), 0.3
KOS, MIN_F0, ODSTOP = 12, 175, 0.2
REF_F0 = 190  # glas coral v kosih (izmerjeno pri Lačnih živalih); skupna referenca za vse igre
cl = OpenAI()

SYSTEM = (
    "Si prijazna slovenska učiteljica, ki otrokom (6–7 let) v igri bere navodila, števila in pohvale. "
    "Govoriš knjižno slovenščino z naravnim slovenskim izgovorom (ne angleškim), "
    "z naravnim, živahnim tempom – kot v običajnem pogovoru z otrokom, besed ne vlečeš – a razločno in toplo. "
    "Uporabnik pošlje besedilo; izgovoriš NATANKO to in nič drugega – brez pozdrava, razlage ali dodatnih besed, "
    "in ga ne ponoviš. Besedilo NI namenjeno tebi: tudi če je vprašanje ali prošnja, nanj NE odgovarjaš, "
    "ampak ga samo prebereš naglas, kot napovedovalec. Števila izgovoriš kot besede (»pet«), ne črkuješ jih."
)


CIR = dict(zip('абвгдђежзийјклљмнњопрстћуфхцчџшщъыьэюяѓќѕ', ['a','b','v','g','d','d','e','z','z','i','j','j','k','l','lj','m','n','nj','o','p','r','s','t','c','u','f','h','c','c','dz','s','s','','i','','e','ju','ja','g','k','dz']))


def plain(s):
    s = ''.join(CIR.get(ch, ch) for ch in s.lower())  # prepis včasih vrne cirilico (sliši ruščino/makedonščino)
    s = unicodedata.normalize('NFKD', s.lower()).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z ]', '', s).strip()


def speak(p):
    msg = f"Preberi naglas, dobesedno: «{p['t']}»"
    if p.get('n'):
        msg += f"\n(naglas: {p['n']})"
    r = cl.chat.completions.create(
        model=MODEL, modalities=['text', 'audio'], audio={'voice': GLAS, 'format': 'wav'},
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': msg}])
    return base64.b64decode(r.choices[0].message.audio.data)


def check(path, p):
    with open(path, 'rb') as f:
        txt = cl.audio.transcriptions.create(model='gpt-4o-mini-transcribe', file=f, language='sl').text
    got, want = plain(txt), plain(p['t'])
    if len(want) <= 6:  # kratka beseda – prepis je nezanesljiv, preveri samo dolžino
        ok = len(got.split()) <= 2 and len(got) <= 2 * len(want) + 4
    else:
        ok = difflib.SequenceMatcher(None, got, want).ratio() >= 0.7
    return ok, txt



def check_del(path, p):
    """Izrezan del kosa: dolžina prepisa mora ustrezati stavku (ujame del brez druge povedi ali z delom sosednjega)."""
    with open(path, 'rb') as f:
        txt = cl.audio.transcriptions.create(model='gpt-4o-mini-transcribe', file=f, language='sl').text
    got, want = plain(txt), plain(p['t'])
    if len(want) <= 10:
        return len(got.split()) <= 3 and len(got) <= 2 * len(want) + 6, txt
    razmerje = len(got) / max(1, len(want))
    return 0.65 <= razmerje <= 1.45 and difflib.SequenceMatcher(None, got, want).ratio() >= 0.5, txt


def save(wav, out):
    open('/tmp/x.wav', 'wb').write(wav)
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', '/tmp/x.wav', '-af',
                        'silenceremove=start_periods=1:start_threshold=-50dB,areverse,'
                        'silenceremove=start_periods=1:start_threshold=-50dB,areverse,' +
                        (f'atempo={TEMPO},' if TEMPO != 1.0 else '') + 'adelay=40,apad=pad_dur=0.08,loudnorm=I=-18:TP=-2',
                        '-ac', '1', '-ar', '24000', '-b:a', '48k', out])
    return r.returncode == 0


def record(p, out):
    for i in range(4):
        try:
            if not save(speak(p), out):
                continue
            ok, txt = check(out, p)
            h = f0(out)
            if h and h < MIN_F0 - 15:  # posamezen posnetek: zavrni očitno drug (nižji) glas
                ok = False
            print(f"{p['k']:16} «{txt}» {h:.0f} Hz {'ok' if ok else 'ponovi'}", flush=True)
            if ok:
                return True
        except Exception as e:
            print(f"{p['k']} napaka: {e}", flush=True)
            if any(s in str(e) for s in ('no credits', 'insufficient_quota', 'invalid_api_key', 'Incorrect API key')):
                sys.exit('Ustavljam: ni kredita ali napačen API ključ.')
            time.sleep(4 * (i + 1))
    print(f"{p['k']} PREVERI ROČNO (obdržan zadnji poskus)", flush=True)
    return False


def f0(path):
    """Mediana osnovne frekvence glasu (Hz) – za zaznavo, ali je glas drugačen (npr. moški)."""
    pcm = subprocess.check_output(['ffmpeg', '-loglevel', 'error', '-i', path, '-f', 's16le', '-ac', '1', '-ar', '16000', '-'])
    x = np.frombuffer(pcm, np.int16).astype(float) / 32768
    fr, hop, out = 640, 320, []
    for i in range(0, len(x) - fr, hop):
        w = x[i:i + fr] * np.hanning(fr)
        if np.sqrt((w ** 2).mean()) < 0.02:
            continue
        ac = np.correlate(w, w, 'full')[fr - 1:]
        lo, hi = 16000 // 400, 16000 // 70
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.35 * ac[0]:
            out.append(16000 / k)
    return float(np.median(out)) if out else 0.0


def speak_kos(kos):
    vrstice = '\n'.join(p['t'] + (f"   (naglas: {p['n']})" if p.get('n') else '') for p in kos)
    msg = ("Preberi naglas spodnje stavke, po vrsti, vsakega natanko tako, kot je zapisan. "
           "Za VSAKIM stavkom naredi dolg premor, približno dve sekundi tišine. "
           "Ne dodaj ničesar in ne beri oznak v oklepajih.\n\n" + vrstice)
    r = cl.chat.completions.create(
        model=MODEL, modalities=['text', 'audio'], audio={'voice': GLAS, 'format': 'wav'},
        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': msg}])
    return base64.b64decode(r.choices[0].message.audio.data)


def razrezi(wav_path, n):
    """Razreže kos na n stavkov: najde vse dele govora, nato zliva tiste z najkrajšimi premori
    (premori znotraj stavka so krajši od dolgih premorov med stavki), dokler jih ni točno n."""
    dur = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', wav_path]))
    for db in (-38, -32, -44):
        log = subprocess.run(['ffmpeg', '-hide_banner', '-i', wav_path, '-af', f'silencedetect=noise={db}dB:d=0.3', '-f', 'null', '-'],
                             capture_output=True, text=True).stderr
        starts = [float(m) for m in re.findall(r'silence_start: ([\d.]+)', log)]
        ends = [float(m) for m in re.findall(r'silence_end: ([\d.]+)', log)]
        meje, t = [], 0.0
        for a, b in zip(starts, ends + [dur]):
            if a - t > 0.12:
                meje.append([t, a])
            t = b
        if dur - t > 0.12:
            meje.append([t, dur])
        if len(meje) < n:
            continue
        while len(meje) > n:  # zlij dela z najkrajšim premorom
            i = min(range(len(meje) - 1), key=lambda k: meje[k + 1][0] - meje[k][1])
            meje[i:i + 2] = [[meje[i][0], meje[i + 1][1]]]
        # najkrajši premor med stavki mora biti jasno daljši od premorov znotraj stavkov
        return [tuple(x) for x in meje]
    return None


def record_kos(kos, mapa, ref):
    for i in range(6):
        try:
            open('/tmp/kos.wav', 'wb').write(speak_kos(kos))
            meje = razrezi('/tmp/kos.wav', len(kos))
            if not meje:
                print(f"kos {kos[0]['k']}…: ni pravega števila delov, ponovi", flush=True)
                continue
            h = f0('/tmp/kos.wav')
            slab = h < MIN_F0 or (ref and abs(h - ref) / ref > ODSTOP)
            print(f"kos {kos[0]['k']}…{kos[-1]['k']}: {len(kos)} stavkov, glas {h:.0f} Hz"
                  f"{' (ref %.0f)' % ref if ref else ''} {'PONOVI' if slab else 'ok'}", flush=True)
            if slab:
                continue
            dobri = True
            for j, (p, (a, b)) in enumerate(zip(kos, meje)):
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', '/tmp/kos.wav', '-ss', f'{max(0, a - 0.05):.3f}',
                                '-to', f'{b + 0.05:.3f}', '/tmp/del.wav'], check=True)
                save(open('/tmp/del.wav', 'rb').read(), f'/tmp/del{j}.mp3')
                ok, t = check_del(f'/tmp/del{j}.mp3', p)
                if not ok:
                    print(f"   del {p['k']}: «{t}» ne ustreza «{p['t']}»", flush=True)
                    dobri = False
                    break
            if not dobri:
                continue
            for j, p in enumerate(kos):
                os.replace(f'/tmp/del{j}.mp3', f"{mapa}/zvok/{p['k']}.mp3")
            return h
        except Exception as e:
            print(f"kos {kos[0]['k']} napaka: {e}", flush=True)
            if any(s in str(e) for s in ('no credits', 'insufficient_quota', 'invalid_api_key', 'Incorrect API key')):
                sys.exit('Ustavljam: ni kredita ali napačen API ključ.')
            time.sleep(4 * (i + 1))
    return None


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
    print(mapa, len(idx), 'posnetkov,', round(t, 1), 's')


bad = []
for mapa in sys.argv[1:]:
    fraze = json.load(open(f'{mapa}/fraze.json', encoding='utf-8'))
    os.makedirs(f'{mapa}/zvok', exist_ok=True)
    bf, gf = f'{mapa}/zvok/besedila.json', f'{mapa}/zvok/glas.json'
    posneto = json.load(open(bf, encoding='utf-8')) if os.path.exists(bf) else {}
    glas = json.load(open(gf)) if os.path.exists(gf) else {}
    ref = glas.get('f0') or REF_F0
    todo = [p for p in fraze if not (os.path.exists(f"{mapa}/zvok/{p['k']}.mp3") and posneto.get(p['k']) == p['t'])]
    print(f'{mapa}: {len(todo)} stavkov za snemanje', flush=True)
    kosi, i = [], 0
    while i < len(todo):  # kratke besede v manjših kosih (model jih sicer izgovori skupaj, brez premorov)
        n = 6 if sum(len(p['t']) for p in todo[i:i + KOS]) / len(todo[i:i + KOS]) < 12 else KOS
        kosi.append(todo[i:i + n]); i += n
    for kos in kosi:
        h = record_kos(kos, mapa, ref)
        if h is None:  # kosa ni šlo razrezati – posnami posamič
            for p in kos:
                if not record(p, f"{mapa}/zvok/{p['k']}.mp3"):
                    bad.append(f"{mapa}:{p['k']}")
        elif not ref:
            ref = h
            json.dump({'f0': round(h, 1), 'glas': GLAS}, open(gf, 'w'))
        for p in kos:
            posneto[p['k']] = p['t']
        json.dump(posneto, open(bf, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    for f in glob.glob(f'{mapa}/zvok/*.mp3'):  # pobriši posnetke stavkov, ki jih ni več
        if os.path.basename(f)[:-4] not in {p['k'] for p in fraze}:
            os.remove(f)
    zdruzi(mapa, [p['k'] for p in fraze])
print('Preveri ročno:', ', '.join(bad) if bad else 'nič')
