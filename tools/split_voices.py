# Runs on GitHub's servers: cuts the long AI Studio recordings into one clip per sentence
import json, os, re, sys, difflib, subprocess, wave
import numpy as np
from faster_whisper import WhisperModel

RAW, OUT, EPJS = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
parts = json.load(open('tools/long_parts.json', encoding='utf8'))
turns = json.load(open('tools/turns.json', encoding='utf8'))
model = WhisperModel('small', device='cpu', compute_type='int8')

def norm(s):
    s = re.sub(r'<[^>]+>', '', s); s = re.sub(r'[\u064B-\u0652\u0640]', '', s)
    s = s.translate(str.maketrans('أإآىةؤئ', 'اااياوي')); s = re.sub(r'(.)\1+', r'\1', s)
    return re.sub(r'[^\u0621-\u064A]', '', s)

def load(p):
    w = wave.open(p); sr = w.getframerate(); ch = w.getnchannels()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if ch == 2: x = x.reshape(-1, 2).mean(1)
    return x, sr

made = set()
for key, items in parts.items():
    wav = os.path.join(RAW, key + '.wav')
    if not os.path.exists(wav): print('missing', wav); continue
    x, sr = load(wav); dur = len(x) / sr
    x16 = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x).astype(np.float32)
    # cut the long file into ~20s chunks at pauses, so timestamps never drift
    sil = subprocess.run(['ffmpeg', '-hide_banner', '-i', wav, '-af', 'silencedetect=noise=-38dB:d=0.3', '-f', 'null', '-'], capture_output=True, text=True).stderr
    mids = [(float(a) + float(b)) / 2 for a, b in zip(re.findall(r'silence_start: ([\d.]+)', sil), re.findall(r'silence_end: ([\d.]+)', sil))]
    bounds = [0.0]
    for m in mids:
        if m - bounds[-1] >= 20: bounds.append(m)
    bounds.append(dur)
    words = []
    for c0, c1 in zip(bounds[:-1], bounds[1:]):
        chunk = x16[int(c0 * 16000):int(c1 * 16000)]
        if len(chunk) < 1600: continue
        segs, _ = model.transcribe(chunk, language='ar', word_timestamps=True, beam_size=5, vad_filter=False, condition_on_previous_text=False)
        for sg in segs:
            for w in sg.words:
                w.start += c0; w.end += c0; words.append(w)
    T = ''; tpos = []
    for w in words:
        n = norm(w.word); T += n; tpos += [(w.start, w.end)] * len(n)
    E = ''; bnd = []
    for _, t in items: E += norm(t); bnd.append(len(E))
    sm = difflib.SequenceMatcher(None, E, T, autojunk=False)
    mp = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n): mp[a + k] = b + k
    print(key, 'match ratio %.2f' % sm.ratio(), 'duration %.0fs' % dur)
    def tmap(i, first):
        for d in range(0, 30):
            for j in ((i + d, i - d) if first else (i - d, i + d)):
                if j in mp and 0 <= mp[j] < len(tpos): return tpos[mp[j]]
        return None
    starts = [0.0]; ends = []
    for i in range(len(items) - 1):
        e = tmap(bnd[i] - 1, False); s = tmap(bnd[i], True)
        cut = (e[1] + s[0]) / 2 if e and s else None
        ends.append(cut); starts.append(cut)
    ends.append(dur)
    st = 0
    for i, (name, text) in enumerate(items):
        cover = sum(1 for j in range(st, bnd[i]) if j in mp) / max(1, bnd[i] - st); st = bnd[i]
        a, b = starts[i], ends[i]
        if a is None or b is None or b - a < 0.3 or cover < 0.5:
            print('  skip', name, 'cover %.2f' % cover); continue
        sp = 'B' if key.startswith('B') else 'N'
        af = 'asetrate=24000*1.12,aresample=24000,atempo=0.93,' if sp == 'B' else ''
        af += 'silenceremove=start_periods=1:start_threshold=-42dB,areverse,silenceremove=start_periods=1:start_threshold=-42dB,areverse,afade=t=in:d=0.02,loudnorm=I=-16'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '%.3f' % max(0, a - 0.05), '-to', '%.3f' % min(dur, b + 0.05),
                        '-i', wav, '-af', af, '-ac', '1', '-b:a', '64k', os.path.join(OUT, name + '.mp3')], check=True)
        if os.path.getsize(os.path.join(OUT, name + '.mp3')) < 3000:
            os.remove(os.path.join(OUT, name + '.mp3')); print('  empty', name, '%.1f-%.1f' % (a, b)); continue
        made.add(name)

eps = []
for ei, e in enumerate(turns):
    T = []
    for ti, t in enumerate(e['turns']):
        name = f'e{ei+1:02d}_t{ti:02d}'
        T.append({'sp': t['sp'], 'file': name + '.mp3', 'wait': t['lines'][-1]['wait']})
    if all(x['file'][:-4] in made for x in T): eps.append({'title': e['title'], 'turns': T})
print('clips:', len(made), 'complete calls:', len(eps), 'of', len(turns))
open(EPJS, 'w', encoding='utf8').write('window.EPISODES = ' + json.dumps(eps, ensure_ascii=False) + ';')
