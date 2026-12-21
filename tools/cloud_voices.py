# Runs on GitHub's servers: makes every sentence's voice + episodes.json
import asyncio, json, os, re, subprocess, sys
import edge_tts
turns = json.load(open('tools/turns.json', encoding='utf8'))
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
def clean(t):
    t = t.replace('هيهيهي', 'هِي هِي هِي').replace('هاهاها', 'ها ها ها')
    return re.sub(r'<[^>]+>', '', t).strip()
async def one(text, sp, dst):
    tmp = dst + '.raw.mp3'
    if sp == 'B':   # Bunduq: small, squeaky, cute
        c = edge_tts.Communicate(text, 'ar-EG-SalmaNeural', rate='-8%', pitch='+25Hz')
        af = 'asetrate=24000*1.22,aresample=24000,atempo=0.86'
    else:           # Nona: normal young woman
        c = edge_tts.Communicate(text, 'ar-EG-SalmaNeural', rate='-5%')
        af = 'anull'
    for k in range(5):
        try:
            await c.save(tmp); break
        except Exception as e:
            print('retry', dst, e); await asyncio.sleep(3 + 3 * k)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-af', af + ',loudnorm=I=-16', '-ac', '1', '-ar', '24000', '-b:a', '64k', dst], check=True)
    os.remove(tmp)
async def main():
    eps = []
    for ei, e in enumerate(turns):
        T = []
        for ti, t in enumerate(e['turns']):
            name = f'e{ei+1:02d}_t{ti:02d}.mp3'
            text = clean(' '.join(x['text'] for x in t['lines']))
            await one(text, t['sp'], os.path.join(OUT, name))
            T.append({'sp': t['sp'], 'file': name, 'wait': t['lines'][-1]['wait']})
        eps.append({'title': e['title'], 'turns': T})
        print('episode', ei + 1, 'done')
    open(sys.argv[2], 'w', encoding='utf8').write('window.EPISODES = ' + json.dumps(eps, ensure_ascii=False) + ';')
asyncio.run(main())
