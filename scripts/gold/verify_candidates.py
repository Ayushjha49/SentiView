"""
Verify gold-set candidate videos with videos.list (metadata only, 1 quota unit
per 50 IDs; no comments fetched). Writes data/gold/candidates_meta.json (gitignored)
and prints a table.
"""
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / 'backend' / '.env')
KEY = os.getenv('YOUTUBE_API_KEY')
if not KEY:
    sys.exit('YOUTUBE_API_KEY not set')

cand = json.loads((ROOT / 'scripts' / 'gold' / 'candidates.json').read_text())['candidates']
ids = [(cat, vid) for cat, vids in cand.items() for vid in vids]
meta, units = {}, 0
for i in range(0, len(ids), 50):
    chunk = [vid for _, vid in ids[i:i + 50]]
    r = requests.get('https://www.googleapis.com/youtube/v3/videos',
                     params={'part': 'snippet,statistics', 'id': ','.join(chunk), 'maxResults': 50},
                     headers={'X-Goog-Api-Key': KEY}, timeout=15)
    units += 1
    if not r.ok:
        sys.exit(f'videos.list failed: HTTP {r.status_code}')
    for it in r.json().get('items', []):
        sn, st = it['snippet'], it.get('statistics', {})
        meta[it['id']] = {'title': sn.get('title', ''), 'channel': sn.get('channelTitle', ''),
                          'published': sn.get('publishedAt', '')[:10],
                          'views': int(st.get('viewCount', 0)),
                          'comments': int(st['commentCount']) if 'commentCount' in st else None,
                          'audio_lang': sn.get('defaultAudioLanguage')}

out = ROOT / 'data' / 'gold' / 'candidates_meta.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({vid: {'category': cat, **meta.get(vid, {'missing': True})} for cat, vid in ids},
                          indent=1, ensure_ascii=False))
for cat, vid in ids:
    m = meta.get(vid)
    if not m:
        print(f'{cat:<11} {vid}  NOT FOUND (private/deleted)')
    else:
        c = 'disabled' if m['comments'] is None else f"{m['comments']:>7,}"
        print(f"{cat:<11} {vid}  comments {c}  {m['published']}  {m['channel'][:22]:<22}  {m['title'][:60]}")
print(f'\nquota units used: {units}')
