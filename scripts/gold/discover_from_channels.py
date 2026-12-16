"""
For each seed video, find its channel and list the channel's 50 most recent
uploads with comment counts (metadata only: videos.list + playlistItems.list,
~2 quota units per channel; no comments fetched). Prints the top uploads by
comment count. Writes data/gold/channel_uploads.json (gitignored).

USAGE: venv/bin/python scripts/gold/discover_from_channels.py SEED_ID[:label] ...
"""

import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / 'backend' / '.env')
API = 'https://www.googleapis.com/youtube/v3'
S = requests.Session()
S.headers['X-Goog-Api-Key'] = os.environ['YOUTUBE_API_KEY']
units = 0


def get(path, **params):
    global units
    units += 1
    r = S.get(f'{API}/{path}', params=params, timeout=15)
    if not r.ok:
        raise SystemExit(f'{path} failed: HTTP {r.status_code}')
    return r.json()


def videos(ids):
    out = {}
    for i in range(0, len(ids), 50):
        for it in get('videos', part='snippet,statistics,liveStreamingDetails', id=','.join(ids[i : i + 50]))[
            'items'
        ]:
            sn, st = it['snippet'], it.get('statistics', {})
            out[it['id']] = {
                'title': sn['title'],
                'channel': sn['channelTitle'],
                'channel_id': sn['channelId'],
                'published': sn['publishedAt'][:10],
                'views': int(st.get('viewCount', 0)),
                'comments': int(st['commentCount']) if 'commentCount' in st else None,
                'live': 'liveStreamingDetails' in it,
            }
    return out


seeds = [a.split(':')[0] for a in sys.argv[1:]]
labels = {a.split(':')[0]: (a.split(':')[1] if ':' in a else '') for a in sys.argv[1:]}
seed_meta = videos(seeds)
result = {}
for vid in seeds:
    ch = seed_meta[vid]['channel_id']
    uploads = 'UU' + ch[2:]
    items = get('playlistItems', part='contentDetails', playlistId=uploads, maxResults=50)['items']
    ups = videos([it['contentDetails']['videoId'] for it in items])
    top = sorted(
        (v for v in ups.items() if (v[1]['comments'] or 0) >= 150), key=lambda kv: -kv[1]['comments']
    )[:6]
    result[seed_meta[vid]['channel']] = {'label': labels[vid], 'uploads': ups}
    print(
        f"\n## {seed_meta[vid]['channel']} ({labels[vid]}): {len(ups)} recent uploads, "
        f"{sum((v['comments'] or 0) >= 150 for v in ups.values())} with ≥150 comments"
    )
    for k, v in top:
        print(
            f"  {k}  {v['comments']:>6,}  {v['published']}{' LIVE' if v['live'] else ''}  {v['title'][:70]}"
        )

out = ROOT / 'data' / 'gold' / 'channel_uploads.json'
out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
print(f'\nquota units used: {units}')
