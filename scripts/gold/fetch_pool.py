"""
Fetch the candidate comment pool for the gold set.

For every video in scripts/gold/videos_v1.json (must be approved) this fetches up to
--per-video top-level comments with order=relevance and writes them to the gitignored
data/gold/pool_v1.jsonl. Stored fields: comment_id, video_id, channel, text, likes,
published. No author names are stored.

Quota: 1 unit per videos.list call (50 IDs) + 1 unit per commentThreads page (100).
The script stops before exceeding --max-units.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
API = 'https://www.googleapis.com/youtube/v3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-video', type=int, default=200)
    ap.add_argument('--max-units', type=int, default=120)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'gold' / 'pool_v1.jsonl'))
    ap.add_argument('--videos', default=str(ROOT / 'scripts' / 'gold' / 'videos_v1.json'))
    args = ap.parse_args()

    load_dotenv(ROOT / 'backend' / '.env')
    key = os.getenv('YOUTUBE_API_KEY')
    if not key:
        sys.exit('YOUTUBE_API_KEY not set')
    headers = {'X-Goog-Api-Key': key}

    spec = json.loads(Path(args.videos).read_text())
    if not spec.get('approved'):
        sys.exit('videos_v1.json is not approved')
    videos = spec['videos']
    units = 0

    # Channel names (for the per-channel cap) via videos.list.
    channel = {}
    ids = [v['id'] for v in videos]
    for i in range(0, len(ids), 50):
        r = requests.get(
            f'{API}/videos',
            params={'part': 'snippet', 'id': ','.join(ids[i : i + 50])},
            headers=headers,
            timeout=15,
        )
        units += 1
        r.raise_for_status()
        for it in r.json().get('items', []):
            channel[it['id']] = it['snippet']['channelId']

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_total = 0
    with out.open('w', encoding='utf-8') as f:
        for v in videos:
            vid, got, token = v['id'], 0, None
            while got < args.per_video:
                if units >= args.max_units:
                    print(f'stopping: quota budget {args.max_units} reached')
                    break
                params = {
                    'part': 'snippet',
                    'videoId': vid,
                    'order': 'relevance',
                    'maxResults': 100,
                    'textFormat': 'plainText',
                }
                if token:
                    params['pageToken'] = token
                r = requests.get(f'{API}/commentThreads', params=params, headers=headers, timeout=20)
                units += 1
                if not r.ok:
                    print(f'{vid}: HTTP {r.status_code}, skipped')
                    break
                data = r.json()
                for it in data.get('items', []):
                    s = it['snippet']['topLevelComment']['snippet']
                    f.write(
                        json.dumps(
                            {
                                'comment_id': it['snippet']['topLevelComment']['id'],
                                'video_id': vid,
                                'channel': channel.get(vid, ''),
                                'cat': v.get('cat', ''),
                                'text': s.get('textOriginal') or s.get('textDisplay', ''),
                                'likes': s.get('likeCount', 0),
                                'published': s.get('publishedAt', '')[:10],
                            },
                            ensure_ascii=False,
                        )
                        + '\n'
                    )
                    got += 1
                token = data.get('nextPageToken')
                if not token:
                    break
            n_total += got
            print(f'{vid}  {v.get("cat", ""):<12} {got:>4} comments')
    print(f'\ntotal comments: {n_total}   quota units used: {units}')


if __name__ == '__main__':
    main()
