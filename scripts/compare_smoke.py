"""
Compare two smoke-test runs written by scripts/smoke_test.py.

    venv/bin/python scripts/compare_smoke.py baselines/stage0 baselines/stage1a

Prints a markdown table per (video, mode): comments fetched/classified/skipped,
distribution, verdict, verdict metrics, wall time, health-probe latency and how
many sample comments are shared (by SHA-1 fingerprint, no text is stored).
Fields that did not exist in an older stage are shown as "—".
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(run_dir: str) -> dict:
    d = Path(run_dir)
    if not d.is_absolute():
        d = ROOT / d
    runs = {}
    for f in sorted(d.glob('*__*.json')):
        rec = json.loads(f.read_text())
        runs[(rec['video_key'], rec['mode'])] = rec
    summary = json.loads((d / 'summary.json').read_text()) if (d / 'summary.json').exists() else {}
    return {'name': d.name, 'runs': runs, 'summary': summary}


def fmt(v, nd=1):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def dist_str(rec):
    d = rec.get('distribution')
    if not d:
        return '—'
    return f"{d['positive']:.1f} / {d['negative']:.1f} / {d['neutral']:.1f}"


def skipped_str(rec):
    s = rec.get('skipped')
    if s is None:
        return '—'
    parts = [f'{k}={v}' for k, v in s.items() if v]
    return ', '.join(parts) if parts else '0'


def verdict_str(rec):
    if rec.get('http_status') != 200:
        return f"HTTP {rec.get('http_status')}"
    v = rec.get('overall_sentiment', '—')
    if 'verdict_strength' in rec:
        return (
            f"{v} ({rec['verdict_strength']}, net {rec['net_score']:+.2f}, margin {rec['margin_pp']:.1f} pp)"
        )
    if 'overall_confidence' in rec:
        return f"{v} (old 'confidence' {rec['overall_confidence']:.2f})"
    return v


def health_str(rec):
    h = rec.get('health_during_analysis') or {}
    if not h.get('probes'):
        return 'no probes'
    return f"{h['answered_within_timeout']}/{h['probes']} ok, max {fmt(h.get('max_latency_s'), 2)} s"


def stop_str(rec):
    if 'stop_reason' not in rec:
        return '—'
    return rec['stop_reason'] + (' (partial)' if rec.get('partial') else '')


def nepali_samples(rec):
    """Samples with ≥2 Romanized-Nepali marker words (needs smoke_test.py ≥ Stage 1b)."""
    samples = [x for k in ('top_positive', 'top_negative') for x in rec.get(k, [])]
    if not samples or 'markers' not in samples[0]:
        return '—'
    return f"{sum(x['markers']['ne'] >= 2 for x in samples)}/{len(samples)}"


def sample_overlap(a, b):
    def fps(rec):
        return {x['sha1'] for k in ('top_positive', 'top_negative') for x in rec.get(k, [])}

    fa, fb = fps(a), fps(b)
    if not fa and not fb:
        return '—'
    return f'{len(fa & fb)}/{max(len(fa), len(fb))}'


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    old, new = load(sys.argv[1]), load(sys.argv[2])

    print(f"## Smoke comparison: {old['name']} → {new['name']}\n")
    for label, s in (('old', old['summary']), ('new', new['summary'])):
        git = s.get('git', {})
        print(
            f"- {label}: {s.get('timestamp_utc', '?')} · {git.get('branch', '?')}@{git.get('commit', '?')}"
            f"{' (dirty)' if git.get('dirty') else ''} · cold start {fmt(s.get('cold_start_s'), 2)} s"
            f" · idle RSS {fmt(s.get('idle_rss_mb'), 0)} MB · final RSS {fmt(s.get('final_rss_mb'), 0)} MB"
        )
    print()

    keys = sorted(set(old['runs']) | set(new['runs']))
    print(
        '| Video | Mode | Run | Fetched | Classified | Skipped | Pos / Neg / Neu % | Verdict '
        '| Avg model conf | Stop | Wall s | Health during run | Shared samples | NE-looking samples |'
    )
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for key in keys:
        a, b = old['runs'].get(key), new['runs'].get(key)
        for tag, rec in (('old', a), ('new', b)):
            if rec is None:
                print(f'| {key[0]} | {key[1]} | {tag} | (missing) |||||||||||')
                continue
            shared = sample_overlap(a, b) if (tag == 'new' and a and b) else ''
            print(
                f"| {key[0]} | {key[1]} | {tag} | {fmt(rec.get('fetched_count'))} "
                f"| {fmt(rec.get('analyzed_count'))} | {skipped_str(rec)} | {dist_str(rec)} "
                f"| {verdict_str(rec)} | {fmt(rec.get('mean_model_confidence'), 2)} "
                f"| {stop_str(rec)} | {fmt(rec.get('wall_time_s'), 2)} | {health_str(rec)} | {shared} "
                f"| {nepali_samples(rec)} |"
            )

    order_note = {r.get('comment_order') for r in new['runs'].values()} - {None}
    if order_note:
        print(
            f"\nNew run comment order: {', '.join(sorted(order_note))} "
            f"(old run did not record it; Stage 0 used 'time')."
        )


if __name__ == '__main__':
    main()
