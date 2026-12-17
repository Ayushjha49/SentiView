"""
v2_serving_tweaks.py: two no-retraining tweaks for MuRIL v2, scored on gold (paired bootstrap
against the model as served). Prints results only (no comment text); the numbers are in
reports/error_analysis_muril_v2.md.

    venv/bin/python -m eval.v2_serving_tweaks

  A. Emojis at serving time (mapping fixed before scoring):
     pad   = spaces around every emoji, so an emoji glued to a word no longer turns the word into [UNK];
     words = like pad, plus common emojis replaced by one word (❤ -> love, 😂 -> haha, 🙏 -> thanks, ...).
  B. Prior shift: add b to log p(positive) (positive -> neutral is the largest error cell),
     b tuned on v2's own YouTube validation rows (not gold), then applied to gold.
"""

import csv
import sys

import numpy as np

from eval.error_analysis_v2 import EMOJI, PICTO, STRIP
from eval.evaluate import LATIN_GROUPS, PRIMARY_GROUPS, ROOT, load_gold, macro_f1
from eval.paired import paired_diff

sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import LABELS, OnnxSentimentModel  # noqa: E402

TRAIN = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_f1.csv'
GROUPS = {
    'love': '❤ ♥ 💕 💖 💗 💓 💞 💙 💚 💛 💜 🤍 🖤 ❣ 😍 🥰 😘 🫶 💘',
    'haha': '😂 🤣 😅 😆 😁 😄 😃 😹',
    'smile': '😊 ☺ 🙂 😌 😇',
    'great': '👍 👏 🔥 💯 👌 🤩 🙌 💪',
    'congrats': '🎉 🥳 🎊',
    'thanks': '🙏',
    'sad': '😢 😭 🥺 💔 😞 😔 🥹',
    'angry': '😡 😠 🤬 👎 🤮 😤',
}
WORDS = {e: w for w, es in GROUPS.items() for e in es.split()}


def pad(t):
    return ''.join(f' {g} ' if PICTO.search(g) else g for g in EMOJI.findall(t))


def words(t):
    out, last = [], None
    for g in EMOJI.findall(t):
        if PICTO.search(g):
            w = WORDS.get(STRIP.sub('', g) or g)
            if w and w != last:  # a run of the same emoji becomes one word
                out.append(f' {w} ')
            last = w
        else:
            out.append(g)
            last = None
    return ''.join(out)


def scored(split):
    rs = [r for r in load_gold(split) if r['sentiment'] != 'mixed' and r['lang'] in LATIN_GROUPS]
    return rs, np.array([r['sentiment'] for r in rs]), np.array([r['lang'] for r in rs])


def main():
    m = OnnxSentimentModel(ROOT / 'models' / 'stage4' / 'muril_v2', threads=4)
    rows = load_gold('all')
    ids = [r['item_id'] for r in rows]

    # A. emojis
    preds = {}
    for name, f in [('asis', lambda t: t), ('pad', pad), ('words', words)]:
        p = m.proba([f(r['text']) for r in rows])
        preds[name] = dict(zip(ids, np.array(LABELS)[p.argmax(1)]))
    for split in ('dev', 'test'):
        rs, y, lang = scored(split)
        pr = {k: np.array([v[r['item_id']] for r in rs]) for k, v in preds.items()}
        for k in ('pad', 'words'):
            d = paired_diff(y, lang, pr['asis'], pr[k], 2000)
            per = {
                g: round(
                    macro_f1(y[lang == g], pr[k][lang == g]) - macro_f1(y[lang == g], pr['asis'][lang == g]),
                    3,
                )
                for g in PRIMARY_GROUPS
            }
            print(
                f"A {split} {k:5s} {d['a']:.3f} -> {d['b']:.3f}  diff {d['diff']:+.3f} "
                f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] P={d['p_b_better']:.2f}  "
                f"changed {(pr[k] != pr['asis']).sum()}  per lang {per}"
            )

    # B. prior shift on positive, tuned on v2's YouTube validation rows
    val = [r for r in csv.DictReader(open(TRAIN)) if r['split'] == 'val' and r['source'] != 'semeval']
    lp = np.log(m.proba([r['text'] for r in val]) + 1e-9)
    yv, lv = np.array([r['label'] for r in val]), np.array([r['lang'] for r in val])

    def prim(y, p, lang):
        return np.mean([macro_f1(y[lang == g], p[lang == g]) for g in PRIMARY_GROUPS if (lang == g).any()])

    grid = np.round(np.arange(-1, 1.01, 0.1), 2)
    sc = {b: prim(yv, np.array(LABELS)[(lp + [0, 0, b]).argmax(1)], lv) for b in grid}
    best = max(sc, key=sc.get)
    print(f'B val rows {len(val)}: best b {best} ({sc[best]:.4f}), b=0 ({sc[0.0]:.4f})')
    lg = dict(zip(ids, np.log(m.proba([r['text'] for r in rows]) + 1e-9)))
    for split in ('dev', 'test'):
        rs, y, lang = scored(split)
        P = np.array([lg[r['item_id']] for r in rs])
        a, b = np.array(LABELS)[P.argmax(1)], np.array(LABELS)[(P + [0, 0, best]).argmax(1)]
        d = paired_diff(y, lang, a, b, 2000)
        print(
            f"B {split} b={best}: {d['a']:.3f} -> {d['b']:.3f}  diff {d['diff']:+.3f} "
            f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] P={d['p_b_better']:.2f}  changed {(a != b).sum()}"
        )


if __name__ == '__main__':
    main()
