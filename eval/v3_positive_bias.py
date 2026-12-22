"""
v3_positive_bias.py: option A for MuRIL v3's positive lean, no retraining. A bias is added to
v3's positive logit (negative = stricter), tuned only on v3's own held-out validation rows that
are YouTube comments; then tuned v3 is scored against v2 on gold-dev and gold-test.

    venv/bin/python -m eval.v3_positive_bias [--boot 1000]              # v4 (the default model)
    venv/bin/python -m eval.v3_positive_bias --model muril_vN --val data/train/<its trainset>.csv

--model/--val run the same procedure for another model folder, tuned on that model's own
held-out val split. The default is v4; v3 (models/stage4/muril_v3, trainset
stage4_new_include_semeval_v3x2_f1.csv) was deleted after v4 replaced it, and its results stay in
reports/v3_positive_bias_2026-12-22.json. v3 and v4 share the same 5,604 val rows.

Tuning data: data/train/stage4_new_include_semeval_v3_f1.csv, split=val, source != semeval
(the college YouTube set, the v3 pool and the gold-era pool; the SemEval tweets are left out),
the same choice as eval/v2_serving_tweaks.py. Gold is never used for tuning.

Procedure, fixed on 2026-12-22 before any tuned gold number was read:
  1. Global bias b on the positive logit, grid -2.00 .. +0.50 in steps of 0.05, chosen to
     maximise the primary metric (mean macro-F1 over ne_rom, ne_en_mix, hi_rom, en) on the val
     rows; ties go to the smallest |b|. Adding b to the logit = adding b to log p(positive).
  2. Optional extra bias for Roman Nepali: the server cannot see gold's human language tags, so
     the group is the server's word-list guess (backend/src/lang_markers.guess_language ==
     'ne_rom'), on val and on gold alike. b_ne (same grid) is added on top of b for those rows
     only, chosen on val the same way. It is kept only if it raises the val primary metric by
     at least 0.005 over the global bias alone; otherwise the global bias is the candidate.
  3. The candidate is scored on gold-dev and gold-test against v2 as served, with the switch rule
     written before the v3 numbers (eval/muril_v2_gold.py, "v3 vs v2 (--rule v3)"):
     (a) gold-test P(tuned v3 better on primary) >= 0.9 and gold-dev diff > 0;
     (b) no language with a paired CI entirely below 0 on dev or test;
     (c) quantization/speed/RAM: as for the model without bias (the bias costs nothing);
         checked by quant_check.py and muril_v2_gold.py, not here.
     Hinglish (hi_rom) direction is reported as well.

Output (no comment text): reports/<vN>_positive_bias_<date>.json (v3_positive_bias_... for v3)
Predictions: data/gold/preds_s4_<model>_bias_*.csv (gitignored)
"""

import argparse
import collections
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from eval.evaluate import LATIN_GROUPS, PRIMARY_GROUPS, ROOT, evaluate, load_gold, macro_f1
from eval.muril_v2_gold import serve_file
from eval.paired import paired_diff
from eval.stage4_gold import lang_ci

sys.path.insert(0, str(ROOT / 'backend'))
from src.lang_markers import guess_language  # noqa: E402
from src.onnx_model import LABELS, OnnxSentimentModel  # noqa: E402

VAL = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_v3_f1.csv'
GRID = np.round(np.arange(-2.0, 0.5001, 0.05), 2)
POS = LABELS.index('positive')
MIN_GAIN_NE = 0.005


def primary(y, pred, lang):
    return float(
        np.mean([macro_f1(y[lang == g], pred[lang == g]) for g in PRIMARY_GROUPS if (lang == g).any()])
    )


def biased(logp, ne_mask, b, b_ne=0.0):
    z = logp.copy()
    z[:, POS] += b + b_ne * ne_mask
    return z


def labels_of(z):
    return np.array(LABELS)[z.argmax(1)]


def best(scores):
    top = max(scores.values())
    return min((k for k, v in scores.items() if v >= top - 1e-12), key=abs)


def confusion(y, pred):
    c = collections.Counter(f'{a}->{b}' for a, b in zip(y, pred) if a != b)
    return {
        'neutral->positive': c.get('neutral->positive', 0),
        'positive->neutral': c.get('positive->neutral', 0),
        'negative->positive': c.get('negative->positive', 0),
        'all_errors': int(sum(c.values())),
        'pred_positive': int((pred == 'positive').sum()),
        'gold_positive': int((y == 'positive').sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--model', default='muril_v4', help='model folder under models/stage4')
    ap.add_argument('--val', default=str(VAL), help="the model's trainset (its val split is used)")
    args = ap.parse_args()
    VAL_ = Path(args.val)
    tag = args.model.rsplit('_', 1)[1]  # muril_v4 -> v4
    nserve, nbias = f's4_{args.model}_serve', f's4_{args.model}_bias'
    v2 = OnnxSentimentModel(
        ROOT / 'models' / 'stage4' / 'muril_v2', threads=4, model_file=serve_file('muril_v2')
    )
    model = OnnxSentimentModel(
        ROOT / 'models' / 'stage4' / args.model, threads=4, model_file=serve_file(args.model)
    )

    # 1-2. tune on the model's own YouTube val rows
    val = [r for r in csv.DictReader(open(VAL_)) if r['split'] == 'val' and r['source'] != 'semeval']
    yv, lv = np.array([r['label'] for r in val]), np.array([r['lang'] for r in val])
    nev = np.array([guess_language(r['text']) == 'ne_rom' for r in val], dtype=float)
    lpv = np.log(model.proba([r['text'] for r in val]) + 1e-9)
    s_glob = {float(b): primary(yv, labels_of(biased(lpv, nev, b)), lv) for b in GRID}
    b = best(s_glob)
    s_ne = {float(x): primary(yv, labels_of(biased(lpv, nev, b, x)), lv) for x in GRID}
    b_ne = best(s_ne)
    use_ne = s_ne[b_ne] >= s_glob[b] + MIN_GAIN_NE
    if not use_ne:
        b_ne = 0.0
    pv0, pvb = labels_of(lpv), labels_of(biased(lpv, nev, b, b_ne))
    tuning = {
        'data': f'{VAL_.name}, split=val, source != semeval ({len(val)} rows; '
        + ', '.join(f'{k} {v}' for k, v in collections.Counter(r['source'] for r in val).most_common())
        + ')',
        'grid': [float(GRID[0]), float(GRID[-1]), 0.05],
        'global_bias': b,
        'val_primary_b0': round(s_glob[0.0], 4),
        'val_primary_global': round(s_glob[b], 4),
        'ne_rom_extra_bias_best': float(best(s_ne)),
        'val_primary_with_ne_rom_bias': round(s_ne[best(s_ne)], 4),
        'ne_rom_bias_kept': bool(use_ne),
        'ne_rom_bias_used': b_ne,
        'val_rows_guessed_ne_rom': int(nev.sum()),
        'val_primary_curve': {f'{k:+.2f}': round(v, 4) for k, v in s_glob.items()},
        'val_per_lang_b0': {g: round(macro_f1(yv[lv == g], pv0[lv == g]), 4) for g in PRIMARY_GROUPS},
        'val_per_lang_tuned': {g: round(macro_f1(yv[lv == g], pvb[lv == g]), 4) for g in PRIMARY_GROUPS},
        'val_confusion_b0': confusion(yv[np.isin(lv, PRIMARY_GROUPS)], pv0[np.isin(lv, PRIMARY_GROUPS)]),
        'val_confusion_tuned': confusion(yv[np.isin(lv, PRIMARY_GROUPS)], pvb[np.isin(lv, PRIMARY_GROUPS)]),
    }
    print('tuning:', {k: v for k, v in tuning.items() if k != 'val_primary_curve'}, flush=True)

    # 3. gold: write probability files and score them with the shared evaluate()
    rows = load_gold('all')
    neg = np.array([guess_language(r['text']) == 'ne_rom' for r in rows], dtype=float)
    texts = [r['text'] for r in rows]
    lp3 = np.log(model.proba(texts) + 1e-9)
    z = biased(lp3, neg, b, b_ne)
    probs = {
        's4_muril_v2_serve': v2.proba(texts),
        nserve: np.exp(lp3),
        nbias: np.exp(z) / np.exp(z).sum(1, keepdims=True),
    }
    paths = {}
    for name, p in probs.items():
        paths[name] = ROOT / 'data' / 'gold' / f'preds_{name}_raw.csv'
        with paths[name].open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['item_id', 'p_negative', 'p_neutral', 'p_positive'])
            for r, x in zip(rows, p):
                w.writerow([r['item_id'], *[f'{v:.6f}' for v in x]])

    out = {
        'date': dt.date.today().isoformat(),
        'model': f'models/stage4/{args.model} ({serve_file(args.model)})',
        'procedure_and_rule': __doc__.split('Procedure, fixed on ')[1].split('\n\nOutput')[0],
        'tuning': tuning,
    }
    for split in ('dev', 'test'):
        srows = load_gold(split)
        keep = np.array([x['sentiment'] != 'mixed' and x['lang'] in LATIN_GROUPS for x in srows])
        y = np.array([x['sentiment'] for x in srows])[keep]
        lang = np.array([x['lang'] for x in srows])[keep]
        res, preds = {}, {}
        for name, path in paths.items():
            r = evaluate(name, srows, {}, args.boot, str(path), f'_{split}')
            pr = {
                p['item_id']: p['pred']
                for p in csv.DictReader(open(ROOT / 'data' / 'gold' / f'preds_{name}_{split}.csv'))
            }
            preds[name] = np.array([pr[x['item_id']] for x in srows])[keep]
            tgt = np.isin(lang, PRIMARY_GROUPS)
            res[name] = {
                'primary': r['primary_metric']['value'],
                'primary_ci': r['bootstrap_95ci']['primary_macro_f1'],
                'per_lang': {g: r['per_language'][g]['macro_f1'] for g in PRIMARY_GROUPS},
                'per_lang_ci': lang_ci(y, preds[name], lang, args.boot),
                'confusion_target_langs': confusion(y[tgt], preds[name][tgt]),
                'confusion_per_lang': {
                    g: confusion(y[lang == g], preds[name][lang == g]) for g in PRIMARY_GROUPS
                },
            }
        pa = preds['s4_muril_v2_serve']
        paired = {}
        for other in (nbias, nserve):
            pb = preds[other]
            d = {'primary': paired_diff(y, lang, pa, pb, 2000)}
            for g in PRIMARY_GROUPS:

                def one(yy, pp, ll, g=g):
                    return macro_f1(yy[ll == g], pp[ll == g])

                d[g] = paired_diff(y, lang, pa, pb, 2000, metric=one)
            paired[other.replace(f's4_{args.model}_', f'{tag}_') + '_minus_v2'] = d
        out[f'gold_{split}'] = {
            'n_latin_scored': int(len(y)),
            'configs': res,
            'paired': paired,
            'labels_changed_by_bias': int((preds[nbias] != preds[nserve]).sum()),
        }
        print(f'\n## gold-{split} (n={len(y)})')
        for n, r in res.items():
            c = r['confusion_target_langs']
            print(
                f"{n:20s} {r['primary']:.3f} [{r['primary_ci'][0]:.3f}, {r['primary_ci'][1]:.3f}]  "
                + '  '.join(f"{g} {r['per_lang'][g]:.3f}" for g in PRIMARY_GROUPS)
                + f"  neu->pos {c['neutral->positive']} pos->neu {c['positive->neutral']} errors {c['all_errors']}"
            )
        for k, v in paired[f'{tag}_bias_minus_v2'].items():
            print(
                f"bias {tag}-v2 {k:10s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] P={v['p_b_better']:.2f}"
            )

    t, dv = (
        out['gold_test']['paired'][f'{tag}_bias_minus_v2'],
        out['gold_dev']['paired'][f'{tag}_bias_minus_v2'],
    )
    a = t['primary']['p_b_better'] >= 0.9 and dv['primary']['diff'] > 0
    drops = [f'{s} {g}' for s, d in (('dev', dv), ('test', t)) for g in PRIMARY_GROUPS if d[g]['ci'][1] < 0]
    out['rule_result'] = {
        'a_overall_gain': bool(a),
        'b_no_language_clearly_drops': not drops,
        'languages_with_ci_below_0': drops,
        'c_speed_ram_quant': True,
        'hi_rom_diff_dev_test': [round(dv['hi_rom']['diff'], 3), round(t['hi_rom']['diff'], 3)],
        'passes': bool(a and not drops),
    }
    print('rule:', out['rule_result'])
    path = ROOT / 'reports' / f'{tag}_positive_bias_{out["date"]}.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(f'-> {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
