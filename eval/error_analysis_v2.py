"""
error_analysis_v2.py: error analysis of MuRIL v2 (serve file) on gold-dev + gold-test, and an
emoji check of v2's tokenizer. No retraining.

    venv/bin/python -m eval.error_analysis_v2 [--examples PATH]
    venv/bin/python -m eval.error_analysis_v2 --compare muril_v3    # re-check against a newer model

Inputs
  data/gold/preds_s4_muril_v2_serve_{dev,test}.csv  (eval/muril_v2_gold.py)
  data/gold/gold_v1.jsonl, data/train/stage4_new_include_semeval_f1.csv (v2's trainset)
  models/stage4/muril_v2/tokenizer.json

Scope: Latin-script gold rows that are not "mixed" (the scored rows), dev + test together.
Each error has ONE primary category, assigned by hand after reading every error (CATEGORY
below). Surface features (very short, long, emoji-only, emoji-heavy, emoji glued to a word)
are computed and cross-cut the categories.

Emoji check: an emoji is a grapheme cluster with an Extended_Pictographic or Regional_Indicator
code point; variation selectors and skin tones are stripped when counting. "Known" = the
tokenizer gives at least one token other than [UNK] for the emoji on its own. Text goes
through the server's normalise() first. "Glued" = a whitespace-separated word that holds both
an emoji and a letter: BertPreTokenizer does not split emojis off, so WordPiece turns the
whole word (letters included) into one [UNK].

--compare DIR (e.g. muril_v3, scored first by eval/muril_v2_gold.py --new DIR) adds, on the same
scored rows: the confusion counts of both models (neutral->positive and positive->neutral, overall
and per language, to see whether the newer model became over-positive), what the newer model does
on each of v2's hand-assigned error types (fixed / still wrong), the newer model's new errors
(v2 right, newer wrong; not hand-categorised), and the emoji check with the newer tokenizer.
Errors are counted against the current gold, so a v2 error whose gold label was later changed
(e.g. g242, guide v0.6) or whose v2 label changed with the current cleaning is listed as no longer
an error, and a v2 error that is new under the current cleaning counts as 'uncategorised'.

Output (no comment text): reports/error_analysis_muril_v2_<date>.json,
with --compare reports/error_analysis_<DIR>_vs_v2_<date>.json
--examples writes up to 3 shortened example comments per category to a local file
(keep it out of git: gold text is not published).
"""

import argparse
import collections
import csv
import datetime as dt
import json
import sys

import regex

from eval.evaluate import ROOT

sys.path.insert(0, str(ROOT / 'backend'))
from src.onnx_model import normalise  # noqa: E402

GOLD = ROOT / 'data' / 'gold' / 'gold_v1.jsonl'
TRAIN = ROOT / 'data' / 'train' / 'stage4_new_include_semeval_f1.csv'
TOK = ROOT / 'models' / 'stage4' / 'muril_v2' / 'tokenizer.json'
SCORED_LANGS = ('en', 'ne_rom', 'ne_en_mix', 'hi_rom', 'other')

CATEGORIES = {
    'implicit_praise': 'Implicit praise: approval, nostalgia, wishes, welcome or support with no plain sentiment word',
    'emoji_carried': 'Emoji-carried positive: the sentiment is mainly ❤ or other emojis (all [UNK] for the model)',
    'neutral_vs_positive_rule': 'Neutral by the guide (request, greeting, "love from <place>", suggestion) '
    'but warm words or ❤ make the model say positive',
    'laughter_joke': 'Laughter or banter (😂, 🤣, hahaha) read as negative or positive',
    'negative_word_trap': 'A negative-sounding word in a neutral or positive comment ("underrated", "criticize", "only", "dislike")',
    'implicit_negative': 'Criticism, complaint, boycott call or threat with no strong negative word',
    'sarcasm_mockery': 'Sarcasm, mockery or gloating (e.g. happy about dislikes)',
    'mixed_comparison': 'Comparison or mixed praise and complaint where the gold label follows the overall stance',
    'romanized_slang_spelling': 'Romanized Nepali/Hindi slang, idiom or spelling the model misreads '
    '("babal", "op", "ek no", "dar lagdo", "hawa", "mankhusi")',
    'label_debatable': 'Gold label debatable (both annotators flagged unsure, meaning unclear)',
    'non_target_language': 'Not one of the four target languages (Spanish, Portuguese, Punjabi)',
    'uncategorised': 'A v2 error that appeared after the hand categorisation (not read by hand)',
}

# Primary category per error, assigned by reading every error (2026-12-18).
CATEGORY = {
    # en
    'g001': 'mixed_comparison', 'g029': 'negative_word_trap', 'g043': 'neutral_vs_positive_rule',
    'g046': 'sarcasm_mockery', 'g050': 'implicit_praise', 'g062': 'sarcasm_mockery',
    'g092': 'implicit_negative', 'g096': 'negative_word_trap', 'g114': 'implicit_negative',
    'g121': 'implicit_negative', 'g148': 'emoji_carried', 'g151': 'implicit_praise',
    'g155': 'emoji_carried', 'g160': 'implicit_praise', 'g161': 'implicit_negative',
    'g168': 'implicit_praise', 'g174': 'implicit_praise', 'g183': 'implicit_praise',
    'g197': 'emoji_carried', 'g199': 'emoji_carried', 'g225': 'implicit_negative',
    'g230': 'implicit_praise', 'g239': 'sarcasm_mockery', 'g241': 'implicit_negative',
    'g246': 'negative_word_trap', 'g260': 'implicit_praise', 'g268': 'laughter_joke',
    'g271': 'label_debatable', 'g278': 'sarcasm_mockery', 'g281': 'negative_word_trap',
    'g349': 'sarcasm_mockery', 'g357': 'mixed_comparison', 'g370': 'implicit_praise',
    'g375': 'emoji_carried', 'g415': 'implicit_praise', 'g416': 'mixed_comparison',
    'g418': 'emoji_carried', 'g431': 'sarcasm_mockery', 'g445': 'implicit_negative',
    'g452': 'mixed_comparison', 'g453': 'emoji_carried', 'g467': 'emoji_carried',
    'g475': 'emoji_carried', 'g480': 'implicit_negative', 'g482': 'implicit_praise',
    'g485': 'sarcasm_mockery', 'g493': 'mixed_comparison', 'g524': 'emoji_carried',
    # hi_rom
    'g025': 'implicit_praise', 'g081': 'implicit_praise', 'g090': 'laughter_joke',
    'g101': 'implicit_praise', 'g116': 'implicit_praise', 'g126': 'negative_word_trap',
    'g142': 'romanized_slang_spelling', 'g158': 'implicit_praise', 'g162': 'implicit_praise',
    'g167': 'laughter_joke', 'g202': 'implicit_negative', 'g212': 'romanized_slang_spelling',
    'g242': 'label_debatable', 'g285': 'laughter_joke', 'g309': 'laughter_joke',
    'g323': 'laughter_joke', 'g410': 'laughter_joke', 'g414': 'laughter_joke',
    'g426': 'mixed_comparison', 'g460': 'implicit_praise', 'g463': 'mixed_comparison',
    'g466': 'sarcasm_mockery', 'g520': 'mixed_comparison', 'g522': 'romanized_slang_spelling',
    'g527': 'implicit_praise', 'g528': 'implicit_negative', 'g555': 'label_debatable',
    'g556': 'implicit_negative', 'g561': 'sarcasm_mockery', 'g569': 'mixed_comparison',
    'g570': 'negative_word_trap', 'g592': 'emoji_carried', 'g600': 'neutral_vs_positive_rule',
    'g601': 'neutral_vs_positive_rule',
    # ne_en_mix
    'g058': 'negative_word_trap', 'g093': 'implicit_negative', 'g127': 'implicit_praise',
    'g211': 'romanized_slang_spelling', 'g315': 'implicit_negative', 'g331': 'implicit_praise',
    'g377': 'implicit_negative', 'g395': 'romanized_slang_spelling', 'g623': 'implicit_praise',
    'g633': 'neutral_vs_positive_rule', 'g637': 'neutral_vs_positive_rule',
    'g641': 'neutral_vs_positive_rule', 'g642': 'neutral_vs_positive_rule',
    'g654': 'neutral_vs_positive_rule', 'g660': 'neutral_vs_positive_rule',
    # ne_rom
    'g006': 'romanized_slang_spelling', 'g030': 'romanized_slang_spelling',
    'g049': 'romanized_slang_spelling', 'g056': 'implicit_praise', 'g086': 'negative_word_trap',
    'g089': 'implicit_praise', 'g135': 'negative_word_trap', 'g189': 'laughter_joke',
    'g196': 'romanized_slang_spelling', 'g217': 'negative_word_trap', 'g232': 'label_debatable',
    'g238': 'neutral_vs_positive_rule', 'g255': 'romanized_slang_spelling',
    'g269': 'romanized_slang_spelling', 'g283': 'label_debatable', 'g294': 'romanized_slang_spelling',
    'g329': 'implicit_negative', 'g343': 'emoji_carried', 'g388': 'implicit_praise',
    'g434': 'romanized_slang_spelling', 'g451': 'mixed_comparison', 'g468': 'label_debatable',
    # other (Spanish, Portuguese, Punjabi)
    **{i: 'non_target_language' for i in (
        'g061 g068 g075 g084 g240 g261 g308 g318 g503 g505 g506 g510 g530 g532 g546 g549 '
        'g551 g559 g566 g573 g575 g593'
    ).split()},
}  # fmt: skip

EMOJI = regex.compile(r'\X')
PICTO = regex.compile(r'[\p{Extended_Pictographic}\p{Regional_Indicator}]')
STRIP = regex.compile('[️︎\U0001f3fb-\U0001f3ff‍]')
LETTER = regex.compile(r'\p{L}')


def emojis(text):
    out = []
    for g in EMOJI.findall(text):
        if PICTO.search(g):
            out.append(STRIP.sub('', g) or g)
    return out


def features(text):
    words = text.split()
    em = emojis(text)
    letters = len(LETTER.findall(text))
    return {
        'very_short': len(words) <= 3,
        'long': len(words) >= 40,
        'emoji_only': bool(em) and letters == 0,
        'emoji_heavy': len(em) >= 3,
        'emoji_glued_to_word': any(emojis(w) and LETTER.search(w) for w in words),
    }


def emoji_stats(texts, tok, unk_id):
    counts = collections.Counter()
    glued_comments = with_emoji = lost_words = 0
    for t in texts:
        t = normalise(t)
        em = emojis(t)
        counts.update(em)
        if em:
            with_emoji += 1
        glued = [w for w in t.split() if emojis(w) and LETTER.search(w)]
        if glued:
            glued_comments += 1
            lost_words += len(glued)
    known = {e: any(i != unk_id for i in tok.encode(e, add_special_tokens=False).ids) for e in counts}
    total = sum(counts.values())
    unk = sum(n for e, n in counts.items() if not known[e])
    return {
        'comments': len(texts),
        'comments_with_emoji': with_emoji,
        'emoji_occurrences': total,
        'distinct_emojis': len(counts),
        'share_of_emoji_occurrences_unk': round(unk / total, 4) if total else None,
        'distinct_emojis_known': sum(known.values()),
        'comments_with_word_lost_to_glued_emoji': glued_comments,
        'words_lost_to_glued_emoji': lost_words,
        'top20': [{'emoji': e, 'count': n, 'known': known[e]} for e, n in counts.most_common(20)],
    }


def compare(d, scored, errors, gold, langs, direction):
    """v2 vs the newer model d on the same scored gold rows (see the module docstring)."""
    from tokenizers import Tokenizer

    new = {}
    for split in ('dev', 'test'):
        for p in csv.DictReader(open(ROOT / 'data' / 'gold' / f'preds_s4_{d}_serve_{split}.csv')):
            new[p['item_id']] = p['pred']
    v2_err = {e['item_id'] for e in errors}
    target = [r for r in scored if r['lang'] != 'other']

    def confusion(rows, key):
        c = collections.Counter(f"{r['sentiment']}->{key(r)}" for r in rows if r['sentiment'] != key(r))
        return {k: c.get(k, 0) for k in ('neutral->positive', 'positive->neutral')} | {
            'all_errors': sum(c.values()),
            'pred_positive': sum(key(r) == 'positive' for r in rows),
            'gold_positive': sum(r['sentiment'] == 'positive' for r in rows),
            'pred_neutral': sum(key(r) == 'neutral' for r in rows),
            'gold_neutral': sum(r['sentiment'] == 'neutral' for r in rows),
            'all_directions': dict(c.most_common()),
        }

    def both(rows):
        return {'v2': confusion(rows, lambda r: r['pred']), d: confusion(rows, lambda r: new[r['item_id']])}

    by_cat = collections.defaultdict(list)
    for e in errors:
        by_cat[CATEGORY.get(e['item_id'], 'uncategorised')].append(e)
    recheck = {}
    for c in sorted(by_cat, key=lambda c: -len(by_cat[c])):
        es = by_cat[c]
        still = [e for e in es if new[e['item_id']] != e['sentiment']]
        recheck[c] = {
            'v2_errors': len(es),
            f'fixed_by_{d}': len(es) - len(still),
            'still_wrong': len(still),
            'still_wrong_direction': direction([{**e, 'pred': new[e['item_id']]} for e in still]),
            'still_wrong_ids': sorted(e['item_id'] for e in still),
        }
    added = [
        {**r, 'pred': new[r['item_id']]}
        for r in scored
        if r['item_id'] not in v2_err and new[r['item_id']] != r['sentiment']
    ]
    tok_path = ROOT / 'models' / 'stage4' / d / 'tokenizer.json'
    tok = Tokenizer.from_file(str(tok_path))
    return {
        'date': dt.date.today().isoformat(),
        'models': {'v2': 'models/stage4/muril_v2 (serve file)', d: f'models/stage4/{d} (serve file)'},
        'scope': 'gold dev + test, Latin script, not mixed; confusion counts on the four target languages '
        '(other excluded), error types on all scored rows as in the v2 analysis',
        'scored': len(scored),
        'scored_target_langs': len(target),
        'errors': {'v2': len(errors), d: sum(new[r['item_id']] != r['sentiment'] for r in scored)},
        'categorised_v2_errors_no_longer_errors': sorted(set(CATEGORY) - v2_err),
        'uncategorised_v2_errors': sorted(v2_err - set(CATEGORY)),
        'confusion_target_langs': both(target),
        'confusion_per_lang': {g: both([r for r in scored if r['lang'] == g]) for g in langs},
        'v2_error_types_recheck': recheck,
        f'new_errors_in_{d}': {
            'n': len(added),
            'per_lang': {g: sum(e['lang'] == g for e in added) for g in langs},
            'direction': direction(added),
            'item_ids': sorted(e['item_id'] for e in added),
        },
        'emoji_gold_all': {
            'tokenizer': str(tok_path.relative_to(ROOT)),
            **emoji_stats([g['text'] for g in gold.values()], tok, tok.token_to_id('[UNK]')),
        },
    }


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', help='local file for example comments (not for git)')
    ap.add_argument('--compare', help='newer model folder under models/stage4, e.g. muril_v3')
    args = ap.parse_args()

    gold = {json.loads(line)['item_id']: json.loads(line) for line in GOLD.open()}
    scored, errors = [], []
    for split in ('dev', 'test'):
        for p in csv.DictReader(open(ROOT / 'data' / 'gold' / f'preds_s4_muril_v2_serve_{split}.csv')):
            r = gold[p['item_id']]
            if r['sentiment'] == 'mixed' or r['lang'] not in SCORED_LANGS:
                continue
            row = {**r, 'split': split, 'pred': p['pred'], 'feat': features(normalise(r['text']))}
            scored.append(row)
            if r['sentiment'] != p['pred']:
                errors.append(row)
    ids = {e['item_id'] for e in errors}
    # v2 errors that appeared after the hand categorisation (e.g. from the later emoji spacing in
    # clean()) have no hand-assigned type: they are counted as 'uncategorised'
    uncategorised = sorted(ids - set(CATEGORY))
    no_longer = sorted(set(CATEGORY) - ids)  # gold label changed or v2's label changed with the cleaning

    by_cat = collections.defaultdict(list)
    for e in errors:
        by_cat[CATEGORY.get(e['item_id'], 'uncategorised')].append(e)
    cats = sorted(by_cat, key=lambda c: -len(by_cat[c]))
    langs = list(SCORED_LANGS)

    def direction(rows):
        return dict(collections.Counter(f"{r['sentiment']}->{r['pred']}" for r in rows).most_common())

    feat_names = list(features('x'))
    out = {
        'date': dt.date.today().isoformat(),
        'model': 'models/stage4/muril_v2 (serve file model.w8_a8_e8.onnx)',
        'scope': 'gold dev + test, Latin script, not mixed; other = non-target languages '
        '(not in the primary metric)',
        'scored': len(scored),
        'errors': len(errors),
        'categorised_but_no_longer_errors_after_gold_changes': no_longer,
        'uncategorised_new_v2_errors': uncategorised,
        'errors_per_lang': {
            g: {
                'errors': sum(e['lang'] == g for e in errors),
                'scored': sum(r['lang'] == g for r in scored),
            }
            for g in langs
        },
        'direction': direction(errors),
        'categories': {
            c: {
                'definition': CATEGORIES[c],
                'n': len(by_cat[c]),
                'per_lang': {g: sum(e['lang'] == g for e in by_cat[c]) for g in langs},
                'direction': direction(by_cat[c]),
                'item_ids': sorted(e['item_id'] for e in by_cat[c]),
            }
            for c in cats
        },
        'surface_features': {
            f: {
                'errors_with': sum(e['feat'][f] for e in errors),
                'scored_with': sum(r['feat'][f] for r in scored),
                'error_rate_with': round(
                    sum(e['feat'][f] for e in errors) / max(1, sum(r['feat'][f] for r in scored)), 3
                ),
                'error_rate_without': round(
                    sum(not e['feat'][f] for e in errors) / max(1, sum(not r['feat'][f] for r in scored)), 3
                ),
            }
            for f in feat_names
        },
    }

    tok = Tokenizer.from_file(str(TOK))
    unk = tok.token_to_id('[UNK]')
    vocab_emoji = [w for w in tok.get_vocab() if PICTO.search(w)]
    train = list(csv.DictReader(open(TRAIN)))
    out['emoji'] = {
        'tokenizer': str(TOK.relative_to(ROOT)),
        'vocab_entries_with_an_emoji': len(vocab_emoji),
        'gold_all': emoji_stats([g['text'] for g in gold.values()], tok, unk),
        'trainset': emoji_stats([r['text'] for r in train], tok, unk),
        'trainset_by_source': {
            s: emoji_stats([r['text'] for r in train if r['source'] == s], tok, unk)['comments_with_emoji']
            for s in sorted({r['source'] for r in train})
        },
    }

    if args.compare:
        path = ROOT / 'reports' / f'error_analysis_{args.compare}_vs_v2_{out["date"]}.json'
        res = compare(args.compare, scored, errors, gold, langs, direction)
        path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n')
        print(f'-> {path.relative_to(ROOT)}')
        return
    path = ROOT / 'reports' / f'error_analysis_muril_v2_{out["date"]}.json'
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(f'-> {path.relative_to(ROOT)}')

    if args.examples:
        with open(args.examples, 'w') as fh:
            for c in cats:
                fh.write(f'## {c} ({len(by_cat[c])})\n')
                for e in by_cat[c][:3]:
                    t = ' '.join(e['text'].split())
                    fh.write(
                        f"- {e['item_id']} {e['lang']} {e['sentiment']}->{e['pred']}: {t[:110]}{'…' if len(t) > 110 else ''}\n"
                    )


if __name__ == '__main__':
    main()
