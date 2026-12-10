# Labelling guide — gold set v1 (draft)

Status: **v0.1**, used for both independent labelling passes of gold set v1 (method: `docs/PLAN.md` Stage 2.1). We refine it after the owner's resolution and spot-check. Any change is recorded at the bottom with the reason.

## The question
**What attitude does the commenter express, overall, in this comment?** Judge only the text, as a typical viewer of that video would read it. The video title is shown for context; don't guess at intent the text doesn't show.

## Sentiment (pick one)
| Key | Label | Use when | Examples |
|---|---|---|---|
| 1 | **Positive** | Approval, praise, joy, gratitude, affection, excitement, support | "ekdam ramro video dai", "bhai maza aa gaya", "This helped me so much, thank you" |
| 2 | **Negative** | Disapproval, criticism, anger, disgust, disappointment, mockery, complaint | "kasto bakwas content", "time waste yaar", "Worst explanation I've seen" |
| 3 | **Neutral** | No clear attitude: questions, facts, timestamps, requests, tags, plain statements | "kun camera use garnu bhayo?", "2:15 wala part", "Who's here in 2026?" |
| 4 | **Mixed** | Clear positive **and** clear negative attitude, neither dominant | "Song is great but the video quality is bad", "ramro cha tara dherai lamo bhayo" |
| S | **Skip** | Can't be labelled: you can't read the language, spam, gibberish, only a link or mention | — |

Decision rules:
1. **Dominant attitude wins.** If one side is clearly stronger, use it instead of Mixed ("Bit long, but honestly the best tutorial on this" → Positive).
2. **Sadness ≠ negative.** Grief, nostalgia or "I cried" comments are usually affection or appreciation ("RIP legend, we miss you" → Positive). Use Negative only when the commenter disapproves of something.
3. **Questions and requests are Neutral** unless they carry a clear attitude ("Why is this so bad?" → Negative; "Can you make part 2? Loved this" → Positive).
4. **Sarcasm:** label the intended meaning and set flag X ("Wow, great job ruining the song" → Negative + X).
5. **Emoji:** count them as words (😂 on a joke = positive amusement; 😡 = negative). Emoji-only comments: label them if the meaning is clear; otherwise Neutral.
6. **Attitude toward a third party** (e.g. a politician in a news video) counts: label the commenter's attitude.
7. If you hesitate between two labels for more than a few seconds, pick the better one and set **U (unsure)**. Unsure rows get extra attention in review.

## Language (pick one; required unless skipping)
| Key | Tag | Meaning |
|---|---|---|
| E | `en` | English (standard or informal) |
| N | `ne_rom` | Romanized Nepali, mostly Nepali words in Latin script |
| M | `ne_en_mix` | Nepali-English code-mixed: substantial parts in both |
| H | `hi_rom` | Hinglish or Romanized Hindi (incl. Hindi-English code-mixed) |
| D | `ne_dev` | Nepali in Devanagari (alone or with a few Latin words) |
| I | `hi_dev` | Hindi in Devanagari |
| O | `other` | Other languages, emoji-only, numbers-only |

Tips: single English loanwords (video, song, bro) don't make a comment "mixed". Nepali vs Hindi markers: *cha/xa, xaina, ramro, garnu, malai* (Nepali) vs *hai, nahi, accha, bhai, kya, mein* (Hindi). If the comment is mixed Nepali + Hindi, pick the dominant one.

## Flags (optional)
- **X sarcasm/irony:** the intended meaning differs from the literal one.
- **U unsure:** you're not confident in the label.

## What not to do
- Don't look at model predictions or the other annotator's labels while labelling.
- Don't label the video; label the comment.
- Don't spend more than ~15 s on one comment: use U.

## Change log
- v0.1 (2026-12-11): first draft.
