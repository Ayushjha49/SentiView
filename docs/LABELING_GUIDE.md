# Labelling guide — gold set v1 (draft)

Status: **v0.7** (mockery needs an insult, pleas for a person, milestone calls, emoji-only rule in v0.7; prayers/wishes, welcomes, real disasters, slogans, positive-part tie-break and titles in v0.6; comparison example for Mixed in v0.5; support calls rule 8 in v0.4; rule 7 added after the owner's resolutions in v0.2; NE vs NE-EN language rule in v0.3; v0.1 was used for both independent labelling passes of gold set v1; method: `docs/PLAN.md` Stage 2.1). We refine it after the owner's resolution and spot-check. Any change is recorded at the bottom with the reason.

## The question
**What attitude does the commenter express, overall, in this comment?** Judge only the text, as a typical viewer of that video would read it. The video title is shown for context; don't guess at intent the text doesn't show.

## Sentiment (pick one)
| Key | Label | Use when | Examples |
|---|---|---|---|
| 1 | **Positive** | Approval, praise, joy, gratitude, affection, excitement, support | "ekdam ramro video dai", "bhai maza aa gaya", "This helped me so much, thank you" |
| 2 | **Negative** | Disapproval, criticism, anger, disgust, disappointment, insulting mockery (rule 7), complaint | "kasto bakwas content", "time waste yaar", "Worst explanation I've seen" |
| 3 | **Neutral** | No clear attitude: questions, facts, timestamps, requests, tags, plain statements | "kun camera use garnu bhayo?", "2:15 wala part", "Who's here in 2026?" |
| 4 | **Mixed** | Clear positive **and** clear negative attitude, neither dominant | "Song is great but the video quality is bad", "ramro cha tara dherai lamo bhayo" |
| S | **Skip** | Can't be labelled: you can't read the language, spam, gibberish, only a link or mention | — |

Decision rules:
1. **Dominant attitude wins.** If one side is clearly stronger, use it instead of Mixed ("Bit long, but honestly the best tutorial on this" → Positive).
2. **Sadness ≠ negative.** Grief, nostalgia or "I cried" comments are not Negative unless the commenter disapproves of something. They are Positive only when appreciation or affection is stated ("RIP legend, we miss you", "this song makes me miss him… loved the lyrics" → Positive); a personal sad story or heartbreak with no stated appreciation is Neutral (rule 7).
   **Real disasters and tragedies (added v0.6):** distress or sadness about a real disaster or tragedy (floods, accidents, deaths in the news) is **Negative** ("So many people lost their homes 😢", "this flood is terrible"). Grief for a person and tributes stay as above ("RIP legend, we miss you" → Positive). A prayer for the victims is Positive (rule 7).
3. **Questions and requests are Neutral** unless they carry a clear attitude ("Why is this so bad?" → Negative; "Can you make part 2? Loved this" → Positive).
4. **Sarcasm:** label the intended meaning and set flag X ("Wow, great job ruining the song" → Negative + X).
5. **Emoji:** count them as words, but they never create an attitude the text lacks (rule 7). 😡 on a complaint = Negative.
   **Emoji-only comments (v0.7, owner decision; replaces the v0.6 list):**
   - **Positive** only if the comment has a clear love/praise emoji (hearts, 😍 🥰 😘 🔥 👏 👍 🙏, and the celebration emojis 🎉 🥳: celebration = approval) and **no** sad, shocked or angry emoji ("💜💜", "😂❤", "🎉❤", "😂🎉😊").
   - **Neutral:** laughter and plain smiles alone or together (😂 🤣 😅 😊 🙂: "😂😂😂😂😊😊"). Also Neutral: jumbles of mixed feelings, such as laughter or love together with 😢 😭 😮 😱 or with anger ("😂😅😮😢😊", "❤😢").
   - **Negative:** anger or dislike with no other feeling (😡 🤬 👎 🤮).
   - **Otherwise** (other emojis only, such as 🎉 🇳🇵 👌, or sadness alone): label it if the meaning is clear, else Neutral.
   - The app applies the same mapping to emoji-only comments instead of the model (`backend/src/onnx_model.py`, `emoji_only_label`). Where these rules give no label, the model decides.
6. **Attitude toward a third party** (e.g. a politician in a news video) counts: label the commenter's attitude.
   **Comparisons are Mixed (added v0.5):** a comment that praises one side and criticises another, with neither dominant, is Mixed, not Positive ("Kohli ne kamaal kar diya, baaki batsman bilkul bekaar", "Is channel ki news sahi hoti hai, baaki sab godi media"). Use Positive or Negative only if one side clearly dominates (rule 1).
7. **Neutral vs Positive (added v0.2, from the owner's resolutions).** Positive needs an explicit positive attitude toward something: praise, approval, thanks, affection, excitement or agreement ("Lovely podcast", "Thank you for 255 subscribers ❤", "Marques entering his villain era. Holy shit", "Literally yrr hamro history 😮"). These are **Neutral**, whatever emoji they carry:
   - jokes, memes, quotes, banter, teasing and sarcasm marked by 😂🤣😅 **without an explicit insult** ("Finally ye gold ka nhi he 😂😂😂", "7:55 chapri chacha entry😂", "Ye varun dhawan mota kese ho gaya 😂", "Timro bike bhat bhat bhat😂😂");
   - fear or shock reactions to horror/suspense content ("Dar lagyo 😮😮");
   - requests, suggestions, greetings, bare religious slogans and tags, even with ❤ or 😊 ("Buddha was born in Nepal plz explore lumbini ❤❤", "Jay Bajarangbali 😊");
   - personal stories, heartbreak or nostalgia without stated appreciation;
   - mild complaints phrased as suggestions or observations ("Bring back the sd card and it will lower the price").
   Mixed comments where one side clearly dominates take the dominant label (rule 1): "lovely, but please keep your old style" → Positive. Praise followed by a mild suggestion is Positive, not Mixed.
   **Prayers, wishes and slogans (added v0.6, owner decision):** a prayer or wish for someone's good is **Positive** ("Bhagwan Nepal ki raksha karna 🙏", "hope she stays happy always ❤", "best of luck", "suvakamana"). A bare religious slogan is Neutral ("Jay Bajarangbali", "Jai Shree Ram"). Patriotic slogans are Positive ("Jai Nepal", "Jai Hind"). A welcome to the country or place ("Welcome to Nepal", "welcome to our country", "swagat xa") is goodwill: Positive. A plain greeting ("hi", "hello bro", "namaste") stays Neutral.
   **Mockery (added v0.7, owner decision):** ridicule is **Negative only when the comment has an explicit insult or abusive words** (calling someone stupid, an idiot, a dog, swear words such as *muji*, *mula*, *chutiya*: "yo mula le j pani bolxa 😂" → Negative). Jokes, teasing and sarcasm marked by 😂 without an insult stay Neutral (list above), even when they poke fun at the creator. Plain criticism without a joke is still Negative (rule 2 table).
   **Pleas for a person (added v0.7, owner decision):** a supportive plea on behalf of a specific person is **Positive** ("give him one chance", "support this contestant", "uslai mauka deu"), as is urging others to support a named person's work ("let's all take friends to the hall for Pradeep's film").
   **Tie-break (added v0.6):** neutral parts (sadness, nostalgia, a story, a question) do not cancel an explicit positive part such as praise or a wish: the comment is Positive. Only an explicit negative part (criticism, complaint) makes it Mixed (rules 1 and 6).
8. **Fan roll-calls are Positive (added v0.4, owner decision).** "X's fans, where are you? ❤" states support, in any script. **Changed in v0.7 (owner decision):**
   - Support for a named person or their work is a plea (rule 7): Positive.
   - Calls to like, subscribe or share, to support a channel or a song, or to reach a views or subscriber milestone are **Neutral** unless they also praise something. Examples: "1k puraun sabai mili", "1M purai dim sathi ho 🙏🥰", "everyone support this song", "sano creator lai support garau".
   - A bare request to the creator ("make part 2", "change the thumbnail") stays Neutral (rule 3).
9. If you hesitate between two labels for more than a few seconds, pick the better one and set **U (unsure)**. Unsure rows get extra attention in review.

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

**Nepali vs Nepali-English mix (rule added v0.3, owner decision):** a Nepali comment is `ne_en_mix` if it contains **at least one English phrase of two or more words** ("enjoy your trip", "best of luck", "keep it up"). Single everyday loanwords on their own (video, movie, phone, content, song, bro, vlog, collab, nice) keep it `ne_rom`. **Names and titles (added v0.6)** of shows, songs, films, bands or channels ("The Voice of Nepal", "Comedy Champion") don't count as English phrases. Nepali vs Hindi markers: *cha/xa, xaina, ramro, garnu, malai* (Nepali) vs *hai, nahi, accha, bhai, kya, mein* (Hindi). If the comment is mixed Nepali + Hindi, pick the dominant one.

## Flags (optional)
- **X sarcasm/irony:** the intended meaning differs from the literal one.
- **U unsure:** you're not confident in the label.

## What not to do
- Don't look at model predictions or the other annotator's labels while labelling.
- Don't label the video; label the comment.
- Don't spend more than ~15 s on one comment: use U.

## Change log
- **v0.7 (2026-12-23):** four changes from the owner's spot-check of 30 of the 1,800 v5 labels, which found 10 wrong.
  - **Rule 5, emoji-only comments:** Positive needs a love/praise emoji and no sad, shocked or angry one. Laughter and smiles are Neutral. Jumbles are Neutral. Anger alone is Negative. The app lexicon was changed to match.
    - Added after spot-check 2 (owner decision): 🎉 and 🥳 count as love/praise, since celebration means approval. So laughter or smiles with 🎉 are Positive.
  - **Rule 7, mockery:** Negative only with an explicit insult or abusive words. 😂 jokes, teasing and sarcasm without an insult are Neutral.
  - **Rule 7, pleas:** a plea on behalf of a specific person is Positive.
  - **Rule 8, milestone calls:** like, subscribe and milestone calls, and support for a channel or a song, are Neutral. Fan roll-calls and support for a named person stay Positive.
  - **Reason:** of the 10 wrong items, 3 were annotator mistakes, 4 were labels beyond the guide that the owner resolved in the guide's favour, and 3 were cases the guide did not cover. Light 😂 jokes, mixed-emoji comments and pleas were labelled inconsistently.
  - **Gold:** no change. The rules were narrowed to match gold.
    - Test items g519, g534, g560, g563, g582, g598, g614 and g189 are 😂 ridicule with no insult, and stay Neutral.
    - g296, g106 and g221 are light teasing and stay Neutral.
    - g045 and g203 are milestone and support calls and stay Neutral.
    - g290 is support for a named actor's film and stays Positive.
    - Gold has no emoji-only comments.
- **v0.6 (2026-12-18):** rule 7 adds prayers and wishes (Positive), bare religious slogans (Neutral), patriotic slogans (Positive), praise + mild suggestion (Positive) and the tie-break (neutral parts don't cancel a positive part; only criticism makes Mixed). Rule 2 adds distress about real disasters (Negative). The language rule says names and titles don't count as English phrases. Reason: the owner's spot-check of 30 of the 2,000 new YouTube labels (v3 pool) found 10 wrong. 4 were annotator mistakes, 2 were owner decisions, and 4 were cases the guide did not cover: prayers for people's safety, distress about a real flood, and a show title. **Gold change:** g242 (test) Neutral → Positive. It is a heartbreak story with an explicit wish for the other person's good; the old rule 7 ("heartbreak … Neutral") and the new wish rule disagreed, and the owner chose the tie-break above. Applied via `scripts/gold/overrides_v06.json`. All other gold items were checked against v0.6 and already match it. g305 ("Extra voice") stays `ne_en_mix`, since it is unclear whether that is a name. **Welcomes (added to v0.6, owner decision):** "Welcome to Nepal/our country" is positive goodwill, as gold already labels it (g087, g311, g353); a plain greeting (hi, hello bro, namaste) stays Neutral. Before this, the v3 labels treated a bare welcome as a Neutral greeting; 31 v3 rows were aligned to Positive. No gold change. **Emoji-only comments (added to v0.6, owner decision, 2026-12-22):** rule 5 now lists the clear emoji-only meanings. Reason: no gold item or training row is emoji-only, so the model never learnt them; on a fan video, v4 called 268 of 283 lone 💜 comments Neutral while calling a lone ❤ Positive. No gold change (gold has no emoji-only comments).
- **v0.5 (2026-12-18):** comparison example for Mixed under rule 6. Reason: the owner's spot-check of 30 SemEval Hinglish relabels found 2 wrong, both comparison tweets (praise for one side, criticism of another) labelled Positive that should be Mixed.
- **v0.4 (2026-12-11):** rule 8 (support calls and fan roll-calls → Positive), from the owner's decision after the gold-dev check, where the in-session annotator had labelled such Devanagari comments Neutral. Old rule 8 is now rule 9.
- v0.1 (2026-12-11): first draft.
- v0.3 (2026-12-11): language rule for Nepali vs Nepali-English mix (an English phrase of 2+ words makes it mixed; single loanwords don't). Reason: the two passes disagreed on 16 of 55 items in the NE-EN top-up (language κ 0.488). Applied to all existing gold items.
- v0.2 (2026-12-11): added rule 7 (Neutral vs Positive) and tightened rules 2 and 5. Reason: in gold set v1, 36 of 56 disagreements were "neutral vs positive" on laughter/heart emoji, fear reactions, requests and personal stories; the owner chose Neutral in 33 of the 36. Of the 6 cases where one pass said Negative and the other Neutral (mild complaints, suggestions), the owner chose Neutral in 5. Rule 5's old example "😂 on a joke = positive amusement" contradicted these resolutions and was removed.
