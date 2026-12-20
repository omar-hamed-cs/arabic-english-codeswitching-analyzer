# Annotation Guidelines — Cross-Lingual Code-Switching Analyzer

## 1. Purpose & Scope
These guidelines govern the manual annotation of social media posts (Twitter/X, Reddit, YouTube comments, and Egyptian review forums) mixing **Arabic script** (Modern Standard Arabic & Egyptian dialect), **Franco / Arabizi** (Romanized Arabic with numeral phonemes such as `2, 3, 5, 6, 7, 8, 9`), and **English** (including English loanwords written in Arabic script).

All label schemas strictly match the public benchmark datasets used in this project:
- **Word-Level Language Identification (LID):** aligned with the unified 3-class taxonomy mapped from **HaifaCLG/Arabizi (Shehadi & Wintner, WANLP 2022)** and compatible with **LinCE** (`AR`, `EN`, `OTHER`).
- **Sentence-Level Sentiment Classification:** aligned with **ArSarcasm-v2** (`NEG`, `NEU`, `POS`).
- **Script & Variant Normalization:** aligned with **Arabizi-MSA Transliteration** and **ArabiziKit** (target: natural Arabic script for Arabic/Franco tokens while preserving true English words).

---

## 2. Tokenization Rules (Pre-Annotation)
Before tagging, text is segmented using whitespace and punctuation boundaries while **preserving**:
1. **Franco digits inside words** as a single token: `3ayez`, `7aga`, `so2al`, `5alas`, `delwa2ti` (NEVER split digits from letters).
2. **English contractions** as a single token: `don't`, `it's`, `can't`.
3. **Mentions, URLs, and punctuation** as standalone tokens: `@user`, `<URL>`, `!`, `?`, `.`, `,`.
4. **Hyphenated mixed morphemes** (e.g., `el-movie`): split at the hyphen when tagging (`el` = `AR`, `-` = `OTHER`, `movie` = `EN`) or keep hyphenated if indivisible and tag by dominant stem (`OTHER` for true intra-word mixed stems if unsplit).

---

## 3. Task A: Word-Level Language Identification (LID)

### Label Schema
| Tag | ID | Definition | Examples |
| :--- | :-: | :--- | :--- |
| **`AR`** | `0` | Any Arabic word — **regardless of script** — including MSA, Egyptian/regional dialect in Arabic script, **and** Franco/Arabizi in Latin+digit script. | `كانت`, `جامدة`, `el`, `gamda`, `gedan`, `3ayez`, `7aga`, `msh`, `wallahi` |
| **`EN`** | `1` | Any English lexical word written in Latin script, including common English slang and abbreviations (`lol`, `btw`, `omg`, `vibe`, `bro`). | `movie`, `update`, `deadline`, `amazing`, `overrated`, `don't`, `service` |
| **`OTHER`** | `2` | Punctuation, emojis, numbers standing alone, URLs, `@mentions`, Named Entities (people, cities, brands, titles), third languages (e.g., French), and ambiguous/shared interjections (`haha`, `ok`). | `!`, `?`, `2026`, `Cairo`, `Netflix`, `Ahmed`, `Al-Ahly`, `haha`, `merci` |

### Edge-Case Decision Tree
1. **Franco / Arabizi without digits** (`gamda`, `gedan`, `el`, `mesh`, `keda`, `yalla`):
   - Tag as **`AR`** (NOT `EN`). Record `script = arabizi` in auxiliary metadata.
2. **English words written in Arabic script** (`الموفي`, `اوفر ريتد`, `الدليفري`, `اللينك`, `تيك ات ايزي`):
   - If the word carries Arabic morphology (e.g., Arabic definite article `الـ` or Arabic plural `ـات` as in `الكومنتات`, `الأبديت`, `الموفي`), tag as **`AR`** (integrated borrowing) and mark auxiliary script metadata as `ar_translit_en` so error analysis isolates it explicitly.
   - If it is a pure bare transliterated English phrase with zero Arabic morphology (e.g., `تيك ات ايزي` = "take it easy", `اوفر ريتد` = "overrated"), tag as **`EN`** (or **`OTHER`** if ambiguous) — **strict project convention:** tag bare English-in-Arabic-script tokens as **`EN`** with `script = ar_translit_en`, and morphologically Arabicized borrowings (`الـ` prefix / Arabic suffix) as **`AR`** with `script = ar_translit_en`.
3. **Named Entities (NEs):**
   - Proper nouns (people: `Salah`, `عادل`; places: `Cairo`, `مصر`, `Maadi`; brands/platforms: `Netflix`, `Spotify`, `Talabat`, `Vodafone`) → **`OTHER`**, strictly matching the spec (*"Other / Named Entity"*).
4. **Shared religious / cultural expressions** (`wallahi`, `inshallah`, `mashallah`, `ya3ni`):
   - Used as Arabic discourse markers in Arabic/Franco sentences → **`AR`**.
5. **Standalone numbers vs. Franco digits:**
   - Standalone numbers (`50`, `2025`, `10/10`) → **`OTHER`**.
   - Franco phoneme numerals inside a word (`7elw`, `3ala`, `2awi`, `5alas`) → **`AR`**.

---

## 4. Task B: Script & Variant Normalization
For every sentence, annotators provide a **Normalized Target** following three rules:
1. **Franco → Natural Egyptian/MSA Arabic script:** Convert Arabizi words into standard Egyptian/MSA Arabic spelling (`3ayez` → `عايز`, `7aga` → `حاجة`, `gamda` → `جامدة`, `gedan` → `جدا`, `el` → `ال`).
2. **Preserve genuine English words:** Do NOT translate real English tokens into Arabic — keep them in Latin script (`"el movie كانت gamda gedan"` → `"ال movie كانت جامدة جدا"`).
3. **Orthographic cleanup:** Remove tatweel (`ـ`), collapse excessive elongations (`gamdaaaaa` → `جامدة`, `جمييييل` → `جميل`), and standardize Egyptian colloquial variants consistently without altering dialectal meaning.

---

## 5. Task C: Sentence-Level Sentiment Classification

### Label Schema
| Tag | ID | Definition | Examples |
| :--- | :-: | :--- | :--- |
| **`NEG`** | `0` | Expresses dissatisfaction, frustration, complaint, criticism, anger, sarcasm with negative target, or disappointment. | `"el delivery متأخر جدا and the food was cold"` |
| **`NEU`** | `1` | Factual statements, questions, announcements, schedules, balanced observations without net polarity. | `"3ayez a3raf el meeting emta bokra?"` |
| **`POS`** | `2` | Expresses praise, enjoyment, gratitude, excitement, recommendation, or clear approval. | `"el movie كانت gamda gedan honestly 10/10"` |

### Sentiment Edge Cases
1. **Mixed Sentiment / Contrastive Clauses (`bas` / `but`):**
   - Annotate the **overall net sentiment** (usually anchored by the post-contrast clause: `"el makan helw bas el service كانت زفت"` → **`NEG`**).
   - If genuinely balanced with no dominant polarity (`"el graphics gamda bas el story 3adeya"`), label **`NEU`**.
2. **Sarcasm / Irony:**
   - Tag the **intended pragmatic sentiment**, NOT surface positive words (`"برافو على الـ customer service اللي بترد بعد أسبوع 👏"` → **`NEG`**).
3. **Questions & Requests:**
   - Pure information-seeking questions (`"حد جرب الـ new update ده؟"`) → **`NEU`**.
   - Rhetorical complaints (`"هو إزاي الـ app بيهنج كل دقيقتين كده؟!"`) → **`NEG`**.

---

## 6. Auxiliary Metadata Fields (Required for Error Analysis)
Each JSONL record in `data/self_annotated/sample_gold.jsonl` stores:
- `id`: unique sample ID (`EG_001` .. `EG_200`)
- `source`: public origin tag (`reviews:egyptian_arabizi`, `youtube:arabic_en_cs`, `reddit:r/CAIRO`, `reddit:r/Egypt`)
- `text`: original raw social media post
- `tokens`: list of pre-segmented tokens
- `lid_labels`: list of majority-adjudicated token-level LID tags (`AR`, `EN`, `OTHER`), same length as `tokens`
- `raw_scripts`: token-level script tags (`arabic_script`, `arabizi`, `latin`, `ar_translit_en`, `other`)
- `normalized_text`: normalized sentence (Franco → Arabic script, English preserved)
- `sentiment`: majority-adjudicated sentence-level sentiment (`NEG`, `NEU`, `POS`)
- `sentiment_votes`: dictionary mapping each teammate (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) to their independent sentiment label
- `dialect`: dialect tag (`egypt`)
- `switch_type`: `intra_sentential`, `inter_sentential`, `monolingual_ar`, or `monolingual_en`
- `has_franco`: boolean indicating presence of Franco/Arabizi tokens
- `has_ar_translit_en`: boolean indicating presence of English written in Arabic letters

---

## 7. Inter-Annotator Agreement (IAA) Protocol (Bonus 5.3c)
1. **Workbook Structure & Task Independence (`data/self_annotated/team_annotation_sheet.xlsx`):**
   - All **5 team members** (`Omar`, `Malak`, `Yasser`, `Sayed`, `Ashraf`) received individual tabs of **72 rows** each: **40 shared overlap utterances** (`EG_001`–`EG_040`, 427 tokens) identical across all 5 tabs for multi-annotator IAA, plus **32 disjoint utterances per teammate** (`EG_041`–`EG_200`), totaling **200 unique utterances (2,203 tokens)**.
   - **Word-Level LID (`AR`, `EN`, `OTHER`):** To maintain consistent token alignment across 2,203 social media tokens, LID labels were **pre-annotated** using our token-level script/dictionary pipeline and then **human-verified and edited** by teammates during annotation (accepting both full `AR EN OTHER` tags and single-letter `a e o` shorthand). Because LID started from a shared pre-annotation pass, LID agreement reflects human verification consistency rather than blank-slate tagging.
   - **Sentence-Level Sentiment (`NEG`, `NEU`, `POS`):** All 5 teammates **independently annotated sentiment from scratch** (blind to each other's tabs and without pre-filled labels). Consequently, Sentiment Fleiss' $\kappa$ measures genuine unassisted multi-annotator agreement on Egyptian code-switched social media polarity.
2. **Importing & Adjudication:**
   Import the multi-tab Excel workbook directly into `data/self_annotated/` and non-destructively merge recomputed IAA metrics into `outputs/metrics/results.json`:
   ```bash
   python3 scripts/import_google_sheet_annotations.py \
     --input data/self_annotated/team_annotation_sheet.xlsx \
     --replace-existing \
     --merge-metrics outputs/metrics/results.json
   ```
3. **IAA Computation (`python3 -m src.evaluation.iaa`):**
   Automatically discovers all 5 `annotator_*.jsonl` files in `data/self_annotated/` and computes:
   - Exact **Fleiss' $\kappa$** across all 5 annotators (`0.8195` LID / `0.6675` Sentiment).
   - Full $\binom{5}{2} = 10$ pairwise **Cohen's $\kappa$** matrix and mean pairwise Cohen's $\kappa$ (`0.8465` LID / `0.6671` Sentiment).
   - Generalized multi-annotator nominal **Krippendorff's $\alpha$** (`0.8196` LID / `0.6692` Sentiment).
   - Complete disagreement and majority-adjudication log saved to `data/self_annotated/adjudication_log.csv` (81 items: 64 LID tokens + 17 Sentiment sentences).
4. **Adjudication Resolution:** All non-unanimous overlap items are resolved by majority vote across the 5 teammates to produce `sample_gold.jsonl` and `sample_gold.csv`, achieving near-perfect agreement on verified LID ($\kappa = 0.8195 \ge 0.80$) and substantial independent agreement on 3-class code-switched sentiment ($\kappa = 0.6675$).
