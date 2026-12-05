# Philosophy Corpus Deduplication: MinHash/LSH vs. TF-IDF Comparison

- **Corpus Size:** 5,280 documents
- **Best MinHash/LSH Config:** `MinHash_k4_b32x4` (True Dup PW P/R = 0.513/1.000, B3 P/R = 0.911/1.000; Chapters PW P/R = 0.906/1.000; Runtime = 7.13s, Peak Mem = 23.6 MB)
- **Best TF-IDF Config:** `TFIDF_char_3_5_tau0.6` (True Dup PW P/R = 0.513/1.000, B3 P/R = 0.911/1.000; Chapters PW P/R = 0.906/1.000; Runtime = 1.68s, Peak Mem = 534.0 MB)

## Benchmark Table

| Config | Method | Method Pairs | Total Pairs | Runtime (s) | Peak Mem (MB) | Pass-1 Cand P/R | Dup PW P/R | Dup B3 P/R | Chap PW P/R | Chap B3 P/R | FMR Diff Ed | FMR Unrel | TRUE_DUP Clusters |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `MinHash_k3_b16x8` | MinHash/LSH | 3,495 | 5,244 | 6.94 | 24.0 | 0.967/0.962 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,423 |
| `MinHash_k3_b32x4` | MinHash/LSH | 17,114 | 18,167 | 7.32 | 28.2 | 0.929/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,389 |
| `MinHash_k3_b64x2` | MinHash/LSH | 1,262,943 | 1,263,043 | 19.56 | 71.5 | 0.448/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,309 |
| `MinHash_k4_b16x8` | MinHash/LSH | 3,384 | 5,127 | 7.03 | 22.8 | 0.972/0.951 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,424 |
| `MinHash_k4_b32x4` | MinHash/LSH | 10,939 | 12,063 | 7.13 | 23.6 | 0.939/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,393 |
| `MinHash_k4_b64x2` | MinHash/LSH | 441,705 | 441,963 | 11.39 | 47.4 | 0.710/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,320 |
| `TFIDF_char_3_5_tau0.4` | TF-IDF | 14,158 | 14,638 | 1.69 | 534.0 | 0.872/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,348 |
| `TFIDF_char_3_5_tau0.5` | TF-IDF | 7,890 | 8,698 | 1.59 | 534.0 | 0.911/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,381 |
| `TFIDF_char_3_5_tau0.6` | TF-IDF | 5,456 | 6,589 | 1.68 | 534.0 | 0.925/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,393 |
| `TFIDF_char_3_5_tau0.7` | TF-IDF | 4,175 | 5,605 | 1.70 | 534.0 | 0.941/0.962 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,401 |
| `TFIDF_char_3_5_tau0.8` | TF-IDF | 3,501 | 5,271 | 1.78 | 534.0 | 0.951/0.842 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,413 |
| `TFIDF_char_3_5_tau0.9` | TF-IDF | 3,131 | 5,039 | 1.80 | 534.0 | 0.963/0.842 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,426 |
| `TFIDF_word_char_tau0.4` | TF-IDF | 7,309 | 8,228 | 2.08 | 538.5 | 0.911/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,378 |
| `TFIDF_word_char_tau0.5` | TF-IDF | 4,890 | 6,176 | 2.21 | 538.5 | 0.925/1.000 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,396 |
| `TFIDF_word_char_tau0.6` | TF-IDF | 3,900 | 5,488 | 2.31 | 538.5 | 0.941/0.962 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,404 |
| `TFIDF_word_char_tau0.7` | TF-IDF | 3,497 | 5,198 | 2.25 | 538.5 | 0.952/0.962 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,414 |
| `TFIDF_word_char_tau0.8` | TF-IDF | 3,114 | 5,039 | 2.35 | 538.5 | 0.969/0.842 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,423 |
| `TFIDF_word_char_tau0.9` | TF-IDF | 2,954 | 4,954 | 2.35 | 538.5 | 0.981/0.842 | 0.513/1.000 | 0.911/1.000 | 0.906/1.000 | 0.905/1.000 | 0.000 (0/5) | 0.276 (16/58) | 4,430 |

## Pass 2 Rule Firing Breakdown (Best Configs)

### `MinHash_k4_b32x4`

| Edge Label | Fired Rule | Count |
| --- | --- | ---: |
| `CHAPTER_GROUP` | `chapter_pattern` | 2,202 |
| `CHAPTER_GROUP` | `numbered_pdf_chapters` | 43 |
| `DIFF_EDITION` | `one_sided_translator` | 141 |
| `DIFF_EDITION` | `conflicting_year` | 65 |
| `DIFF_EDITION` | `one_sided_later_edition` | 52 |
| `DIFF_EDITION` | `conflicting_edition` | 14 |
| `DIFF_EDITION` | `conflicting_translators` | 8 |
| `NON_MATCH` | `conflicting_contributors` | 3,942 |
| `NON_MATCH` | `distinct_titles` | 3,339 |
| `NON_MATCH` | `conflicting_volume` | 622 |
| `NON_MATCH` | `conflicting_subtitle` | 149 |
| `TRUE_DUP` | `metadata_consistent` | 1,486 |

### `TFIDF_char_3_5_tau0.6`

| Edge Label | Fired Rule | Count |
| --- | --- | ---: |
| `CHAPTER_GROUP` | `chapter_pattern` | 2,197 |
| `CHAPTER_GROUP` | `numbered_pdf_chapters` | 43 |
| `DIFF_EDITION` | `one_sided_translator` | 143 |
| `DIFF_EDITION` | `conflicting_year` | 78 |
| `DIFF_EDITION` | `one_sided_later_edition` | 51 |
| `DIFF_EDITION` | `conflicting_edition` | 15 |
| `DIFF_EDITION` | `conflicting_translators` | 6 |
| `NON_MATCH` | `distinct_titles` | 1,141 |
| `NON_MATCH` | `conflicting_contributors` | 669 |
| `NON_MATCH` | `conflicting_volume` | 597 |
| `NON_MATCH` | `conflicting_subtitle` | 150 |
| `TRUE_DUP` | `metadata_consistent` | 1,499 |

## Error Analysis Counts (Best Configs)

- `MinHash_k4_b32x4`: 36 error rows logged in `error_analysis.csv`
- `TFIDF_char_3_5_tau0.6`: 36 error rows logged in `error_analysis.csv`
