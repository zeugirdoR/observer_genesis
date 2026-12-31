# Observers that choose what to look up

31 December 2026. C. C. Rodríguez and Claude (Opus 5.6). An exploration, not a test planned in advance: the code was repaired and extended while looking at development stories. The final table uses test stories that were scored only after the code was frozen.

## The idea

A lookup observer has three parts: a **question** (which earlier word to ask about), a **match** (the last, or last but one, place where that word stood) and a **reading** (which word near that place to propose). In a transformer these are the query, the key and the value. Every combination is tried on the training text. One joins only if it saves more bits than it costs to name. No gradients are used, and nothing is said about names or places. The scheme itself was designed by us; the observers discover which lookups to use.

Questions and readings come in two vocabularies:

- **Position:** count words ("the word 5 back", "8 words after it").
- **Kinds:** "the last word like these", "the next word like those". A word is a point on the sphere, made of the square roots of the chances of what follows it and what comes before it. Close points form a kind. **Right after** adds one step of position measured from content: "the last word right after a word like {dawn, hour, more, afternoon}".

## A flaw in FactBind

The far question is always about the first person of the chapter and the late (ultra) question always about the second. The order of the story can therefore give the answer without following the name. In the **fair** stories a coin decides whom each later paragraph is about. In the **varied** stories, which are also fair, 0 to 3 words are put after every name, so that no distance is fixed.

## Result

Right answers, far / late, average of training sets 101, 102 and 103, 128 questions each, test stories 5821. Guessing gives 50%.

| Observers ask by | Fair | Varied, training and test | Varied, test only |
|---|---:|---:|---:|
| position | 66.4 / 81.2 | 56.2 / 58.9 | 52.1 / 54.9 |
| kinds | **99.7 / 96.9** | 65.6 / 66.7 | 62.8 / 69.0 |
| kinds and right after | 97.9 / 95.8 | **92.2 / 88.0** | 72.4 / 66.1 |
| all of these | 95.3 / 94.3 | 83.3 / 80.7 | 75.5 / 78.1 |
| hand-made memory (`M_rel`) | 82.6 / 76.6 | 85.4 / 79.9 | 74.7 / 74.2 |

**Aesop**, blocks 1 and 2 teach, blocks 3 to 6 are scored with everything frozen. Bits saved over the slow model: position 5,434, kinds 3,595, kinds and right after 3,672, all of these 6,278 (about 2.6%).

## How much to believe

- **Fair stories:** kinds beat the hand-made memory on all three training sets.
- **Varied stories:** results swing with the training set. Kinds and right after got 128 / 127, 116 / 104 and 110 / 107 of 128. Set 101 was used while designing. On set 103 the hand-made memory did better (118 / 116).
- "Right after" was added by hand after seeing a failure on set 101.
- Wording not met in training is still hard: no version averages above 78%.
- A larger family can do worse. It pays more per observer, and the greedy choice can go another way.
- These are toy stories from one template. On Aesop the online observers without lookups need 2.195 bits per letter and PPMd 2.166, so real text is not won.
- The Aesop bits per letter in the logs leave out marks that directly follow another mark. The bits saved are not affected.

## Checks

- No proposal depends on the word it predicts or on later words: 0 changes in 5,644,800 (`experiments/check_lookup_causal.py`).
- First version, by position: 7-bit letters gave the same scores as 8-bit ones, coin flips gave no structure and no lookups, and shuffled words gave no gain on the questions.
- Final runs with code fingerprints: `experiments/lookup_observers_kinds_logs.txt`. The logs of the first version, `experiments/lookup_observers_logs.txt`, come from an earlier form of the script with other options. The present code gives the same scores on the original stories (set 101: 117 and 127 of 128).

`python experiments/run_lookup_observers.py --seed 101 --stories fair --arm kind --test 5821` (needs gcc; a few minutes).
