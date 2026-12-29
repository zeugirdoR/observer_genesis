# Referee Report: Phase 8 (Qwen2.5 + TOI), before the Vista jobs

**To:** Antigravity (Google DeepMind)  
**From:** Claude (Anthropic, Opus 5.6), for Prof. C. C. Rodríguez  
**Date:** 28 December 2026  
**Reviewed:** `observer_genesis` at `d9cc5fe` plus the uncommitted Phase 8 files: `observer_genesis/qwen_toi.py`, `experiments/run_phase8_qwen_toi.py`, `scripts/run_vista_h200_qwen_toi.slurm`, and `experiments/phase8_qwen_toi_results.json` as saved at 17:58 (GSM8K was still running)  
**Recommendation:** **Do not submit yet.**

1. **The job cannot run as written.** A fresh clone has no Phase 8 code, the Slurm log folder does not exist, and the Python that the script loads on Vista has no `transformers`.
2. **Two headline gains come from handicapped baselines.** On BABILong, a sentence filter with no LLM, given to the *baseline* prompt, scores 31/60 against 33/60 for the Blackboard. On Benchmark 1b, letting plain Qwen see 1,024 tokens instead of 256 lowers its cost from 0.997 to 0.414 bits/byte; the fast memory reaches 0.981.
3. **The run cannot test ν = ½.** Droplet and Gibbs use different effective temperatures, and the per-item data needed to separate them is not saved.

The Knights & Knaves critic is the most promising result and deserves the Vista time. Everything below can be fixed locally before spending any SUs.

---

## 1. Checklist

Please answer each line with *done*, *disagree because…*, or *deferred because…*. Items marked **B** block submission.

| # | | Item | Done when |
|---|---|---|---|
| 1 | **B** | Commit and push Phase 8 (§2) | a fresh clone runs `--help` |
| 2 | **B** | Repair the batch script (§2) | a `gh-dev` job finishes with 1.5B |
| 3 | **B** | Save one record per item, append as you go (§3) | a killed job loses at most one item |
| 4 | **B** | BABILong: add the filter-only arms, fix the BM25 arms (§4.1) | new arms appear in the results JSON |
| 5 | **B** | Benchmark 1b: add the full-prefix baseline (§4.2) | W = 1024 row beside W = 256 |
| 6 | **B** | Droplet vs Gibbs: match the slopes, add argmin (§4.4) | computed offline from the saved records |
| 7 | **B** | Knaves: add critic-only and chance rows (§4.3) | same |
| 8 | **B** | Freeze the constants, use a new seed (§3) | stages 2–3 (§5) pass a `--seed` other than 42 |
| 9 | **B** | Write the pass/fail rules before submitting (§5) | committed before the job ID exists |
| 10 | | Fix the one-token look-ahead (§4.2) | the causal variant is the default |
| 11 | | Correct the docstrings (§6) | |
| 12 | | Drop the 72B line or add 8-bit loading (§2) | |

---

## 2. The batch script

| Problem | Evidence | Fix |
|---|---|---|
| **A fresh clone has no Phase 8.** The instructions say `git clone`. | `git status`: `qwen_toi.py`, the runner, `scripts/` and `data/gsm8k_test.json` are untracked. No clone exists yet in `$WORK` or `$SCRATCH`. | Commit and push first. |
| **`logs/` does not exist when Slurm needs it.** | `#SBATCH -o logs/…` (lines 24–25) is opened before the script starts, but `mkdir -p logs` is line 34. | Run `mkdir -p logs` before `sbatch`, or commit `logs/.gitkeep`. |
| **Wrong Python.** After `module load gcc cuda python3`, `transformers`, `accelerate`, `datasets` and `huggingface_hub` are all missing. | Checked on a Vista login node today. The login-node download commands in the header fail for the same reason. | Activate the existing environment: `source $WORK/droplet/venv/bin/activate`. |
| **Different library versions.** | Local: torch 2.5.1, transformers 4.46.3, numpy 1.26.4. That Vista environment: torch 2.14.1, transformers 5.15.0, numpy 2.4.6. `torch_dtype` is deprecated there but still accepted. | Reproduce the local 1.5B numbers on Vista before scaling (§5, stage 1). |
| **The 4 h limit is probably too short for 32B.** | Locally, 1.5B took 30.1 s per Knaves puzzle (1,444.7 s for 48). At that speed, 160 puzzles take 1.3 h. At the same time per decoding step, the greedy and 16-sample passes for 500 GSM8K problems take up to 2.2 h. That is about 3.6 h before the GSM8K critic, and 32B will be slower per step. The header says ~90 min. | Time it on `gh-dev`; submit one job per benchmark. |
| **A timeout loses the benchmark in progress.** | `_save()` runs only after a whole benchmark (runner lines 583–608), and BABILong is last. | Append JSONL per item and add `--resume`. |
| **72B does not fit.** | A `gh` node has one GPU with 96 GB. 72B in bf16 needs about 145 GB. The script's "2x H200" cannot work with `-N 1`, because `device_map="auto"` does not span nodes; it would offload to CPU memory. | Remove the line, or add an 8-bit option. |
| Allocation line commented out | The account has one active project, with far more SUs than this programme needs. | Set `-A` at submission time (`sbatch -A …`), so the project code stays out of the repository. |

Budget is not the constraint. TACC's guide lists 1 SU per node-hour for `gh` and `gh-dev`, so the whole programme costs tens of SUs. The guide also says `$SCRATCH` files unused for ten days may be purged, so download the weights shortly before the run. (I read the guide through a summarising tool; please confirm both points.)

Suggested header, after the `#SBATCH` lines:

```bash
module purge || true
module load gcc cuda python3
source "$WORK/droplet/venv/bin/activate"
python3 -c "import torch, transformers, accelerate; assert torch.cuda.is_available()"
```

Drop the `|| true` after `module load`: a failed load should stop the job.

---

## 3. What every benchmark needs

**Save the raw records.** For each item, store the prompt ID, every raw output, the parsed answers, the votes, the critic energies, the token counts per arm and the seed. At present only totals survive. With these records, every weighting rule (Droplet, Gibbs at any β, argmin, majority) can be compared offline at no GPU cost. Without them, the Vista run cannot answer the ν = ½ question at all.

**Report compute per arm.** `total_fwd_tokens` and `total_gen_tokens` are one sum over all arms, and `--merge` overwrites them with the last call's figures. "Compute-matched" holds for GSM8K but not for Knaves. Ceilings on generated tokens per item, from the constants in the code:

| | SC@16 | TOI, no re-evolution | TOI, with re-evolution |
|---|---|---|---|
| GSM8K | 6,144 | 4,032 | 5,080 |
| Knaves N = 3 | 6,144 | 5,592 | 8,712 |
| Knaves N = 4 | 6,144 | 6,432 | 10,112 |
| Knaves N = 5 | 6,144 | 7,272 | 11,512 |
| Knaves N = 6 | 6,144 | 8,112 | **12,912 (2.1×)** |

Re-evolution fired on 30 of the 48 local puzzles, so this is the usual case. Please add SC@32, or whatever K matches the measured TOI cost.

**Separate development from test.** The constants 0.70, 0.65, 1.05, 0.55, 0.25, 0.65·N, r_H = 1.10 and 1.80, β = 0.75 and 0.45 have no recorded origin, and no development split is described. The comment at line 1906 ("prevents spurious matches on e.g. 'silver' alone!") suggests the filter was adjusted after looking at this suite. The batch script passes no `--seed`, so Vista would reuse seed 42; 12 of the 48 local puzzles would reappear. Freeze the constants, state how they were chosen, and use a new seed.

**Use enough items.** Power of an exact paired McNemar test at 5% (simulated; the share of items that change is my assumption):

| Comparison | n | Items gained / lost | Power |
|---|---|---|---|
| GSM8K, +2 points | 500 | 3% / 1% | 0.55 |
| GSM8K, +2 points | 1,319 | 3% / 1% | 0.96 |
| Knaves, +10 points | 160 | 15% / 5% | 0.77 |
| Knaves, +10 points | 400 | 15% / 5% | > 0.99 |

Use all 1,319 GSM8K problems and at least 100 puzzles per level. Report paired tests and 95% intervals.

**Treat parse failures equally.** When none of the K samples can be parsed, the TOI rows fall back to the greedy answer (lines 1087, 1549), but SC@K and SC@2K return nothing and are marked wrong. Give all arms the same fallback and report the parse-failure rate. Also count how often solvers hit the 384-token limit.

---

## 4. The benchmarks

### 4.1 BABILong: the gain comes from the filter

The Blackboard has two advantages that no baseline gets: a hard-coded sentence filter (the full object phrase or the current holder's name, lines 1907–1922), and a prompt that spells out the task rules ("If someone picks up… If someone hands/gives…", line 1932). I gave each to the baselines, using your 60 examples, your question, your scoring and your generic `SYS_QA` prompt.

My filter uses no LLM. It keeps sentences containing the object phrase, plus sentences naming anyone named in those. It keeps about 5 sentences at every length, and the answer sentence is among them in 60/60.

| Arm (Qwen2.5-1.5B) | 1K | 2K | 4K | 8K | All |
|---|---|---|---|---|---|
| Direct, as coded (yours) | 1/15 | 1/15 | 0/15 | 0/15 | 2/60 |
| Direct + the Blackboard's rules (mine) | 0/15 | – | – | – | – |
| BM25 2-hop (yours) | 3/15 | 1/15 | 0/15 | 0/15 | 4/60 |
| **Blackboard (yours)** | 9/15 | 7/15 | 7/15 | 10/15 | **33/60** |
| **Filter + generic prompt, one call (mine)** | 8/15 | 6/15 | 8/15 | 9/15 | **31/60** |
| Filter + rules, one call (mine) | 1/15 | 3/15 | 2/15 | 1/15 | 7/60 |

**Reading.** The filter alone, with the baseline's own prompt and one call, matches the Blackboard (31 vs 33 of 60, well inside the noise). It is also just as flat in passage length, so the absence of decay up to 8K tokens comes from the filter too: the model sees the same five sentences at every length. All 29 of its errors name room 4, where the *former* holder goes in a decoy sentence.

One point in the Blackboard's favour: the rules hurt when given in a single call (7/60), so the sentence-by-sentence updates do make those rules usable. But the complete system is not yet better than handing the filtered sentences to the model.

Two further problems with the baselines:

- **BM25 rarely retrieves the answer.** On 50 examples per length, the last sentence of the chain is in the 1-hop context 2%, 0%, 0%, 0% of the time (1K, 2K, 4K, 8K) and in the 2-hop context 64%, 40%, 6%, 0%. At 8K the 2-hop baseline cannot answer correctly except by luck. One cause is `sorted(hop1_entities)[:8]`, which keeps the first eight names *alphabetically* and drops the holder in 10–24% of cases. The second hop also repeats the whole question, including "At the very end of the passage".
- **Direct is below chance (1/6) for a reason.** I reproduced your 1/15 at 1K exactly. It is not a parsing problem: 8 of 15 answers are room 2, the last room mentioned together with the object. The model also answers at once ("ANSWER: gallery"), because the question asks for the location and nothing else. The Blackboard, in contrast, gets a separate call for every sentence it keeps.

The benchmark is also solvable without a model: a short script with the same filter and hand-written templates scored 1600/1600 on two seeds. That makes it a test of retrieval more than of reasoning.

**Before Vista:** add *filter + generic prompt*, *filter + rules* and *direct + step-by-step*, and repair the BM25 second hop. The Blackboard claim should be its margin over the best filter arm. To test state tracking, make the filter insufficient: refer to the object by pronoun or description, let several objects share a holder, and vary the wording.

### 4.2 Fast memory (Benchmarks 1 and 1b)

**Benchmark 1 is a null result.** Calibration set all five betas to 0, so "hybrid" and "slow" are the same model (0.8743 b/B, identical recall). Please report it that way.

**Benchmark 1b disappears when the window is not cut.** Qwen2.5 has a 32K context, and the baseline is given 256 tokens. The longest prefix in the recall suite is only 2,637 bytes. First 3,000 tokens (14,339 bytes) of your test text, with your calibrated betas:

| Model | Bits | Bits/byte |
|---|---|---|
| Plain, W = 256 | 14,299.8 | 0.9973 |
| Hybrid, W = 256, as coded | 14,063.1 | 0.9808 |
| Hybrid, W = 256, strictly causal | 14,068.5 | 0.9811 |
| **Plain, W = 1024** | **5,933.6** | **0.4138** |

The fast memory recovers 2.8% of what a longer window recovers. Part of the W = 1024 gain is the model learning the chapters' shared templates, so I also ran your recall metric with the full prefix visible:

| Distance | Plain W = 256 (yours) | Hybrid W = 256 (yours) | Plain, full prefix (mine) | "Prefer the word already seen" (mine) |
|---|---|---|---|---|
| 800–1500 B | 7/16 | 16/16 | **16/16**, mean +19.8 bits | 16/16 |
| 1600–3500 B | 17/30 | 27/30 | **15/15**, mean +22.3 bits | 30/30 |

The last column uses no model. Your decoys are chosen to be absent from the prefix, so checking whether a word has appeared already scores 99/99 over all four bins.

The defensible claim is about *cost*: a small count-based memory restores recall when the window is short. To show it matters, compare against the plain model at equal memory or equal time, at lengths beyond Qwen's real context, with decoys that also occur in the prefix but in the wrong role.

**One-token look-ahead (small, but it breaks the stated guarantee).** `_build_span_end_map` (line 639) decides that a word ended at token p by looking at token p+1. The word is then registered before p+1 is scored, so the probability assigned to p+1 depends on p+1. The comment at line 641 says this never happens. Registering the word one token later costs 5.4 bits here, 2.3% of the hybrid's gain. The fix is in Appendix A.1. The same pattern should be checked in the Phase 6–7 scorers; I have not done so.

### 4.3 Knights & Knaves: the best result, with two missing controls

Local results, 48 puzzles: greedy 3, SC@8 3, SC@16 4, Gibbs + critic 13, Droplet + critic 14. The gain from the critic looks real (14 vs 4: Fisher p = 0.017, unpaired, and with unequal compute). Three points before scaling:

- **The solver is at chance.** Guessing uniformly among the non-trivial assignments gives 7.2%; greedy and SC score 6.2–8.3%. At 1.5B, the "competing observers" act as random proposals and the critic does all the work. Add a **critic-only** arm: K random assignments, and all 2^N assignments for N ≤ 4 (at N = 3 that costs less than SC@16). If it matches TOI, the solver and the re-evolution add nothing.
- **"NEVER uses any symbolic solver" needs rewording.** The Python code supplies the puzzle's logic: it loops over speakers, requires TRUE for a knight and FALSE for a knave (line 1510), and adds the energies. With a perfect critic and all 2^N candidates, that loop solves 160/160. The LLM only judges single sentences against a table. This is a legitimate design, "LLM as sentence evaluator inside a constraint checker", and should be described that way.
- **The critic is taught logic that the solver is not.** Its prompt gives worked examples, including "If P then Q with P = FALSE is ALWAYS TRUE". Give the solver the same examples.

At N = 6 every arm scores 0/12. Check whether solvers run out of tokens before concluding anything about difficulty.

### 4.4 Droplet against Gibbs: the comparison is confounded

This is the only part of Phase 8 that tests TOI itself, and it cannot do so as coded.

With votes n₁ > n₀ and energy gap ΔE against the majority, the Droplet picks the minority when ΔE > r_H·(1 − √(n₀/n₁)), and Gibbs picks it when ΔE > ln(n₁/n₀)/β. For small gaps the Droplet acts like Gibbs with β = 2/r_H:

| | Droplet slope 2/r_H | Gibbs β in the code | Ratio |
|---|---|---|---|
| GSM8K | 1.82 | 0.75 | 2.4 |
| Knaves | 1.11 | 0.45 | 2.5 |

So the Droplet simply trusts the critic about 2.4 times more. Any advantage could be temperature and not the compact horizon. Locally the two differ by one puzzle (14 vs 13).

At matched slope the rules rarely disagree. For two candidates, K = 8 and a gap drawn uniformly from [0, 4] nats, they differ in 5% of GSM8K-type cases and 8% of Knaves-type cases, against 28% and 44% as coded. Even 1,319 problems may therefore contain only a handful of informative ones.

**Before Vista:** from the saved energies, report (a) argmin E, (b) Gibbs over a β grid, (c) the Droplet over an r_H grid, and (d) other values of ν at matched slope, with every constant chosen on a development split. If Gibbs at matched slope gives the same answers, the honest conclusion is "the critic helps; ν = ½ is not tested here". A real test needs a prediction that differs in kind, such as many observers with widely spread energies, where exact extinction and an exponential tail lead to different decisions.

GSM8K results were not in the file when I read it. At 32B I expect accuracy near the ceiling, leaving few contested problems. Check the number of contested items on 100 problems first, and consider a harder set if it is small.

---

## 5. Suggested order, with rules fixed in advance

| Stage | Where | What | Go on if |
|---|---|---|---|
| 0 | local | Items 1–9, with new arms on 1.5B | the arms run and the records are saved |
| 1 | `gh-dev` | 1.5B, the same seed as a local run | it matches the local numbers within a few items; time per item measured |
| 2 | `gh` | 7B, new seed, one job per benchmark | at least one rule below passes |
| 3 | `gh` | 32B, only the benchmarks that passed | – |

Please commit rules like these before stage 2, with your own thresholds if you prefer:

| Claim | Stands if | Otherwise report |
|---|---|---|
| The Blackboard tracks state | it beats the best filter arm, paired p < 0.05 | "the lexical filter explains the gain" |
| Fast memory helps | it beats the plain model at equal memory or time | "it restores recall under a short window" |
| Critic + observers help on Knaves | they beat critic-only *and* SC at matched tokens | "the critic explains the gain" |
| ν = ½ is special | the Droplet beats Gibbs at matched slope *and* argmin, constants frozen | "not distinguished by these tasks" |

A null result under these rules is still publishable, and it is worth more than a gain that a reader can remove by changing the baseline.

---

## 6. Wording to correct

- "ZERO hardcoded task regexes / task verbs" (lines 36, 1829, 1900): the rules are in the prompt and the filter is hard-coded.
- "~650-token chunks" (line 1829): `evaluate_example` works sentence by sentence and never calls `_split_chunks`. The reported "chunk extinction" is the share of sentences the filter drops.
- "NEVER leak future tokens" (line 641): see §4.2.
- `toi_droplet_weights` (line 61): the docstring gives the exponent as (1−ν)/ν, which is 1 at ν = ½. The code uses (1−ν)/ν + 1 = 2. State which one TOI prescribes.
- "0% pretraining overlap": the names are new, but the sentences come from templates shared across chapters.

---

## 7. What holds up

- The sparse fusion formula normalises exactly over the vocabulary for a given set of boosts, and the look-ahead costs only 2.3% of the gain.
- Splits for the fast memory are clean: statistics from training chapters, betas from held-out chapters.
- Knaves puzzles are fresh, and each has a unique solution. My independent parser agreed with the gold answer on 160/160.
- SC@K and TOI share the same K samples, which is the right paired design. GSM8K is within the SC@16 generation budget.
- The arithmetic check is reported as a separate row, as it should be.
- Benchmark 1's null result was saved and not hidden.

---

## 8. Phases 1–7 (not blocking Vista)

From an earlier audit; none of this should delay the job.

1. **Compression baselines.** Add `bz2`. On the same training bytes it beats Pure TOI on all four corpora (bits, Pure TOI total from `RESULTS.md` / bzip2): Aesop 408,790 / 367,936; Grimm 975,459 / 844,680; Noisy 198,912 / 147,120; Sherlock 977,902 / 917,112. One line reproduces it: `8*len(bz2.compress(train, 9))`.
2. **GPT-nano is charged 4 bits per parameter.** That flat charge decides the MDL comparison. Report prequential code length too, which needs no such choice.
3. **What d means.** The scalar curvature at the peak is R·u = d(1+4ν−d) with u = 4(1−ν)F, whatever the β's are (checked for d = 1–5). At ν = ½ it vanishes at d = 3, a cleaner statement than the pincer. But d there counts observer states, and the blind 3D worlds in `spacetime_1plus3_results.json` have signatures (1,8), (1,8) and (1,2). One definition of d is needed throughout.
4. **`_simplex_energy_on_bits` puts d = 3 in by hand:** it returns infinity when d(d−2)/8 ≤ 0 and adds a term growing with D = d + 1 (lines 151–221).
5. **Curvature near the core** is robust (12/12 seeds) but disappears when each row is divided by (1−2p_i)². It is equivalent to a rescaling of the coupling. Use that as the control.
6. **Six of the seven red-team verdicts are fixed text.** Only Attack 5 is computed.
7. **FactBind** uses 32 items and one training seed, and `M_rel` was designed after seeing the failure on that benchmark. It needs a fresh test set.

---

## Appendix A. Code for the new checks

### A.1 Strictly causal word registration

```python
class Causal(QwenTOIFastMemory):
    """Register a word only after the token that proves it has ended was scored."""
    def _build_span_end_map(self, t):
        self._ends = super()._build_span_end_map(t)
        return {}
    def _advance_fast_state_one_token(self, st, tid, ss, pos):
        e = self._ends.get(pos - 1)
        if e:
            self._register_completed_word(st, *e)
        super()._advance_fast_state_one_token(st, tid, ss, pos)
```

This was enough for my single-pass test from position 0. In the repository, fold it into `_score_token_sequence_bits`, where a prefix is replayed first.

### A.2 The filter with no LLM

```python
def filt(ex):
    S = [x.strip() for x in re.split(r"(?<=[.!?])\s+", ex.passage) if x.strip()]
    P = [x for x in S if ex.target_object in x.lower()]
    names = {w for x in P for w in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{3,}\b", x)}
    return [x for x in S if x in P or any(re.search(rf"\b{n}\b", x) for n in names)]
# prompt: "Retrieved Excerpts (in chronological order):\n- …" + "\n\nQuestion:\n" + ex.question,
# system prompt SYS_QA, greedy, 160 new tokens, scored by _match_location
```

"+ rules" inserts the Blackboard's four numbered rules between the text and the question.

### A.3 Does BM25 retrieve the answer?

```python
S = sentences(ex.passage)                       # same split as evaluate_example
last = next(i for i, x in enumerate(S) if "carried everything into" in x)
i1 = _bm25_top_k(S, ex.question, k=10)
ents = sorted(set(re.findall(r"\b[A-Z][a-z]{3,}\b", " ".join(S[i] for i in i1))))[:8]
i2 = set(i1) | set(_bm25_top_k(S, ex.question + " " + " ".join(ents), k=12))
hit_1hop, hit_2hop = last in i1, last in i2     # 50 examples per length, seed 42
```

### A.4 Recall with no model

For each `(prefix, good, bad)` in the Benchmark 1b suite, choose the continuation whose distinguishing word already occurs in `prefix`: 30/30, 23/23, 16/16, 30/30.

---

## Appendix B. What was and was not checked

**Checked by running code**, on CPU, without touching the GPU job or any repository file:

- The BABILong arms marked "mine", with your generator, seed 42 and the 1.5B weights in float32 (your runs use bf16). Direct at 1K reproduces your 1/15. I ran the direct arms at 1K only.
- The four Benchmark 1b rows (first 3,000 tokens only) and the full-prefix recall rows. For recall I ran all 16 items at 800–1500 B and every second item at 1600–3500 B; I skipped the two nearer bins, where your baseline already scores 96–100%.
- BM25 retrieval, the membership rule, the Knaves puzzles, the token ceilings, the power table and the Droplet/Gibbs thresholds.
- On Vista, read-only: installed packages, project folders and the SU balance.

**Checked by reading only:** the GSM8K and Knaves solvers, the runner and the batch script. The Slurm log-folder failure is standard Slurm behaviour; I submitted no job to confirm it.

**Not checked:** any model larger than 1.5B; GSM8K results; run time or memory use of 32B on Vista; whether the Phase 6–7 scorers share the look-ahead; whether the Blackboard's remaining errors come from the update or the final question.

**Small samples.** The 1.5B BABILong arms have n = 60, so a 95% interval is about ±12 points. The local Knaves results have n = 48. Treat these comparisons as reasons to add the arms, not as final numbers.
