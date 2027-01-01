# Plan: observers as memory beside a transformer, and the Droplet inside attention

1 January 2027. C. C. Rodríguez and Claude (Opus 5.6). This plan was fixed and pushed before the main runs. Code: `experiments/attention_test.py` (transformers, Test B) and `experiments/observer_memory.py` (Test A). Vista jobs: `scripts/run_vista_attention.slurm`.

## Text

- 30 public-domain novels from Project Gutenberg (list in `attention_test.py`), chosen before anything ran. The text between the Gutenberg start and end lines is kept, as bytes, with Unix line ends. Fingerprints are in `data/novels/novels.json`; the texts themselves are not in the repository.
- A seeded draw (seed 2027) splits them by book:
  - **test:** The War of the Worlds, Sense and Sensibility, Great Expectations (2.04 MB);
  - **settings:** The Adventures of Tom Sawyer, Tess of the d'Urbervilles, Jude the Obscure (2.09 MB);
  - **training:** the other 24 books (14.4 MB).

## Transformer

- Written by us in PyTorch. It reads bytes, with no tokenizer.
- 6 layers, width 384, 6 heads of 64, learned positions, window 512 bytes, 10.92 million parameters.
- Each layer has layer norm before attention and before a feed-forward part 4 times wider with GELU. Dropout 0.1 on the residual paths. Input and output embeddings are tied.
- Training: 6,000 steps of 32 windows of 512 bytes, drawn at random from the training books (98 million bytes, about 6.8 passes).
  - AdamW with betas 0.9 and 0.95, weight decay 0.1 on matrices, warm-up of 300 steps, then a cosine decay to 10%, gradients clipped at 1.
  - Matrix products in bfloat16; attention weights computed in float32.
- The same seed means the same starting weights and the same windows in the same order.
- **Learning rate:** each version is trained at 0.0006, 0.0012 and 0.0024 with seed 100 and scored on the settings books. The best of the three is frozen for that version. Every version gets the same three tries.
- **Score:** bits per byte on the 3 test books, with half-overlapping windows. Every byte after the first 512 of a book is predicted from at least 256 bytes before it. The first byte of a book costs 8 bits.

## Test B: the Droplet inside attention

Three ways to turn a head's scores s into weights over the bytes so far:

- **softmax:** exp(s), divided by the sum (Gibbs).
- **entmax:** (s/2 − τ)², with τ chosen so that the weights add up to 1. This is 1.5-entmax (Peters, Niculae and Martins, 2019): ν = ½, with the edge set by normalisation.
- **droplet:** (1 − (max − s)/b)² where positive, divided by the sum. This is the ν = ½ smooth cutoff of the GSM8K test. b = 2·exp(β), with β learned for every head and starting at 0, so that b starts at 2: the width of the ν = ½ cutoff at temperature 1.

Softmax, entmax and droplet all differ only in this step, computed the same way, with gradients that keep only the weights. Seeds 1 to 5 for each version.

- **Rule B1 (decides):** droplet minus softmax in test bits per byte, paired by seed. The edge holds if the 95% interval of the mean (t with 4 degrees of freedom, ±2.776 standard errors) lies below zero.
- **Rule B2:** droplet minus entmax, same rule. Only B1 and B2 together would single out TOI's version. B1 alone says that sparse attention helps.
- **Reported, not deciding:** entmax minus softmax, training time, the share of attention weights that are exactly zero, the learned budgets b.

## Test A: observers as memory beyond the window

- **Observers:** those of commit 80ddba0, with the arm "both" (position, kinds and "right after", at most 16 observers), which saved the most bits on Aesop. They are chosen on the first 2,000,000 bytes of the training books, joined in split order with blank lines.
- They see the whole book so far, far beyond the 512-byte window of the transformer.
- **Mixing, letter by letter:** an observer proposes a whole word. While the letters of the present word agree with it, the observer bets on the next letter. When its word is complete, it bets on a mark, spread as marks are on the training text. The transformer's chance p of the byte that came becomes
  (p + Σ w·q) / (1 + Σ w),
  summed over the observers that bet, where q is the chance the observer gives the byte. There is one weight w per observer and per number of letters already typed (0, 1, 2, 3, 4 or more, and a complete word), so 96 weights in all.
- **Plain word cache:** the words seen so far in the book, by frequency. Among those that begin with the letters typed, it gives the share of each next letter, or of a mark. There is one weight per number of letters typed (0 to 5 or more). It uses the same cut into words as the observers.
- **Weights:** learned on the settings books, for each transformer separately, then frozen.
  - *Change from the first draft:* that draft said the trust would be learned on the training books. But a transformer is overconfident on its own training text, so the settings books are used, as the draft already said for all settings.
- **Transformers:** the softmax runs with seeds 1, 2 and 3 of Test B.
- **Rule A1 (decides):** observers minus transformer alone, in test bits per byte, averaged over the 3 seeds. The 95% interval comes from drawing the 64 KB blocks of the test books again (10,000 draws, the same blocks for both). The gain holds if the interval lies below zero and each of the 3 seeds gains.
- **Rule A2:** observers minus cache, same interval, below zero. Without A2, a simple cache does as well and the chosen lookups add nothing.
- **Reported, not deciding:**
  - cache minus alone;
  - the gain on the bytes of words last seen more than 512 bytes back;
  - what a transformer with a window of 2,048 gains instead (softmax, seeds 1 to 3, 8 windows per step so that the bytes per step stay the same, the learning rate of softmax);
  - the observers in words.

## Prediction

A1 met but small (under 1%); A2 open; B1 and B2 not met.

## Checks before any run

`python experiments/attention_test.py selftest`:
- entmax agrees with bisection to 8e-16;
- both gradients pass gradcheck, and the droplet's own gradient agrees with ordinary autograd to 4e-16;
- changing byte 40 leaves every output before it unchanged, for all three versions;
- scoring by windows agrees with scoring byte by byte.

## Cost

Measured on a laptop RTX 4070 at 32 × 512: softmax 221, droplet 378 and entmax 547 ms per step. On Vista's GH200 we expect 4 to 6 times faster: about 3 GPU-hours for the 9 tuning runs, 15 main runs and 3 wide runs together. The cap is 8. Jobs run under 2 hours each; the observers run on a CPU.

The results are shown to C. C. Rodríguez before they are pushed, whatever they are.
