# The bytes/recall frontier of scalar codes below 384 B

**Status: measured (2026-12-03), cohere10m. Closes D.9 of
`quantization-base.md`: no point below 384 B/row holds recall.**

Question (D.9): at equal decoded-ranking recall@10, how few bytes per row can
scalar codes use? Codes are `k` kept raw dimensions × `bits`, with the
engine's two level laws (`scalar_uniform`-style σ-loaded ruler and the
`scalar_shape` shared-shape law). Dropped dimensions are absent from the code
(the {0, 4, 8}-bit rule: 0 bits = dropped).

Harness: `scripts/spike_frontier.cpp` (meson target `spike_frontier`), built
on `ScalarLloydMaxQuantizer` (now constructible at 2–8 bits for training and
table lookup; only 4/8 encode, decode or serialize). Raw numbers:
`quant-frontier.tsv`.

## Setup [M]

- Cohere v3, 10 M × 768, L2-normalised; 1000 queries; GT top-100.
- Ceiling metric = decoded-L2 ranking of each query's **true top-100**
  (containment bound; the `spike_decoded_ceiling` family), recall@10. For
  six reference points the **full decoded ranking over all 10 M rows** was
  also run (`--full`).
- Fit on the first 20 k rows (the engine's training sample); repeated with
  200 k rows as a robustness check.
- Grid: k ∈ {768, 640, 512, 448, 384, 320, 256, 192} × bits ∈ {2, 3, 4, 5, 6, 8}
  × policy {uniform-loaded, shape} × two dimension-selection rules.
- Dimension rules: **secmom** keeps the k dims with the largest E[x_d²] over
  the whole corpus; **discrim** keeps the k dims whose *removal* flips most
  close-candidate pairs (method of 2609.09854: 1.225 M pairs among each
  query's 50 nearest true candidates, pool = the 96 926 distinct GT rows).

## Results [M]

Containment-bound recall@10, `scalar_shape`, **discrim** selection
(secmom in parentheses where it differs). bytes/row = k·bits/8.

| k | 2 b | 3 b | 4 b | 5 b | 6 b | 8 b |
|---|---|---|---|---|---|---|
| 768 | 0.809 (192 B) | 0.880 (288 B) | **0.933 (384 B)** | 0.956 (480 B) | 0.973 (576 B) | **0.988 (768 B)** |
| 640 | 0.791 (160 B) | 0.854 (240 B) | **0.890 (320 B)** | 0.906 (400 B) | 0.912 (480 B) | 0.916 (640 B) |
| 512 | 0.753 (128 B) | 0.807 (192 B) | **0.837 (256 B)** (0.810) | 0.852 (320 B) | 0.857 (384 B) | 0.858 (512 B) |
| 448 | 0.727 (112 B) | 0.777 (168 B) | 0.807 (224 B) | 0.820 (280 B) | 0.826 (336 B) | 0.828 (448 B) |
| 384 | 0.698 (96 B) | 0.746 (144 B) | 0.773 (192 B) (0.742) | 0.781 (240 B) | 0.783 (288 B) | 0.786 (384 B) |
| 320 | 0.661 (80 B) | 0.707 (120 B) | 0.731 (160 B) | 0.743 (200 B) | 0.745 (240 B) | 0.746 (320 B) |
| 256 | 0.620 (64 B) | 0.660 (96 B) | 0.683 (128 B) | 0.692 (160 B) | 0.695 (192 B) | 0.696 (256 B) |
| 192 | 0.565 (48 B) | 0.604 (72 B) | 0.624 (96 B) | 0.633 (120 B) | 0.635 (144 B) | 0.635 (192 B) |

Per-query standard error 0.001–0.006 (1000 queries). The uniform-loaded ruler
is behind the shape law in every cell: full-dim 4-bit 0.917 vs 0.933, 8-bit
0.976 vs 0.988, 2-bit 0.746 vs 0.809.

Full ranking over all 10 M rows (not the bound), shape/discrim:

| config | bytes | containment bound | full 10 M ranking |
|---|---|---|---|
| 768 × 4 | 384 | 0.9329 | 0.9329 ± 0.0022 |
| 768 × 6 | 576 | 0.9728 | 0.9728 ± 0.0015 |
| 768 × 8 | 768 | 0.9882 | 0.9882 ± 0.0010 |
| 640 × 4 | 320 | 0.8900 | 0.8900 ± 0.0029 |
| 512 × 4 | 256 | 0.8365 | 0.8363 ± 0.0037 |
| 768 × 4, uniform | 384 | 0.9173 | 0.9173 ± 0.0025 |

The bound is tight here: it never overstates the full ranking by more than
0.03 pp. Training on 200 k instead of 20 k rows moves every 4/6/8-bit cell
by ≤ 0.03 pp (2-bit cells gain up to 0.4 pp).

## Reading

1. **Dimensionality is the scarce resource, not bits.** At every byte budget
   the best point spends the fewest bits on the most dims. 384 B: 4 b × 768 =
   0.933, 6 b × 512 = 0.823, 8 b × 384 = 0.754. 256 B: 4 b × 512 = 0.837 vs
   8 b × 256 = 0.696. From 5 bits up, a wider code on a subset buys under
   1 pp per step (640 dims: 0.890 → 0.906 → 0.912 → 0.916 for 4 → 5 → 6 → 8
   bits) because the dropped 128 dims, not the quantizer, set the ceiling.
2. **No point below 384 B is near the reference.** The best implementable
   point under 384 B is 640 × 4 bits (320 B): **−4.3 pp**. 512 × 4 (256 B):
   −9.6 pp. The decision rule's 0.3 pp tolerance is missed by an order of
   magnitude.
3. **Variance does not find the information (P8 again).** `discrim` beats
   `secmom` at every k < 768 — +1.7 pp at 640, +2.6 pp at 512, +3.1 pp at 384
   (4 bits) — while its reconstruction error is up to 2.9× *higher* (640
   dims: 0.142 vs 0.048 L2²). The second-moment rule keeps the high-energy dims,
   which are not the ones that decide close pairs. And the information is
   spread: the 8 most fragile dims carry 0.4 % of all pair flips, the two
   rules agree on only ~361 of 512 kept dims.
4. **Flip audit** (share of the 1.225 M close pairs whose exact/quantized
   order disagrees; all pairs / hardest fifth by |exact margin|). Full-dim
   shape: 2 b 17.6 % / 43.6 %, 3 b 13.1 % / 40.1 %, **4 b 7.7 % / 31.6 %**,
   5 b 5.1 % / 23.8 %, 6 b 3.3 % / 16.3 %, **8 b 1.4 % / 6.7 %**. The 4-bit
   shape codes are our baseline for any later variant (P8). At 512 kept dims
   the flip rate is 14.6–15.8 % for *every* width from 4 to 8 bits: that is the
   information the dropped 256 dims carry, and bits cannot buy it back.
5. **The 4-bit → 8-bit headroom is real: +5.5 pp** (0.933 → 0.988), not the
   ≤ 0.5 pp that would have stopped accuracy work on the grid. It costs 2×
   bytes, which D.4 already rejected as a *scan* grid; the headroom is what an optional
8-bit rerank tier (`quantizer-selection.md`) would spend ~1.5 KB/vec on; the
tree does not carry one by default.
6. Adding the row's dropped-dim energy to the decoded distance (a 4 B/row
   residual norm, "+E" in the TSV) makes ranking **worse** at every k < 768
   (640 × 4: 0.890 → 0.827): without the query × dropped-dim cross term the
   correction is biased. Dropped dims should simply decode to 0.

## Decision

- **D.9 closed.** 384 B (4 bits × 768 dims) is already the smallest scalar
  code within 0.3 pp of today's ceiling; the grid's bytes are minimal for
  the {0, 4, 8}-bit family on this corpus. No engine support for codes on a
  dimension subset.
- The "8-bit ≈ 4-bit" shortcut did **not** trigger: the 4-bit ceiling leaves
  5.5 pp on the table at 8 bits. That is a statement about ceilings at 2×
  bytes, not a recommendation to change the scan grid (D.4).
- Generalisation: one corpus (Cohere v3). `companding §1` measured arxiv-nomic
  as flatter (eig0/eig1 1.3× vs 57×); its frontier is unmeasured, and with
  a flatter spectrum the *cost* of dropping dims should be similar or worse
  (no small set of dominant dims to keep).

Scope note. The tree stores only this one 4-bit code (gen0: 4.82 GB for 10 M
rows, 482 B/row all structure included; default rerank = decoded codes),
and `spike_decoded_ceiling` on gen0 gives the same strict top-10 ceiling as
here (0.9292 vs 0.933 for the 20 k-row fit in this harness). The engine's
`recall@10` of 0.981 at f = 0.1 is a different quantity: containment of the
true top-10 in an adaptive shortlist of about 31 results per query, which the
caller re-scores. So the frontier is the engine's strict-ranking ceiling; the
product contract is "4-bit codes + a shortlist", not a final top-10 from the
codes alone.
