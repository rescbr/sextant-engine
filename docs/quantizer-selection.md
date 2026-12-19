# Quantizer selection

How to pick `--quantizer` (or `sextant_build_opts.quantizer`). Measured on
dbpedia-1536 @ 933K, c4a; ceilings = decoded-ranking recall@10 of a perfect
quantized scan (the upper bound for any scan/rerank that never consults the
original vectors). See `scripts/spike_bits_elbow.cpp` for the methodology.

## Local quantizers (recommended default)

Rulers/codebooks are fitted **per leaf at flush time**, from the leaf's own
vectors. No global training sample, no frozen model: appends, deletes, leaf
splits and rebalances re-derive their quantizer naturally.

| quantizer | bytes/vec | ceiling recall@10 | notes |
|---|---|---|---|
| `local_scalar` (default) | ~770 B (4-bit + bias + id) | 0.948 | Per-leaf σ-ruler. Best recall-per-byte on embedding corpora; dual-SDOT scan kernel (3.5× f32). Scales: ceiling *improves* with corpus size (0.938→0.948 over 9.3× data). |

Use a local quantizer when: the corpus may drift, appends/updates are
expected, or you simply want the default that does not depend on a training
sample being representative.

## Global quantizers

One ruler/codebook for the whole tree, trained at build on a **20K random
reservoir sample** (Algorithm R over the source stream — the engine never
opens source files). What you must consider:

1. **The model is frozen at build.** Appended vectors are encoded against
   the build-time distribution. If the corpus drifts (new topics, new
   embedding model versions, time-ordered streams), a global ruler silently
   loses recall — the failure mode is invisible until measured. Retraining
   means rebuild (an explicit `optimize()`-style operation, as in
   ClickHouse/Vespa). Local quantizers do not have this failure mode.
2. **Sample representativeness is your recall budget.** 20K uniform vectors
   is statistically sound for stationary data (prefix vs random vs full
   corpus measured 0.950 / ~0.953 / 0.956 on dbpedia — order matters more
   than sample size).
3. **They exist for specific slots, not general use:**
   - `scalar_uniform` — global σ-ruler; the data-oblivious-adjacent
     baseline; fastest build, no codebook; ceiling decays with size
     (0.963 @100K → 0.928 @933K on dbpedia).
   - `scalar_lloydmax` — global Lloyd-Max per-dim; same caveats.
   - `pq` — global k-means sub-space codebooks with a LUT scan; the
     FastScan baseline, and the only family below 384 B/vec (24–96 B/vec).
     Never measured against the scalar families at 384 B/vec.

## Precision tiers for rerank (all quantizers)

The decoded ceiling is not the end of the story — final ranking precision is
set by what re-scores the shortlist:

| rerank source | bytes/vec extra | end-to-end recall | notes |
|---|---|---|---|
| decoded codes | 0 | = scan ceiling (0.948 @ local_scalar-4b) | default |
| 8-bit rerank codes (m=3.9σ) | ~1.5 KB | 0.997 | beats fp16 (0.992) at half the bytes; bias must be f32/scaled-u16 (fp16 bias costs ~2.4pp) |
| caller corpus (`exact_rerank_base`) | 0 in-tree | 1.000 (containment-bound) | the engine gathers your f32 vectors by row_id; the index/compressed-store contract |

## Removed families

`prq`, `anisotropic_pq` and `local_pq` were deleted on 2026-12-19 (tag
`pq-families-eol` holds the last revision with them). Why, in one line each:

- `prq`: no recall gain over `pq` on L2 (−0.0001 on msmarco) for a 3–8 % QPS
  cost, and not idempotent under re-encode, so it cannot live in a codes-only
  tree (`quantization-base.md` C.0, P4).
- `anisotropic_pq`: dead end (`quantization-base.md` §F).
- `local_pq`: recall decays under codes-only rebuild (0.845 → 0.786, gate 0b).

Trees built with them no longer open; rebuild with another family.
