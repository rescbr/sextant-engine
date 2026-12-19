# 05 — Quantization

The default codec since 2026-12-04: **`local_scalar` codes + an exact
PCA routing basis**. Quantized codes are the *only* stored form of a
vector — there are no stored originals. Deep design doc:
[docs/quantization-base.md](../quantization-base.md).

## local_scalar codes

Each leaf stores 4-bit scalar-quantized codes with a per-leaf **ruler**
(lo/steps law) fitted from that leaf's own rows at ingest, on the shape
law. The ruler is owned, carried metadata:

- **Never refit on reconstructions** — engine-enforced. Refitting on
  decoded codes does not converge (L2² 0.0053 → 0.0625, recall −3.3 pp
  over 9 generations, measured in gate 0b). Refits consume original-domain
  statistics only.
- Mutation carries rulers and codes verbatim: a row that does not move
  keeps its bytes (`encode(decode(c)) == c`, 0 differing slots in 35.2M
  checked).

## Exact PCA routing basis

The routing plane's basis is the **exact PCA of the build input**:
`(n, sum x, sum xx^T)` moments (SQMM) → covariance → exact Jacobi
eigendecomposition. Plane rank 128 default. The exact basis captures
~63% of variance in the top rows vs ~10.7% for the old randomized
20k-sample sketch.

- `--moments-out` records the moments in the build pass;
  `--pca-from-moments` rebuilds the basis from an SQMM file of
  originals (cov = sum xx^T/n − mu mu^T).
- `--legacy-sketch-pca` is the old cheap-build path (randomized sketch)
  — A/B arm and emergency fallback only.

## Cost and accuracy

- ~**482 bytes/row all-in** on cohere10m (4-bit codes + routing plane +
  row ids).
- **Strict decoded top-10 vs shortlist recall are different numbers.**
  Shortlist recall@10 (what QPS figures are quoted against) is 0.9774
  at probe-fraction 0.05 on cohere10m; strict decoded top-10 from the
  codes is 0.9477. Callers wanting an exact top-10 re-score the ~31-row
  shortlist against originals (or use `--exact-rerank-base`).

## Overrides and future tiers

- `--legacy-sketch-pca`: cheap builds where basis quality is not
  critical.
- An 8-bit rerank tier is a future option, not shipped.
- Other quantizer families (`scalar_shape`, `scalar_uniform`,
  `scalar_lloydmax`, `pq`) remain available via `--quantizer` /
  `sextant_build_opts.quantizer`. Each one's role is listed in
  [docs/quantizer-selection.md](../quantizer-selection.md).
- `prq`, `anisotropic_pq` and `local_pq` were removed on 2026-12-19. Trees
  built with them no longer open; rebuild with another family. The last
  revision that supports them is the tag `pq-families-eol`.
