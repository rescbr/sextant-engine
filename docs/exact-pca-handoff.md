# Handoff: make the routing PCA basis exact

**Status: DONE (2026-12-04). Both halves implemented: a build with NO new
flags gets the exact top-32 routing basis (moments of the whole build input
→ Jacobi) and the `local_scalar` family. `--pca-from-moments` remains as an
explicit override; `--legacy-sketch-pca` is the A/B arm for the old sketch.
Route chosen: (a) — moments over the FULL training pass. Measured on
cohere10m at 8 threads: the moment accumulation rides the existing sample
pass (+47 s wall over 10 M rows, `add_block` threaded) and Jacobi on the
768×768 covariance is +21 s, single-threaded, once per build — ~8 % of an
~880 s build, so no size threshold and no threading were needed. Route (b)
(the 20k-sample covariance) is deleted: it pays the same Jacobi cost for a
basis indistinguishable from the moments basis (63.04 % vs 62.96 % captured,
D.10) and leaves the small-build case no cheaper, since the Jacobi cost is
dim-driven, not n-driven.

Verification: a default build and a `--moments-out` + `--pca-from-moments`
build of the same input are byte-identical in raw codes and reconstructions
(20 k synthetic fixture; and the 10 M default build's raw codes are
byte-identical to the probe's L0 tree). cohere10m default gates: f=0.05 /
0.1 / 0.2 recall 0.9774 / 0.9947 / 0.9991 (targets 0.9771 / 0.9941 /
0.9985), strict decoded top-10 0.9477 ± 0.0021 (= target). arxiv1m: exact
0.9677 / 0.9924 / 0.9986 vs sketch 0.9467 / 0.9868 / 0.9964 — never worse,
+2.1 pp at f=0.05 even on the flat-spectrum corpus; ceiling unchanged
(0.9489 vs 0.9477, codes quality is basis-independent). D.6 fixed point
verified: codes-only rebuild of the arxiv1m default tree with membership +
rulers + basis carried is byte-identical over all 1.34 M rows. Identity
carry of an old (gate-0c) tree reproduced bit-for-bit (A5_ls repro,
`cmp` of raw codes = 0). Tests: `test/test_pca_basis.cpp` +
`scripts/verify_pca_basis.py`. Timing/QPS/RSS cells deferred to a
quiet-box re-run (concurrent build on this box).

## The bug

`compute_pca_rotation_public` (`src/quant/pq_quantizer.cpp`) is documented
as "R = Vᵀ, eigendecomposition of the sample covariance". It is not one.
It is a single randomized sketch: Y = Xc·Ω with p = k+16 = 144 Gaussian
columns, G = YᵀY/(n−1), eigenvectors of G mapped back through Ω. There is no
orthonormalization of the sketch and no power iteration, so

- the returned directions are the projection of the true eigenvectors onto a
  144-dim random subspace of 768 (about p/dim of each direction survives);
- `eigvals_out` are eigenvalues of Ωᵀ·Cov·Ω-like matrices, not of the
  covariance: they carry the norm of Ω and are ~140× too large on cohere10m;
- rows beyond k = 128 are zeros.

Measured on cohere10m, 20 k sample (`spike_moments_pca`): row 1 holds 7.8 %
of the sample variance (true PC0: 52.4 %); top-32 rows 10.7 % (true: 63.0 %).

Two symptoms were visible before and misread:
the build log's "variance explained: 73.9 %" (summed the inflated values over
an unknown tail; now measured on the sample), and A3 in gate 0d, where
carrying *this* basis was what restored recall — the carry was preserving a
lucky sketch, not a good basis.

## What is already in place

- `MomentAccumulator` (`src/quant/moment_accumulator.*`) and
  `compute_pca_rotation_from_moments` (exact Jacobi, same row layout).
- `--moments-out`, `--pca-from-moments` (`tools/sextant_cli.cpp`,
  `BuildConfig::moments_out/moments_in`, `train_quantizer_and_pca`).
- Evidence, cold, same codes as gen0 (`/mnt/sextant/cohere10m/lever`):

| f | gen0 (sketch) | M0o (exact) |
|---|---|---|
| 0.05 | 0.9430 | 0.9771 |
| 0.1 | 0.9810 | 0.9941 |
| 0.2 | 0.9945 | 0.9985 |

## Goal

A build without any new flag gets an exact top-32 routing basis AND the
`local_scalar` family (per-leaf rulers); old trees keep working unchanged
(the basis and rulers are stored in the tree). Gate: strict decoded top-10
0.9477 ± 0.3 pp and shortlist recall of `per-leaf-rulers-cohere10m.md` on
cohere10m.

## Work items

1. **Replace the fit.** DONE — route (a). (Route (b) deleted, see status.)
   The default build accumulates `MomentAccumulator` in the sample pass and
   takes basis AND mean from the moments; the carry arms and
   `--pca-from-moments` keep their existing behavior unchanged. Jacobi at
   768 dims accepted as a once-per-build cost (21 s single-thread measured);
   threading it is a possible follow-up, not needed for the default.
2. **Tests.** Against a numpy reference on a synthetic corpus with a known
   spectrum: principal angle of row i to eigenvector i < 0.5° for the top 32;
   eigenvalues match; Rayleigh share within 1 %. Thread-count determinism.
   A regression test pinning the captured-variance share on a small fixture.
3. **Re-check the carry arms.** `--carry-pca` / `--carry-membership` read the
   previous tree's PCA blob, so old trees carry their own (sketch) basis:
   verify identity carry still reproduces an old tree bit for bit. Centroids
   are carried in the carried basis — do not mix a new basis with carried
   centroids.
4. **Gates.** Cold bench on cohere10m at f = 0.05/0.1/0.2 against gen0 (expect
   the table above); one second corpus (arxiv1m: flat spectrum, eig0/eig1
   1.3× — the one case where "exact" may not matter); build time and RSS
   delta; recall of the default build vs `--pca-from-moments` on the same
   input (must be equal).
5. **Clean up.** Fix the `compute_pca_rotation_public` doc comment or remove
   the function; re-read `companding §1`'s "PC0 has no neighbour information"
   so it is not cited against routing; update `quantization-base.md` D.10 and
   the README performance table if headline numbers move.

## Risks

- One corpus. On a flat spectrum the sketch and the exact basis may be
  equally good; the claim is "exact is never worse", to be shown, not assumed.
- The k-means/Lloyd stages were tuned with the sketch; they now see a 32-dim
  space with 63 % of the variance, dominated by PC0. M0o says it helps;
  check cluster balance and empty clusters anyway.
- Build time: +22 s today. Not acceptable as a silent default on small
  builds without a size threshold (e.g. n < 1 M: sample route with the same
  exact math).
