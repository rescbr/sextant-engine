# Handoff: make the routing PCA basis exact

**Status: plan for a follow-up change (2026-12-04). Nothing here is
implemented beyond what `quant-adaptation.md` §5 lists. Decided 2026-12-04:
exact PCA together with `local_scalar` is the engine's default run mode
(`quantization-base.md` §C.0) — this handoff is the implementation plan for
the basis half; the family half is a default flip plus the D.6 checks.**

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

1. **Replace the fit.** Two acceptable routes; pick one and delete the other
   from the plan.
   - (a) Always accumulate moments during the training-sample pass (it is one
     streaming pass, `add_block` is threaded) and take basis and mean from
     them. Pro: uses all N rows, the accumulator is needed anyway for §B.3.
     Cost: 295k MAC per row; measure the pass at 10 M × 16 threads.
   - (b) Keep the 20 k sample, but compute its covariance (20 k × 768²/2,
     threaded) and run Jacobi.
   Either way Jacobi on 768×768 costs 22 s single-thread today; either accept
   it (build-level, once) or thread/replace it — measure before deciding.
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
