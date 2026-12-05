#!/usr/bin/env python3
"""Numpy reference check for the engine's exact routing PCA basis.

Generates a synthetic corpus with a KNOWN spectrum (orthogonal Q, geometric
eigenvalues), builds a tree the DEFAULT way (which now accumulates moments
of the whole input and takes an exact Jacobi basis), then compares:

  - the engine's basis (from --moments-out via scripts/pca_sqmm_dump)
    against numpy's eigh of the corpus covariance: principal angle of row i
    to eigenvector i < 0.5 deg for the top 32, eigenvalues within 2 %;
  - the engine's basis against the analytic eigenvectors Q: same gates;
  - the captured-variance share of the top-32 against the analytic share.

Usage: python3 scripts/verify_pca_basis.py <path-to-build>/scripts/pca_sqmm_dump
       <path-to-build>/tools/sextant
Exit code 0 = all gates passed. Follows scripts/verify_jacobi_real.py.
"""
import mmap
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

D, N, TOP, RATIO = 40, 200_000, 32, 1.9


def read_fbin(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = np.frombuffer(mm[:4], dtype=np.int32)[0]
        d = np.frombuffer(mm[4:8], dtype=np.int32)[0]
        return np.frombuffer(mm[8:], dtype=np.float32, count=n * d).reshape(n, d)


def angle(a, b):
    c = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(min(1.0, c)))


def main(dump_bin, sextant_bin):
    rng = np.random.default_rng(20261204)
    q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    w = RATIO ** np.arange(D - 1, -1, -1)  # descending
    x = (rng.standard_normal((N, D)) * np.sqrt(w)) @ q.T
    x = x.astype(np.float32)

    tmp = tempfile.mkdtemp(prefix="pca_verify_")
    fbin = os.path.join(tmp, "spec.fbin")
    with open(fbin, "wb") as f:
        f.write(struct.pack("<ii", N, D))
        x.tofile(f)
    sqmm = os.path.join(tmp, "spec.sqmm")
    subprocess.run([sextant_bin, "build-tree", "--input", fbin,
                    "--index", os.path.join(tmp, "t.tree"), "--threads", "4",
                    "--moments-out", sqmm], check=True,
                   capture_output=True)

    out = subprocess.run([dump_bin, sqmm], check=True,
                         capture_output=True).stdout
    ev = np.frombuffer(out[: D * 8], dtype="<f8")
    rot = np.frombuffer(out[D * 8:], dtype="<f8").reshape(D, D)

    # numpy reference on the same fp32 rows (double accumulation).
    xf = x.astype(np.float64)
    c = np.cov(xf, rowvar=False)
    w_np, v_np = np.linalg.eigh(c)          # ascending
    w_np, v_np = w_np[::-1], v_np[:, ::-1]  # descending, columns = eigvecs

    fail = 0
    print("== engine basis vs numpy eigh of the corpus covariance ==")
    for k in range(TOP):
        a = angle(rot[k], v_np[:, k])
        if a >= 0.5:
            print(f"FAIL angle row {k}: {a:.4f} deg"); fail += 1
    rel = np.abs(ev[:TOP] - w_np[:TOP]) / w_np[:TOP]
    if rel.max() >= 0.02:
        print(f"FAIL eigenvalues, max rel err {rel.max():.4g}"); fail += 1

    print("== engine basis vs analytic eigenvectors (known spectrum) ==")
    for k in range(TOP):
        a = angle(rot[k], q[:, k])  # column k of q = analytic eigenvector k
        if a >= 0.5:
            print(f"FAIL angle row {k} vs analytic: {a:.4f} deg"); fail += 1
    rel = np.abs(ev[:TOP] - w[:TOP]) / w[:TOP]
    if rel.max() >= 0.02:
        print(f"FAIL eigenvalues vs analytic, max rel {rel.max():.4g}"); fail += 1

    print("== captured variance share of the top 32 ==")
    mean = xf.mean(axis=0)
    xc = xf - mean
    tot = float((xc ** 2).sum())
    proj = xc @ rot[:TOP].T
    share = float((proj ** 2).sum() / tot)
    share_true = float(w[:TOP].sum() / w.sum())
    print(f"engine {share:.6f} vs analytic {share_true:.6f}")
    if abs(share - share_true) > 0.01 * share_true:
        print("FAIL captured share"); fail += 1

    print("PASS" if fail == 0 else f"{fail} FAILURES")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
