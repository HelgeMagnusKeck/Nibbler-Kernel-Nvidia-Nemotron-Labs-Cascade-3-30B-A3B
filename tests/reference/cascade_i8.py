"""Whole-number prompt products for Cascade-3 (nh/gemm/gemm_i8.h), a study with the numpy reference (cascade_ref.py): what
each kind of product loses with both factors in 8 bits, beside the 8-bit floats of cascade_a8.py.

A weight is rint(w * 127 / largest of its row), or with a scale for every WG inputs of the row. An input is
rint(x / (m * unit)): unit is the row's largest value / (127 * MMAX), m the smallest whole number (1..MMAX) that holds
the group of XG inputs, so m times a group's sum is whole again. The engine's form is x64/row, but for its steps: they are
the groups' largest values themselves, to 11 bits, which loses a little less.

    python -I tests/reference/cascade_i8.py [--tokens 256] [--layers N] [--forms x64/row,x32/row]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_a8 as A8  # noqa: E402
import cascade_ref as R  # noqa: E402

F32 = np.float32
MMAX = 32
SAMPLE = 4   # experts a layer whose errors are measured


def grouped(v, g):
    """v [rows, k] padded with zeros to whole groups, as [rows, groups, g]."""
    t, k = v.shape
    n = (k + g - 1) // g
    if n * g != k:
        v = np.concatenate([v, np.zeros((t, n * g - k), v.dtype)], axis=1)
    return v.reshape(t, n, g)


def xi8(u, g, mmax=MMAX):
    """X as the whole-number form sees it, back in floats: f16 first, then int8 steps of m * unit."""
    k = u.shape[1]
    b = grouped(u.astype(np.float16).astype(F32), g)
    top = np.abs(b).max(axis=-1, keepdims=True)
    row = top.max(axis=1, keepdims=True)
    unit = np.where(row > 0, row / F32(127 * mmax), F32(1.0)).astype(F32)
    m = np.clip(np.ceil(top / (unit * F32(127.0)) - F32(1e-4)), 1, mmax).astype(F32)
    step = unit * m
    return (np.clip(np.rint(b / step), -127, 127) * step).reshape(len(u), -1)[:, :k].astype(F32)


def wi8(w, g):
    """Weights in int8 with a scale per row (g = 0) or per g inputs of a row, back in floats."""
    k = w.shape[1]
    b = w[:, None, :] if g == 0 else grouped(w, g)
    top = np.abs(b).max(axis=-1, keepdims=True)
    s = np.where(top > 0, top / F32(127.0), F32(1.0)).astype(F32)
    return (np.rint(b / s) * s).reshape(len(w), -1)[:, :k].astype(F32)


# name -> (inputs, weights): each a function of the values; weights also get the matrix' global scale
def form(name):
    if name == "fp8":
        return A8.qx, A8.w8
    if name.startswith("fp8x/"):      # inputs in 8-bit floats, exact weights: where fp8's error comes from
        return A8.qx, lambda w, gs: w
    x, w = name.split("/")
    fx = (lambda u: u.astype(np.float16).astype(F32)) if x == "x" else (
        lambda u, g=int(x[1:].split("m")[0]), mm=int(x.split("m")[1]) if "m" in x else MMAX: xi8(u, g, mm))
    fw = (lambda v, gs: v) if w == "w" else (lambda v, gs, g=0 if w == "row" else int(w[1:]): wi8(v, g))
    return fx, fw


class Product:
    """A transposed weight whose product goes through `run`: u @ m.T."""
    __array_ufunc__ = None

    def __init__(self, run):
        self.run = run
        self.T = self

    def __rmatmul__(self, u):
        return self.run(u)


class Study(R.Model):
    """Every product is exact, and each form's error against it is added to self.err[kind][form]."""

    def __init__(self, measure, **kw):
        super().__init__(expert_cache_gb=0, keep_quantised=False, **kw)
        self.measure = {n: form(n) for n in measure}
        self.err = {}

    def product(self, kind, w, gs):
        def run(u):
            y = u @ w.T
            e = self.err.setdefault(kind, {})
            p = float(np.square(y, dtype=np.float64).sum())

            def loss(n):
                fx, fw = self.measure[n]
                return n, float(np.square(fx(u) @ fw(w, gs).T - y, dtype=np.float64).sum())
            for n, d in self.pool.map(loss, self.measure):
                s = e.setdefault(n, [0.0, 0.0, 0.0])
                s[0] += d
                s[1] += p
                s[2] = max(s[2], d / p if p else 0.0)
            return y
        return Product(run)

    def dense(self, i, cls, q=None):
        mats = super().dense(i, cls, q)
        if cls == "lm_head":
            return mats
        key = (i, cls, "measure")
        if key not in self._quantised:
            top = max(float(np.abs(self.w(n)).max()) for n in R.DENSE_CLASSES[cls](i))   # quant_nvfp4's global scale
            gs = F32(top / (6.0 * 448.0)) if top else F32(1.0)
            self._quantised[key] = [self.product(cls, m, gs) for m in mats]
        return self._quantised[key]

    def moe(self, i, u, parts=None):
        ids, wts = self.route(i, u)
        out = np.zeros_like(u)
        used = np.unique(ids)
        mats = self.experts(i, used)
        # errors: from the experts with the most rows, enough for a mean over the layers
        sample = set(np.argsort(-np.bincount(ids.ravel(), minlength=self.cfg.n_experts), kind="stable")[:SAMPLE])
        for e in used:
            a, b = mats[int(e)]
            if int(e) in sample:
                p = f"backbone.layers.{i}.mixer.experts.{int(e)}."
                gu, gd = (F32(self.ckpt.f32(p + n + ".weight_scale_2")) for n in ("up_proj", "down_proj"))
                a, b = self.product("expert_up", a, gu), self.product("expert_down", b, gd)
            r, slots = np.nonzero(ids == e)
            out[r] += (np.square(np.maximum(u[r] @ a.T, F32(0.0))) @ b.T) * wts[r, slots][:, None]
        out += np.square(np.maximum(u @ self.dense(i, "shared_up")[0].T, F32(0.0))) @ self.dense(i, "shared_down")[0].T
        return out, ids, wts


FORMS = "fp8,x32/row,x64/row,x128/row,x64/w128,x64/w,x64m1/w,x/row,fp8x/w"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="cascade3-golden", help="cascade_golden.py's folder: a/token_ids.i32")
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--forms", default=FORMS)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.perf_counter()
    ids = np.fromfile(os.path.join(a.golden, "a", "token_ids.i32"), np.int32).astype(np.int64)
    ids = ids[:a.tokens or len(ids)]
    names = a.forms.split(",")
    res = {}
    m = Study(names)
    m.forward([ids], [R.State(m.cfg)], scan="chunked", quants=[dict(R.ALL_NVFP4)], n_layers=a.layers or None)
    print(f"{len(ids)} tokens: RMS error of the outputs against the exact product, % (all layers; worst product)")
    print(f"{'':12s}" + "".join(f"{n:>16s}" for n in names))
    for kind, e in m.err.items():
        res[kind] = {n: [float(np.sqrt(v[0] / v[1])), float(np.sqrt(v[2]))] for n, v in e.items()}
        print(f"{kind:12s}" + "".join(f"{100 * res[kind][n][0]:8.2f} ({100 * res[kind][n][1]:5.1f})" for n in names))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"tokens": len(ids), "results": res}, fh, indent=1)
    print(f"{time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
