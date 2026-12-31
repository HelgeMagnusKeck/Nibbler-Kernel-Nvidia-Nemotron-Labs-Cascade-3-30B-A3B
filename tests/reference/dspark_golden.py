# dspark_golden.py - the reference file of nh_dflash_tests for the DSpark drafter: the stretch of a real reply that
# golden.bin holds (dflash2_golden.py), and what the numpy drafter (dspark_eval.py) makes of it: 7 drafts with their
# confidences for every position from `first` on, and the last block's final hidden states. Then the same for one block
# behind `long` rows, the stretch over and over: more than its window of 1,024.
# Usage: python -I tests/reference/dspark_golden.py <drafter folder> <checkpoint folder> <golden.bin> <long> <out>
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspark_eval import DSpark


def main():
    d = DSpark(sys.argv[1], sys.argv[2])
    long = int(sys.argv[4])
    with open(sys.argv[3], 'rb') as f:
        n, taps, first = np.fromfile(f, np.int32, 3)
        lids = np.fromfile(f, np.int32, taps)
        ids = np.fromfile(f, np.int32, n + 1)
        scale = np.fromfile(f, np.float32, n * taps).reshape(n, taps, 1)
        x = (np.fromfile(f, np.int8, n * taps * d.N).reshape(n, taps, d.N) * scale).astype(np.float32).reshape(n, -1)
    assert list(lids) == d.taps
    p = np.arange(first, n + 1)
    h = d.blocks(ids[p].astype(np.int64), p, *d.commit(x))
    tok, prob = d.walk(ids[p].astype(np.int64), h)
    a = ids[[long % n]].astype(np.int64)
    hl = d.blocks(a, np.array([long]), *d.commit(np.tile(x, (long // n + 1, 1))[:long]))
    tokl, probl = d.walk(a, hl)
    with open(sys.argv[5], 'wb') as f:
        np.array([len(p), long], np.int32).tofile(f)
        for t, q, b in ((tok, prob, h[-1]), (tokl, probl, hl[0])):
            t.astype(np.int32).tofile(f)
            q.astype(np.float32).tofile(f)
            b.astype(np.float16).tofile(f)
    print(f'{len(p)} positions, one after {long} rows; mean confidence {prob.mean():.2f}, {probl.mean():.2f}; {os.path.getsize(sys.argv[5])} bytes')


main()
