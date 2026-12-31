# head_directions.py - the directions in which the drafters' final hidden states vary (nh/dflash/screen_k.h): from them the
# engine finds the ids worth a look without reading the whole head.
#
#   python -I head_directions.py moment <drafter> <checkpoint> <replies> <folder with the taps> <out.npz> [stride [every]]
#   python -I head_directions.py write <nh/dflash/head_directions.bin> <moment.npz>[:weight] ...
#
# moment: the mean of h h' over the 7 drafting rows of a block at every `stride`-th token (16) of every `every`-th reply (1)
# of README.md's steps 1 to 3; those that dspark_train.py leaves out are left out here too, for the judging. DSpark needs
# PyTorch and the GPU, DFlash 2 runs on the processor. write: the 512 directions with the most of the weighted sum, each
# moment first divided by its trace, in 4 bits as the engine holds a matrix (R8: groups of 8 rows, blocks of 16 inputs).
import os, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'reference')]
DIMS, SEEN = 512, 1024


def replies(tsv, folder):
    for line in open(tsv, encoding='utf-8'):
        f = line.split('\t')
        path = os.path.join(folder, f[0] + '.taps')
        if os.path.exists(path) and zlib.crc32(f[0].split('.')[0].encode()) % 25:
            ids = np.array(f[3].split(), np.int64)
            if len(ids) - int(f[1]) >= 24:
                yield np.memmap(path, np.float16, 'r').reshape(6, len(ids), -1), ids, int(f[1])


def moment(folder, ckpt, tsv, taps, out, stride=16, every=1):
    import json
    spark = 'markov_rank' in json.load(open(os.path.join(folder, 'config.json')))
    t0, count = time.time(), 0
    if spark:
        import torch
        from dspark_model import DSpark
        torch.set_grad_enabled(False)
        d = DSpark(folder, ckpt)
        W, S = d.weights(), torch.zeros(d.N, d.N, dtype=torch.float64, device='cuda')
    else:
        from dflash2_eval import Drafter
        d = Drafter(folder, ckpt, None, 'nvfp4')
        S = np.zeros((d.N, d.N))
    for v, ids, n in list(replies(tsv, taps))[::every]:
        for a in range(n, len(ids) - 7, 512):
            at = np.arange(a, min(len(ids) - 7, a + 512), stride)
            lo, hi = max(0, a - SEEN), int(at[-1]) + 1
            x = np.array(v[:, lo:hi]).transpose(1, 0, 2).reshape(hi - lo, -1)
            if spark:
                t = torch.from_numpy(at).cuda()
                h = d.hidden(W, torch.from_numpy(x).cuda(), lo, t, torch.from_numpy(ids[at]).cuda()).reshape(-1, d.N).float()
                S += (h.T @ h).double()
            else:   # the positions count from `lo` here: only distances matter to the rotation
                K, V = d.commit(x.astype(np.float32))
                h = np.concatenate([d.blocks(ids[p], p - lo, K, V)[:, 1:] for p in np.split(at, range(32, len(at), 32))]).reshape(-1, d.N)
                S += h.T @ h
            count += len(h)
    np.savez(out, S=(S.cpu().numpy() if spark else S) / count, count=count)
    print(f'{count} rows, {time.time() - t0:.0f} s')


def write(out, parts):
    from dspark_eval import E2M1, e4m3
    S = 0
    for p in parts:
        path, w = (p.rsplit(':', 1) + ['1'])[:2] if p.rsplit(':', 1)[-1].replace('.', '').isdigit() else (p, '1')
        m = np.load(path)['S']
        S = S + float(w) * m / np.trace(m)
    l, U = np.linalg.eigh(S)
    P = U[:, ::-1][:, :DIMS].T.astype(np.float32)
    P *= np.sign(P[np.arange(DIMS), np.abs(P).argmax(axis=1)])[:, None]   # an eigenvector has no sign of its own
    gs = np.float32(np.abs(P).max() / (6 * 448))
    b = P.reshape(DIMS, -1, 16)
    codes = e4m3(np.arange(127, dtype=np.uint8))
    s = np.abs(codes[None, None] - (np.abs(b).max(axis=2) / 6 / gs)[:, :, None]).argmin(axis=2)
    q = np.abs(np.abs(b)[..., None] / (codes[s] * gs)[:, :, None, None] - E2M1[:8]).argmin(axis=3) + 8 * (b < 0)
    q = q.reshape(DIMS // 8, 8, -1, 4, 4).transpose(0, 2, 3, 1, 4)   # [group][block][4 inputs][row][input]
    with open(out, 'wb') as f:
        f.write((q[:, :, :, :4] | q[:, :, :, 4:] << 4).astype(np.uint8).tobytes())
        f.write(s.reshape(DIMS // 8, 8, -1).transpose(0, 2, 1).astype(np.uint8).tobytes())
        f.write(np.array([gs, 0], np.float32).tobytes())
    print(f'{DIMS} directions have {l[::-1][:DIMS].sum() / l.sum():.4f} of the moment; {os.path.getsize(out)} bytes')


if sys.argv[1] == 'write':
    write(sys.argv[2], sys.argv[3:])
else:
    moment(*sys.argv[2:7], *map(int, sys.argv[7:]))
