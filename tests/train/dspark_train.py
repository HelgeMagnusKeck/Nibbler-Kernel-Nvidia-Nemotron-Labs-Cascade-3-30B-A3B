# dspark_train.py - trains a DSpark drafter on the model's own replies (cascade3_train_data write, then taps).
#
#   python dspark_train.py <replies> <folder with the taps> <drafter> <checkpoint> <run folder> [--steps N] [--seconds S] [--lr X] ...
#
# Every step: a few replies, from each a stretch of up to 1,024 tokens, in it some blocks behind random tokens. The loss of a
# block's 7 slots is the cross entropy with the token that was written and with the model's own probabilities (they follow
# from the last tap), each slot counting `decay` times the one before. The run folder keeps the state (state.pt): the same
# command goes on where the last one stopped. Prints the drafts kept of 7 on replies left out of the training.
import argparse, math, os, queue, sys, threading, time, zlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspark_model import DSpark, rms

p = argparse.ArgumentParser()
p.add_argument('replies'), p.add_argument('taps'), p.add_argument('drafter'), p.add_argument('ckpt'), p.add_argument('run')
p.add_argument('--steps', type=int, default=4000), p.add_argument('--seconds', type=float, default=1e9)
p.add_argument('--lr', type=float, default=2e-5), p.add_argument('--decay', type=float, default=.85), p.add_argument('--soft', type=float, default=.5)
p.add_argument('--seqs', type=int, default=4), p.add_argument('--blocks', type=int, default=128), p.add_argument('--warm', type=int, default=100)
p.add_argument('--eval-every', type=int, default=250), p.add_argument('--eval-only', action='store_true'), p.add_argument('--export', default='')
p.add_argument('--all-held', action='store_true')
p.add_argument('--part', type=float, default=1.0)   # of the training replies: how much more data would help
a = p.parse_args()
t_start = time.time()
torch.manual_seed(1)
torch.backends.cuda.matmul.allow_tf32 = True

rows = {}
for line in open(a.replies, encoding='utf-8'):
    f = line.split('\t')
    path = os.path.join(a.taps, f[0] + '.taps')
    if os.path.exists(path):
        ids = np.array(f[3].split(), np.int64)
        if len(ids) - int(f[1]) >= 24:
            rows[f[0]] = (path, ids, int(f[1]))
held = {k: v for k, v in rows.items() if a.all_held or zlib.crc32(k.split('.')[0].encode()) % 25 == 0}   # name.turn: a whole conversation is held out
train = [v for k, v in rows.items() if k not in held and zlib.crc32(k.encode()) % 1000 < a.part * 1000]
weight = np.array([len(i) - n for _, i, n in train], np.float64)
share = weight / max(1, weight.sum())
print(f'{len(train)} replies to train on with {int(weight.sum()):,} tokens, {len(held)} held out', flush=True)

m = DSpark(a.drafter, a.ckpt)
W1 = 1024


def piece(path, ids, lo, hi):   # taps of positions [lo, hi) as [hi - lo][taps * N] on its way to the GPU
    v = np.memmap(path, np.float16, 'r').reshape(6, len(ids), m.N)
    return torch.from_numpy(np.array(v[:, lo:hi])).pin_memory()


def on_gpu(t):
    return t.cuda(non_blocking=True).permute(1, 0, 2).reshape(t.shape[1], -1)


def load(q, seed, stop):
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        r = train[rng.choice(len(train), p=share)]
        path, ids, n = r
        end = len(ids) - m.B + 1   # anchors with 7 tokens behind them
        first = int(rng.integers(n, max(n + 1, end - W1 + 1)))
        last = min(end, first + W1)
        an = np.sort(rng.choice(np.arange(first, last), min(a.blocks, last - first), replace=False))
        lo, hi = max(0, first - W1), last + m.B - 1
        item = (piece(path, ids, lo, hi), lo, an, ids[an], ids[an[:, None] + np.arange(1, m.B)])
        while not stop.is_set():
            try:
                q.put(item, timeout=1)
                break
            except queue.Full:
                pass


@torch.no_grad()
def evaluate(most=12e4):
    W = m.weights()
    kept, count, rank, per = 0, 0, np.zeros(m.B - 1), {}
    conf, right = [], []
    for name, (path, ids, n) in sorted(held.items()):
        if count > most:
            break
        end = len(ids) - m.B + 1
        for lo_a in range(n, end, 512):
            an = np.arange(lo_a, min(end, lo_a + 512), 1 if a.all_held else 2)
            lo = max(0, lo_a - W1)
            taps = on_gpu(piece(path, ids, lo, int(an[-1]) + 1))
            for b in range(0, len(an), 128):
                t = torch.from_numpy(an[b:b + 128]).cuda()
                tok = torch.from_numpy(ids[an[b:b + 128]]).cuda()
                want = torch.from_numpy(ids[an[b:b + 128, None] + np.arange(1, m.B)]).cuda()
                d, pr = m.walk(W, m.hidden(W, taps, lo, t, tok), tok)
                eq = d == want
                ok = eq.cumprod(1)
                rank += ok.sum(0).cpu().numpy()
                k = ok.sum().item()
                kept += k; count += len(t)
                kind = name.split('-')[-1].split('.')[0]
                x = per.setdefault(kind, [0, 0]); x[0] += k; x[1] += len(t)
                alive = torch.cat([torch.ones_like(ok[:, :1]), ok[:, :-1]], 1).bool()
                conf.append(pr[alive].cpu()), right.append(eq[alive].cpu())
    conf, right = torch.cat(conf).numpy(), torch.cat(right).numpy()
    print(f'held out: kept {kept / count:.3f} of 7 ({count} blocks); P(kept >= j) ' + ' '.join(f'{x:.3f}' for x in rank / count) + '; ' +
          ', '.join(f'{k} {x[0] / x[1]:.2f}' for k, x in sorted(per.items())), flush=True)
    return conf, right


names = [k for k in m.P]
opt = torch.optim.AdamW([{'params': [m.P[k] for k in names if m.P[k].dim() == 2], 'weight_decay': 0.0},
                         {'params': [m.P[k] for k in names if m.P[k].dim() < 2], 'weight_decay': 0.0}], lr=a.lr, betas=(.9, .98), fused=True)
os.makedirs(a.run, exist_ok=True)
state, step = os.path.join(a.run, 'state.pt'), 0
if os.path.exists(state):
    s = torch.load(state, map_location='cuda', weights_only=True)
    m.load_state_dict(s['model']), opt.load_state_dict(s['opt'])
    step = s['step']
    print('goes on at step', step)
if a.export:
    m.save(a.export)
    print('written', a.export)
if a.eval_only or a.export:
    conf, right = evaluate()
    edges = [0, .2, .28, .36, .45, .55, .65, .75, .85, .92, .97, .99, 1.01]
    print('confidence: share kept  ' + '  '.join('%.3f: %.3f' % (conf[x].mean(), right[x].mean()) for u, v in zip(edges, edges[1:]) if (x := (conf >= u) & (conf < v)).any()))
    sys.exit(0)
if step == 0:
    evaluate()

q, stop = queue.Queue(24), threading.Event()
readers = [threading.Thread(target=load, args=(q, 1000 * step + i, stop), daemon=True) for i in range(6)]
[t.start() for t in readers]
slot_w = torch.tensor([a.decay ** e for e in range(m.B - 1)], device='cuda')
slot_w /= slot_w.sum()
seen, t0, waited = [], time.time(), 0.0
while step < a.steps and time.time() - t_start < a.seconds:
    lr = a.lr * min(1, (step + 1) / a.warm) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, step / a.steps))))
    for g in opt.param_groups:
        g['lr'] = lr
    W = m.weights()
    leaf = {k: v.detach().requires_grad_() for k, v in W.items()}   # the rounding's own gradient once a step
    total = 0.0
    for _ in range(a.seqs):
        tw = time.time()
        taps, lo, an, tok, want = q.get()
        waited += time.time() - tw
        taps = on_gpu(taps)
        an, tok, want = (torch.from_numpy(x).cuda(non_blocking=True) for x in (an, tok, want))
        h = m.hidden(leaf, taps[:int(an[-1]) + 1 - lo], lo, an, tok)
        prev = torch.cat([tok[:, None], want[:, :-1]], 1)
        lg = m.logits(leaf, h, prev)
        lp = F.log_softmax(lg, -1)
        nll = -lp.gather(2, want[:, :, None])[:, :, 0]
        if a.soft > 0:
            with torch.no_grad():   # what the model itself gives the token after position anchor + e
                at = an[:, None] + torch.arange(m.B - 1, device='cuda') - lo
                last = taps[at.reshape(-1), -m.N:].float()
                top, i = F.linear(rms(last, m.norm_f, 1e-5).bfloat16(), m.head).float().softmax(-1).topk(32, -1)
            soft = -(top * lp.view(-1, lp.shape[-1]).gather(1, i)).sum(-1).view_as(nll)
            nll = (1 - a.soft) * nll + a.soft * soft
        loss = (nll.mean(0) * slot_w).sum() / a.seqs
        loss.backward()
        total += loss.detach()
    keys = [k for k in W if leaf[k].grad is not None]
    torch.autograd.backward([W[k] for k in keys], [leaf[k].grad for k in keys])
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(), opt.zero_grad(set_to_none=True)
    step += 1
    seen.append((total, norm))
    if step % 50 == 0:
        x = torch.tensor([[float(u), float(v)] for u, v in seen]); seen = []
        print(f'step {step}: loss {x[:, 0].mean():.4f}, gradient {x[:, 1].median():.2f}, {(time.time() - t0) / 50 * 1e3:.0f} ms a step, {waited / 50 * 1e3:.0f} of it waiting for data, '
              f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
        t0, waited = time.time(), 0.0
    if step % a.eval_every == 0 or step == a.steps:
        evaluate()
        t0 = time.time()
stop.set()
torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'step': step}, state + '.tmp')
os.replace(state + '.tmp', state)
print('saved at step', step, 'of', a.steps)
