# dspark_eval.py - NVIDIA's DSpark drafter for Nemotron-3.5-Lightning, a sibling of Cascade-3, on this engine's own greedy
# replies: a float32 numpy forward as the engine computes it (Cascade-3's head, attention weights in 4 bits, the walk over
# the head's 16 best candidates), all anchors of a reply in one batch, over the taps nh_run --taps-out wrote for prompt +
# reply. Prints the drafts kept a block and how the confidence predicts them (nh/dflash/share.h).
# Usage: python -I tests/reference/dspark_eval.py <drafter folder> <checkpoint folder> <taps.bin:prompt length> ...
#        [--top n: candidates of a draft, 0 for the whole vocabulary] [--bf16: the attention weights as they are]
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash2_eval import Drafter, St, bf16, mm, read_taps, rms

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3(u):
    u = u.astype(np.int32)
    e, m = (u >> 3) & 15, u & 7
    v = np.where(e == 0, m * 2.0 ** -9, (8 + m) * np.exp2(e - 10.0))
    return np.where(u & 128, -v, v).astype(np.float32)


def quant_engine(ws):   # NVFP4 as nh/quant.cpp makes it: one matrix scale for all of ws, ties to the even code
    gs = np.float32(max(np.abs(w).max() for w in ws)) / np.float32(6.0 * 448.0)
    codes = e4m3(np.arange(127, dtype=np.uint8))
    levels, ties = E2M1[:8], np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    out = []
    for w in ws:
        b = w.reshape(w.shape[0], -1, 16)
        v = np.abs(b).max(axis=2) / np.float32(6) / gs
        hi = np.clip(np.searchsorted(codes, v), 1, 126)
        dl, dh = v - codes[hi - 1], codes[hi] - v
        s = codes[np.where((dl < dh) | ((dl == dh) & (hi % 2 == 1)), hi - 1, hi)] * gs
        q = np.divide(np.abs(b), s[:, :, None], out=np.zeros_like(b), where=s[:, :, None] > 0)
        i = np.searchsorted(ties, q)   # a tie: the lower code, so far
        i += (i % 2 == 1) & (q == ties[np.minimum(i, 6)])
        out.append((levels[i] * np.sign(b) * s[:, :, None]).reshape(w.shape).astype(np.float32))
    return out


class DSpark(Drafter):
    def __init__(self, folder, ckpt, quant=True, top=16):
        c = json.load(open(os.path.join(folder, 'config.json')))
        d = c['dflash_config']
        self.N, self.L, self.HQ, self.HKV, self.D = c['hidden_size'], c['num_hidden_layers'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.eps, self.win, self.B, self.C = c['rms_norm_eps'], c['sliding_window'], c['block_size'], top
        self.taps, self.mask = d['target_layer_ids'], d['mask_token_id']
        self.theta = 1.0 / float(c['rope_theta']) ** (2 * np.arange(self.D // 2, dtype=np.float64) / self.D)
        f = self.f = St(os.path.join(folder, 'model.safetensors'))
        self.W = {k: self.tensor(k) for k in f.h if k != '__metadata__' and '_scale' not in k and k != 'embed_tokens.weight'}
        if quant:
            names = [k for k in self.W if '_proj' in k and 'self_attn' in k]
            together = [k for k in names if 'k_proj' in k or 'v_proj' in k]   # one matrix in the engine
            for group in [together] + [[k] for k in names if k not in together]:
                self.W.update(zip(group, quant_engine([self.W[k] for k in group])))
        self.E = f.raw('embed_tokens.weight')
        idx = json.load(open(os.path.join(ckpt, 'model.safetensors.index.json')))['weight_map']
        self.head = quant_engine([St(os.path.join(ckpt, idx['lm_head.weight'])).f32('lm_head.weight')])[0]   # as the engine holds it

    def bytes_of(self, name):
        a, b = self.f.h[name]['data_offsets']
        return np.array(self.f.mm[self.f.base + a:self.f.base + b])

    def tensor(self, name):
        t = self.f.h[name]
        if t['dtype'] == 'BF16':
            return self.f.f32(name)
        w = self.bytes_of(name).reshape(t['shape'])   # NVFP4: two codes a byte, a scale per 16 inputs, one per matrix
        v = np.empty((w.shape[0], 2 * w.shape[1]), np.float32)
        v[:, 0::2], v[:, 1::2] = E2M1[w & 15], E2M1[w >> 4]
        s = e4m3(self.bytes_of(name + '_scale')).reshape(w.shape[0], -1) * self.bytes_of(name + '_scale_2').view(np.float32)[0]
        return v * np.repeat(s, 16, axis=1)

    def blocks(self, a, p, K, V):   # anchors a [P] at positions p [P] -> h [P][B][N]
        W, P, B, per = self.W, len(a), self.B, self.HQ // self.HKV
        x = np.empty((P, B, self.N), np.float32)
        x[:, 0], x[:, 1:] = bf16(self.E[a]), bf16(self.E[self.mask])
        pos, n = p[:, None] + np.arange(B), int(p.max())
        j, sc = np.arange(n), 1.0 / np.sqrt(self.D)
        ctx = (j[None, None] < p[:, None, None]) & (j[None, None] > (pos - self.win)[:, :, None])
        blk = np.tril(np.ones((B, B), bool))
        for l in range(self.L):
            q_, s_ = f'layers.{l}.', f'layers.{l}.self_attn.'
            h = rms(x, W[q_ + 'input_layernorm.weight'], self.eps)
            Q = self.rope(rms(mm(h, W[s_ + 'q_proj.weight']).reshape(P, B, self.HQ, self.D), W[s_ + 'q_norm.weight'], self.eps), pos[:, :, None])
            k = self.rope(rms(mm(h, W[s_ + 'k_proj.weight']).reshape(P, B, self.HKV, self.D), W[s_ + 'k_norm.weight'], self.eps), pos[:, :, None])
            v = mm(h, W[s_ + 'v_proj.weight']).reshape(P, B, self.HKV, self.D)
            att = np.empty((P, B, self.HQ, self.D), np.float32)
            for g in range(self.HKV):
                of = slice(g * per, (g + 1) * per)
                s1 = (Q[:, :, of].reshape(-1, self.D) @ K[l][:n, g].T).reshape(P, B, per, n) * sc
                s2 = np.einsum('pihd,pjd->pihj', Q[:, :, of], k[:, :, g], optimize=True) * sc
                s1, s2 = np.where(ctx[:, :, None], s1, -np.inf), np.where(blk[None, :, None], s2, -np.inf)
                sink = W[s_ + 'attention_sink_bias'][of][None, None, :, None]   # the weight that goes nowhere
                m = np.maximum(np.maximum(s1.max(-1, initial=-np.inf), s2.max(-1))[..., None], sink)
                w1, w2 = np.exp(s1 - m), np.exp(s2 - m)
                t = w1.sum(-1, keepdims=True) + w2.sum(-1, keepdims=True) + np.exp(sink - m)
                o = (w1.reshape(-1, n) @ V[l][:n, g]).reshape(P, B, per, self.D) + np.einsum('pihj,pjd->pihd', w2, v[:, :, g], optimize=True)
                att[:, :, of] = o / t
            x = x + mm(att.reshape(P, B, -1), W[s_ + 'o_proj.weight'])
            h = rms(x, W[q_ + 'post_attention_layernorm.weight'], self.eps)
            gate = mm(h, W[q_ + 'mlp.gate_proj.weight'])
            x = x + mm(gate / (1 + np.exp(-np.clip(gate, -80, 80))) * mm(h, W[q_ + 'mlp.up_proj.weight']), W[q_ + 'mlp.down_proj.weight'])
        return rms(x, W['norm.weight'], self.eps)

    def walk(self, a, h):   # -> drafts [P][B-1], their confidences
        P, S, C = len(a), self.B - 1, self.C
        A, B = self.W['markov_head.markov_w1.weight'], self.W['markov_head.markov_w2.weight']
        out, prob, prev = np.empty((P, S), np.int64), np.empty((P, S), np.float32), a
        for e in range(S):
            lg = h[:, e + 1] @ self.head.T
            if C:
                cand = np.argsort(-lg, axis=1, kind='stable')[:, :C]
                s = np.take_along_axis(lg, cand, 1) + np.einsum('pr,pcr->pc', A[prev], B[cand])
            else:
                s = lg + A[prev] @ B.T
            i = s.argmax(axis=1)
            prob[:, e] = 1.0 / np.exp(s - s.max(axis=1, keepdims=True)).sum(axis=1)
            prev = cand[np.arange(P), i] if C else i
            out[:, e] = prev
        return out, prob


def main():
    args = sys.argv[1:]
    quant, top = '--bf16' not in args, 16
    args = [x for x in args if x != '--bf16']
    if '--top' in args:
        i = args.index('--top')
        top = int(args[i + 1])
        del args[i:i + 2]
    t0 = time.time()
    d = DSpark(args[0], args[1], quant, top)
    conf, right = [], []
    for fa in args[2:]:
        path, plen = fa.rsplit(':', 1)
        n, lids, res, _, ids = read_taps(path)
        K, V = d.commit(np.concatenate([np.asarray(res[:, lids.index(t)]) for t in d.taps], axis=1))
        ps = np.arange(int(plen), n - 7)
        o, pr = [], []
        for b in range(0, len(ps), 32):
            p = ps[b:b + 32]
            r = d.walk(ids[p].astype(np.int64), d.blocks(ids[p].astype(np.int64), p, K, V))
            o.append(r[0]), pr.append(r[1])
        o, pr = np.concatenate(o), np.concatenate(pr)
        eq = o == np.stack([ids[ps + j + 1] for j in range(7)], axis=1)
        ok = np.cumprod(eq, axis=1)
        print('%-10s %5d blocks, kept %.2f of 7; P(kept >= j) %s' % (os.path.splitext(os.path.basename(path))[0], len(ps), ok.sum(axis=1).mean(),
                                                                    ' '.join('%.2f' % x for x in ok.mean(axis=0))), flush=True)
        alive = np.c_[np.ones(len(o), bool), ok[:, :-1].astype(bool)]
        conf.append(pr[alive]), right.append(eq[alive])
    conf, right = np.concatenate(conf), np.concatenate(right)
    edges = [0, .2, .28, .36, .45, .55, .65, .75, .85, .92, .97, .99, 1.01]
    print('confidence: share kept  ' + '  '.join('%.3f: %.2f' % (conf[m].mean(), right[m].mean())
                                                 for a, b in zip(edges, edges[1:]) if (m := (conf >= a) & (conf < b)).any()))
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
