# dspark_model.py - the DSpark drafter in PyTorch for training: its forward for many blocks of one sequence at a time, with
# the weights rounded to 4 bits as the engine holds them (nh/dflash, nh/quant.cpp), and its file read and written. The
# embedding and the model's own head stay as they are.
import json, os, struct
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])


class File:   # a safetensors file
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = 8 + n

    def bytes(self, name):
        a, b = self.h[name]['data_offsets']
        return np.fromfile(self.path, np.uint8, b - a, offset=self.base + a)

    def bf16(self, name):
        return torch.from_numpy(self.bytes(name)).view(torch.bfloat16).reshape(self.h[name]['shape'])


def e4m3(u):
    u = u.to(torch.int32)
    e, m = (u >> 3) & 15, (u & 7).float()
    v = torch.where(e == 0, m * 2.0 ** -9, (8 + m) * torch.exp2(e.float() - 10))
    return torch.where(u & 128 != 0, -v, v)


def e2m1(q):   # |values| in units of the block's scale -> the nearest of 0 .5 1 1.5 2 3 4 6, a tie to the even code
    return torch.where(q < 2, torch.round(q * 2) / 2, torch.where(q < 4, torch.round(q), torch.where(q < 5, 4.0, 6.0)))


CODES = e4m3(torch.arange(127, dtype=torch.uint8))


def scales(w, gs):   # [n, k / 16]: a block's scale as the engine chooses it, the e4m3 value nearest to its largest / 6
    v = w.reshape(w.shape[0], -1, 16).abs().amax(2) / 6 / gs
    codes = CODES.to(w.device)
    hi = torch.searchsorted(codes, v.contiguous()).clamp(1, 126)
    dl, dh = v - codes[hi - 1], codes[hi] - v
    return codes[torch.where((dl < dh) | ((dl == dh) & (hi % 2 == 1)), hi - 1, hi)] * gs


LEVELS = torch.tensor([-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6])
EDGES = (LEVELS[1:] + LEVELS[:-1]) / 2


class Round(torch.autograd.Function):   # to 4 bits; the gradient goes through where the value is in the block's range
    # Few passes over memory: they are what a training step's rounding costs. (A tie goes to the lower level here.)
    @staticmethod
    def forward(ctx, w, s):
        s = s[:, :, None]
        q = w.reshape(w.shape[0], -1, 16) / s.clamp(min=1e-30)
        ctx.save_for_backward((q.abs() <= 6.5).reshape(w.shape))
        return LEVELS.to(w.device)[torch.bucketize(q, EDGES.to(w.device), out_int32=True)].mul_(s).reshape(w.shape)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.saved_tensors[0], None


def rms(x, w, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


class DSpark(torch.nn.Module):
    def __init__(self, folder, ckpt, dev='cuda'):
        super().__init__()
        c = self.c = json.load(open(os.path.join(folder, 'config.json')))
        self.N, self.L, self.HQ, self.HKV, self.D = c['hidden_size'], c['num_hidden_layers'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.win, self.B, self.mask = c['sliding_window'], c['block_size'], c['mask_token_id']
        f = self.f = File(os.path.join(folder, 'model.safetensors'))
        self.P = torch.nn.ParameterDict()
        self.S = {}   # the stored matrices' scales: they stay
        for k in f.h:
            if k == '__metadata__' or '_scale' in k or k == 'embed_tokens.weight':
                continue
            if f.h[k]['dtype'] == 'BF16':
                w = f.bf16(k).float()
            else:
                u = torch.from_numpy(f.bytes(k)).reshape(f.h[k]['shape'])
                s = e4m3(torch.from_numpy(f.bytes(k + '_scale'))).reshape(u.shape[0], -1) * float(f.bytes(k + '_scale_2').view(np.float32)[0])
                w = torch.stack([E2M1[(u & 15).long()], E2M1[(u >> 4).long()]], 2).reshape(u.shape[0], -1) * s.repeat_interleave(16, 1)
                self.S[k] = s.to(dev)
            self.P[k.replace('.', '/')] = torch.nn.Parameter(w.to(dev))
        self.E = f.bf16('embed_tokens.weight').to(dev)
        idx = json.load(open(os.path.join(ckpt, 'model.safetensors.index.json')))['weight_map']
        head = File(os.path.join(ckpt, idx['lm_head.weight'])).bf16('lm_head.weight').float().to(dev)
        self.head = Round.apply(head, scales(head, head.abs().max() / (6 * 448))).bfloat16()
        self.norm_f = next(File(os.path.join(ckpt, idx[k])).bf16(k).float().to(dev) for k in idx if k.endswith('norm_f.weight'))
        self.theta = (1.0 / float(c['rope_theta']) ** (2 * torch.arange(self.D // 2, dtype=torch.float64) / self.D)).to(dev)
        self.rounded, self.held, self.age = True, {}, 0   # held: the attention's scales, chosen anew every 16 steps

    def w(self, name):
        return self.P[name.replace('.', '/')]

    def weights(self):   # every matrix as the engine holds it, in BF16 for the products
        W = {}
        fresh = self.age % 16 == 0 or not torch.is_grad_enabled()
        self.age += torch.is_grad_enabled()
        shared = max(self.w(f'layers.{l}.self_attn.{x}_proj.weight').detach().abs().max() for l in range(self.L) for x in 'kv') if fresh else 0
        for k, p in self.P.items():
            k = k.replace('/', '.')
            if not self.rounded or p.dim() < 2 or 'markov_w1' in k:
                W[k] = p
                continue
            s = self.S.get(k)
            if s is None and not fresh:
                s = self.held[k]
            elif s is None:
                d = p.detach()
                s = self.held[k] = scales(d, (shared if 'k_proj' in k or 'v_proj' in k else d.abs().max()) / (6 * 448))
            W[k] = Round.apply(p, s)
        return {k: v.bfloat16() if v.dim() == 2 else v for k, v in W.items()}

    def rope(self, x, pos):   # x [..., D], pos of the shape before it
        a = pos.double()[..., None] * self.theta
        c, s = a.cos().float(), a.sin().float()
        u, v = x.float().chunk(2, -1)
        return torch.cat([u * c - v * s, v * c + u * s], -1)

    def context(self, W, taps):   # [n][taps * N] -> [n][N]
        return rms(F.linear(taps.bfloat16(), W['fc.weight']), W['hidden_norm.weight'])

    def layer(self, W, l, x, c, near, pos, first):
        # x [P][B][N], c [n][N] of positions first.., near [P][B][n]: which of them a row sees
        q_, s_ = f'layers.{l}.', f'layers.{l}.self_attn.'
        P, B, HQ, HK, D, per = x.shape[0], self.B, self.HQ, self.HKV, self.D, self.HQ // self.HKV
        h = rms(x, W[q_ + 'input_layernorm.weight']).bfloat16()
        cb = c.bfloat16()
        n = c.shape[0]
        Q = self.rope(rms(F.linear(h, W[s_ + 'q_proj.weight']).view(P, B, HQ, D), W[s_ + 'q_norm.weight']), pos[:, :, None])
        k = self.rope(rms(F.linear(h, W[s_ + 'k_proj.weight']).view(P, B, HK, D), W[s_ + 'k_norm.weight']), pos[:, :, None])
        v = F.linear(h, W[s_ + 'v_proj.weight']).view(P, B, HK, D).float()
        K = self.rope(rms(F.linear(cb, W[s_ + 'k_proj.weight']).view(n, HK, D), W[s_ + 'k_norm.weight']), first + torch.arange(n, device=x.device)[:, None])
        V = F.linear(cb, W[s_ + 'v_proj.weight']).view(n, HK, D).float()
        Q = Q.view(P, B, HK, per, D) / D ** 0.5
        # [HK][P * B * per][n]: the block's own keys and the sink are few, the context's many
        s1 = torch.matmul(Q.permute(2, 0, 1, 3, 4).reshape(HK, -1, D).bfloat16(), K.permute(1, 2, 0).bfloat16()).view(HK, P, B, per, n)
        s1 = s1.masked_fill(~near[None, :, :, None, :], float('-inf'))
        s2 = torch.einsum('pigad,pjgd->gpiaj', Q, k).masked_fill(~self.tri(x.device)[None, None, :, None, :], float('-inf'))
        sink = W[s_ + 'attention_sink_bias'].view(HK, 1, 1, per, 1).expand(HK, P, B, per, 1)
        a = torch.softmax(torch.cat([s1.float(), s2, sink], -1), -1)
        o = torch.matmul(a[..., :n].reshape(HK, -1, n).bfloat16(), V.permute(1, 0, 2).bfloat16()).view(HK, P, B, per, D)
        o = o + torch.einsum('gpiaj,pjgd->gpiad', a[..., n:n + B], v)
        x = x + F.linear(o.permute(1, 2, 0, 3, 4).reshape(P, B, HQ * D).bfloat16(), W[s_ + 'o_proj.weight']).float()
        h = rms(x, W[q_ + 'post_attention_layernorm.weight']).bfloat16()
        return x + F.linear(F.silu(F.linear(h, W[q_ + 'mlp.gate_proj.weight'])) * F.linear(h, W[q_ + 'mlp.up_proj.weight']), W[q_ + 'mlp.down_proj.weight']).float()

    def tri(self, dev):
        return torch.ones(self.B, self.B, dtype=torch.bool, device=dev).tril()

    def hidden(self, W, taps, first, anchors, tokens, save=False):
        # taps [n][taps * N] of positions first.., anchors [P] (positions) and their tokens -> [P][B - 1][N], slot e's row is
        # the one that predicts the token at anchor + 1 + e
        c = self.context(W, taps)
        ids = torch.full((len(anchors), self.B), self.mask, device=anchors.device)
        ids[:, 0] = tokens
        x = F.embedding(ids, self.E).float()
        pos = anchors[:, None] + torch.arange(self.B, device=anchors.device)
        j = first + torch.arange(taps.shape[0], device=anchors.device)
        near = (j < anchors[:, None, None]) & (j > (pos - self.win)[:, :, None])
        for l in range(self.L):
            x = checkpoint(self.layer, W, l, x, c, near, pos, first, use_reentrant=False) if save and torch.is_grad_enabled() else self.layer(W, l, x, c, near, pos, first)
        return rms(x, W['norm.weight'])[:, 1:]

    def logits(self, W, h, prev):   # with the token before each slot, prev [P][B - 1]
        lg = F.linear(h.bfloat16(), self.head).float()
        return lg + F.linear(F.embedding(prev, W['markov_head.markov_w1.weight']).bfloat16(), W['markov_head.markov_w2.weight']).float()

    @torch.no_grad()
    def walk(self, W, h, tokens, top=16):   # as the engine: over the head's `top` best candidates -> drafts, confidences [P][B - 1]
        out, prob, prev = [], [], tokens
        a, b = W['markov_head.markov_w1.weight'].float(), W['markov_head.markov_w2.weight']
        for e in range(self.B - 1):
            v, cand = F.linear(h[:, e].bfloat16(), self.head).float().topk(top, 1)
            s = v + torch.einsum('pr,pcr->pc', a[prev], b[cand].float())
            p, i = s.softmax(1).max(1)
            prev = cand.gather(1, i[:, None])[:, 0]
            out.append(prev), prob.append(p)
        return torch.stack(out, 1), torch.stack(prob, 1)

    @torch.no_grad()
    def save(self, path):   # the file it was read from, with these weights: the same tensors in the same formats
        with open(self.f.path, 'rb') as src:
            head = src.read(self.f.base)
        tmp = path + '.tmp'
        with open(tmp, 'wb') as o:
            o.write(head)
            for k, t in sorted(((k, t) for k, t in self.f.h.items() if k != '__metadata__'), key=lambda x: x[1]['data_offsets'][0]):
                assert o.tell() == self.f.base + t['data_offsets'][0], k
                if k == 'embed_tokens.weight' or '_scale' in k:
                    d = self.f.bytes(k)
                elif t['dtype'] == 'BF16':
                    d = self.w(k).detach().bfloat16().cpu().contiguous().view(torch.uint8).numpy()
                else:
                    w, s = self.w(k).detach(), self.S[k]
                    b = w.reshape(w.shape[0], -1, 16)
                    v = e2m1(torch.where(s[:, :, None] > 0, b.abs() / s[:, :, None], 0.0).clamp(max=6))
                    code = torch.searchsorted(E2M1[:8].to(w.device), v.contiguous()) + 8 * (b < 0)
                    code = code.reshape(w.shape).to(torch.uint8)
                    d = (code[:, 0::2] | code[:, 1::2] << 4).cpu().numpy()
                o.write(d.tobytes())
        os.replace(tmp, path)
