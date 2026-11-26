import csv
import math
import os
import shutil
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

import grok

P = 97


def test_data():
    for op in ("add", "sub"):
        X, Y, mirror = grok.make_table(P, op)
        assert X.shape == (P * P, 3)
        for a in range(P):
            for b in range(P):
                i = a * P + b
                want = (a + b) % P if op == "add" else (a - b) % P
                assert X[i].tolist() == [a, b, P], (op, a, b, X[i].tolist())
                assert Y[i].item() == want, (op, a, b)
                assert mirror[i].item() == b * P + a
    for seed in (1000, 1001, 1002):
        tr, te = grok.make_split(P, 0.4, seed)
        assert len(tr) == round(0.4 * P * P) == 3764
        assert len(te) == P * P - 3764
        assert set(tr.tolist()).isdisjoint(te.tolist())
        assert set(tr.tolist()) | set(te.tolist()) == set(range(P * P))
        tr2, te2 = grok.make_split(P, 0.4, seed)
        assert torch.equal(tr, tr2) and torch.equal(te, te2)
        _, _, mirror = grok.make_table(P, "add")
        flags = grok.mirror_seen(tr, te, mirror, P)
        train_set = set(tr.tolist())
        for j, idx in enumerate(te.tolist()):
            a, b = divmod(idx, P)
            want = (b * P + a) in train_set and a != b
            assert flags[j].item() == want, (a, b)
    tr1, _ = grok.make_split(P, 0.4, 1000)
    tr2, _ = grok.make_split(P, 0.4, 1001)
    assert not torch.equal(tr1, tr2)
    print("PASS test_data")


class RefMLP(nn.Module):
    def __init__(self, p, H):
        super().__init__()
        self.ea, self.eb = nn.Embedding(p, H), nn.Embedding(p, H)
        self.l1_bias = nn.Parameter(torch.zeros(H))
        self.l2 = nn.Linear(H, p)
        self.alpha = 1.0

    def forward(self, x):
        h = F.relu(self.ea(x[:, 0]) + self.eb(x[:, 1]) + self.l1_bias)
        return self.alpha * self.l2(h)


class RefTransformer(nn.Module):
    def __init__(self, p, d, nh=4):
        super().__init__()
        self.d, self.nh = d, nh
        self.emb = nn.Embedding(p + 1, d)
        self.pos = nn.Parameter(torch.zeros(3, d))
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.o = nn.Linear(d, d, bias=False)
        self.mlp_in, self.mlp_out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.unemb = nn.Linear(d, p, bias=False)
        self.alpha = 1.0

    def forward(self, x):
        B = x.shape[0]
        h = self.emb(x) + self.pos
        sp = lambda t: t.view(B, 3, self.nh, self.d // self.nh).transpose(1, 2)
        q, k, v = sp(self.q(h)), sp(self.k(h)), sp(self.v(h))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d // self.nh)
        mask = torch.triu(torch.ones(3, 3, dtype=torch.bool, device=x.device), 1)
        att = scores.masked_fill(mask, float("-inf")).softmax(-1)
        z = (att @ v).transpose(1, 2).reshape(B, 3, self.d)
        h = h + self.o(z)
        h = h + self.mlp_out(F.relu(self.mlp_in(h)))
        return self.alpha * self.unemb(h[:, -1])


def _load_ref(kind, ens, e, ref):
    with torch.no_grad():
        if kind == "mlp":
            ref.ea.weight.copy_(ens.Wa[e])
            ref.eb.weight.copy_(ens.Wb[e])
            ref.l1_bias.copy_(ens.b1[e])
            ref.l2.weight.copy_(ens.W2[e].T)
            ref.l2.bias.copy_(ens.b2[e])
        else:
            d, nh, dh = ens.d, ens.nh, ens.dh
            ref.emb.weight.copy_(ens.W_E[e])
            ref.pos.copy_(ens.W_pos[e])
            for lin, W in ((ref.q, ens.W_Q), (ref.k, ens.W_K), (ref.v, ens.W_V)):
                lin.weight.copy_(W[e].permute(0, 2, 1).reshape(nh * dh, d))
            ref.o.weight.copy_(ens.W_O[e].reshape(nh * dh, d).T)
            ref.mlp_in.weight.copy_(ens.W_in[e].T)
            ref.mlp_in.bias.copy_(ens.b_in[e])
            ref.mlp_out.weight.copy_(ens.W_out[e].T)
            ref.mlp_out.bias.copy_(ens.b_out[e])
            ref.unemb.weight.copy_(ens.W_U[e].T)
        ref.alpha = ens.out_scale[e].item()


def test_ensemble_matches_reference(kind, width, steps=120):
    dev = grok.DEV
    members = [dict(init_seed=11, init_scale=1.0, out_scale=1.0, lr=1e-3, wd=1.0),
               dict(init_seed=12, init_scale=0.5, out_scale=2.0, lr=3e-3, wd=0.3),
               dict(init_seed=13, init_scale=2.0, out_scale=0.5, lr=3e-4, wd=3.0)]
    X, Y, _ = grok.make_table(P, "add")
    tr, _ = grok.make_split(P, 0.4, 1000)
    X, Y, tr = X.to(dev), Y.to(dev), tr.to(dev)
    E = len(members)
    ens = grok.build_model(kind, P, width, members).double()
    opt = grok.EnsembleAdamW(ens.parameters(), [m["lr"] for m in members], [m["wd"] for m in members])
    Xtr = X[tr].unsqueeze(0).expand(E, -1, -1).contiguous()
    Ytr = Y[tr].unsqueeze(0).expand(E, -1).contiguous()

    refs, ropts = [], []
    for e, m in enumerate(members):
        r = (RefMLP(P, width) if kind == "mlp" else RefTransformer(P, width)).to(dev).double()
        _load_ref(kind, ens, e, r)
        refs.append(r)
        ropts.append(torch.optim.AdamW(r.parameters(), lr=m["lr"], weight_decay=m["wd"],
                                       betas=(0.9, 0.98), eps=1e-8))

    xall = X.unsqueeze(0).expand(E, -1, -1)
    with torch.no_grad():
        lo0 = ens(xall)
        for e in range(E):
            err = (lo0[e] - refs[e](X)).abs().max() / lo0[e].abs().max()
            assert err < 1e-10, f"{kind} w={width} member {e}: initial logits differ ({err:.2e})"

    for _ in range(steps):
        grok.train_step(ens, opt, Xtr, Ytr)
        for r, o in zip(refs, ropts):
            loss = F.cross_entropy(r(X[tr]), Y[tr])
            o.zero_grad()
            loss.backward()
            o.step()

    with torch.no_grad():
        lo = ens(xall)
        for e in range(E):
            ref_lo = refs[e](X)
            err = ((lo[e] - ref_lo).abs().max() / ref_lo.abs().max()).item()
            assert err < 1e-8, f"{kind} w={width} member {e}: relative logit error {err:.2e}"
    print(f"PASS test_ensemble_matches_reference {kind} width={width}")


def _small_job(job_id, max_steps, ckpt_every=100):
    members = [grok.member(s) for s in range(2)]
    return dict(job_id=job_id, group="test", model="transformer", width=16, p=23, op="add",
                train_frac=0.4, members=members, max_steps=max_steps, ckpt_every=ckpt_every,
                eval_every=50, patience=10 ** 9, log_every=0)


def _read_hist(job_dir):
    with open(os.path.join(job_dir, "history.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.pop("sec")
    return rows


def test_resume_and_prefix():
    root = tempfile.mkdtemp()
    try:
        a = grok.run_job(_small_job("A", 600), os.path.join(root, "a"), quiet=True)
        b = grok.run_job(_small_job("B", 300), os.path.join(root, "b"), quiet=True)
        croot = os.path.join(root, "c")
        try:
            grok.run_job(_small_job("C", 600), croot, _interrupt_at=350, quiet=True)
            raise AssertionError("interrupt did not fire")
        except RuntimeError:
            pass
        assert os.path.exists(os.path.join(croot, "runs", "C", "ckpt.pt"))
        c = grok.run_job(_small_job("C", 600), croot, quiet=True)
        ha, hb, hc = _read_hist(a), _read_hist(b), _read_hist(c)
        assert hc == ha, "resumed run differs from uninterrupted run"
        prefix = [r for r in ha if int(r["step"]) <= 300]
        assert hb == prefix, "short run differs from the prefix of the long run"
        pa = torch.load(os.path.join(a, "final_params.pt"), weights_only=False)["params"]
        pc = torch.load(os.path.join(c, "final_params.pt"), weights_only=False)["params"]
        assert all(torch.equal(pa[k], pc[k]) for k in pa), "final parameters differ after resume"
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS test_resume_and_prefix")


def test_flops(kind, width):
    from torch.utils.flop_counter import FlopCounterMode
    members = [dict(init_seed=1, init_scale=1.0, out_scale=1.0, lr=1e-3, wd=1.0)]
    X, Y, _ = grok.make_table(P, "add")
    tr, _ = grok.make_split(P, 0.4, 1000)
    X, Y, tr = X.to(grok.DEV), Y.to(grok.DEV), tr.to(grok.DEV)
    model = grok.build_model(kind, P, width, members)
    opt = grok.EnsembleAdamW(model.parameters(), [1e-3], [1.0])
    Xtr, Ytr = X[tr].unsqueeze(0), Y[tr].unsqueeze(0)
    grok.train_step(model, opt, Xtr, Ytr)
    with FlopCounterMode(display=False) as fc:
        grok.train_step(model, opt, Xtr, Ytr)
    measured = fc.get_total_flops()
    expected = grok.train_flops_per_step(kind, P, width, len(tr))
    rel = abs(measured - expected) / expected
    assert rel < 0.05, f"{kind} w={width}: measured {measured:.3e}, formula {expected:.3e} ({rel:.1%})"
    print(f"PASS test_flops {kind} width={width} (measured/formula = {measured / expected:.4f})")


def _rows(train, test, unseen=None, logit=1.0):
    unseen = test if unseen is None else unseen
    return [dict(step=50 * i, train_acc=a, test_acc=b, test_acc_unseen=c, max_abs_logit=logit * (i + 1))
            for i, (a, b, c) in enumerate(zip(train, test, unseen))]


def test_definitions():
    train = [0.1, 0.5] + [1.0] * 40
    test = [0.01] * 30 + [1.0] * 12
    s = grok.summarize_member(_rows(train, test))
    assert (s["mem_step"], s["gen_step"], s["delay"]) == (100, 1500, 1400), s
    assert s["phase"] == "grokking" and s["censored"] is False

    test_spike = [0.01] * 10 + [1.0] + [0.01] * 19 + [1.0] * 12
    s = grok.summarize_member(_rows(train, test_spike))
    assert s["gen_step"] == 1500, s

    s = grok.summarize_member(_rows(train, [0.3] * 42))
    assert s["gen_step"] is None and s["censored"] is True and s["phase"] == "memorization", s
    assert s["delay"] is None

    s = grok.summarize_member(_rows([0.5] * 42, [0.01] * 42))
    assert s["phase"] == "confusion" and s["mem_step"] is None, s

    test_fast = [0.01] * 12 + [1.0] * 30
    s = grok.summarize_member(_rows(train, test_fast))
    assert (s["mem_step"], s["gen_step"], s["delay"]) == (100, 600, 500), s
    assert s["phase"] == "comprehension"

    s = grok.summarize_member(_rows(train, test, unseen=[0.01] * 36 + [1.0] * 6))
    assert s["gen_step"] == 1500 and s["gen_step_unseen"] == 1800, s
    print("PASS test_definitions")


def run_all():
    print("device:", grok.DEV)
    test_data()
    for kind, widths in (("transformer", (32, 64)), ("mlp", (64, 256))):
        for w in widths:
            test_ensemble_matches_reference(kind, w)
    test_resume_and_prefix()
    for kind, widths in (("transformer", (16, 64, 256)), ("mlp", (16, 256, 1024))):
        for w in widths:
            test_flops(kind, w)
    test_definitions()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    run_all()
