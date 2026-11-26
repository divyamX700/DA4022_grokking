import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
import hashlib
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.use_deterministic_algorithms(True)

CODE_VERSION = "2.2.0"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

HIST_COLS = ["member", "step", "sec", "train_loss", "train_acc", "test_loss", "test_acc",
             "test_acc_seen", "test_acc_unseen", "w_norm", "max_abs_logit",
             "zero_loss_frac", "out_w_norm"]

SUMMARY_COLS = ["job_id", "group", "model", "width", "n_params", "p", "op", "train_frac",
                "data_seed", "init_seed", "lr", "wd", "init_scale", "out_scale",
                "flops_per_step", "max_steps", "steps_run", "mem_step", "gen_step",
                "gen_step_unseen", "delay", "phase", "censored", "final_train_acc",
                "final_test_acc", "final_test_acc_unseen", "final_max_abs_logit",
                "max_abs_logit_at_mem", "code_version"]

SNAPSHOT_STEPS = [0, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000]


def make_table(p, op):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    X = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    if op == "add":
        Y = (a + b) % p
    elif op == "sub":
        Y = (a - b) % p
    else:
        raise ValueError(f"unknown op {op!r}")
    mirror = b * p + a
    return X, Y, mirror


def make_split(p, train_frac, data_seed):
    g = torch.Generator().manual_seed(data_seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = round(train_frac * p * p)
    return perm[:n_train].sort().values, perm[n_train:].sort().values


def mirror_seen(train_idx, test_idx, mirror, p):
    is_train = torch.zeros(p * p, dtype=torch.bool)
    is_train[train_idx] = True
    return is_train[mirror[test_idx]]


def _normal(gen, shape, std):
    return torch.randn(shape, generator=gen) * std


class EnsembleMLP(nn.Module):
    kind = "mlp"

    def __init__(self, p, H, init_seeds, init_scales, out_scales):
        super().__init__()
        self.p, self.H, self.E = p, H, len(init_seeds)
        Wa, Wb, W2 = [], [], []
        for seed, nu in zip(init_seeds, init_scales):
            g = torch.Generator().manual_seed(int(seed))
            Wa.append(_normal(g, (p, H), nu / math.sqrt(2)))
            Wb.append(_normal(g, (p, H), nu / math.sqrt(2)))
            W2.append(_normal(g, (H, p), nu / math.sqrt(H)))
        self.Wa = nn.Parameter(torch.stack(Wa))
        self.Wb = nn.Parameter(torch.stack(Wb))
        self.b1 = nn.Parameter(torch.zeros(self.E, H))
        self.W2 = nn.Parameter(torch.stack(W2))
        self.b2 = nn.Parameter(torch.zeros(self.E, p))
        self.register_buffer("out_scale", torch.tensor(out_scales, dtype=torch.float32).view(-1, 1, 1))

    def forward(self, x):
        e = torch.arange(self.E, device=x.device)[:, None]
        h = F.relu(self.Wa[e, x[..., 0]] + self.Wb[e, x[..., 1]] + self.b1[:, None])
        return self.out_scale * (torch.einsum("ebh,ehp->ebp", h, self.W2) + self.b2[:, None])


class EnsembleTransformer(nn.Module):
    kind = "transformer"

    def __init__(self, p, d, init_seeds, init_scales, out_scales, n_heads=4):
        super().__init__()
        assert d % n_heads == 0
        self.p, self.d, self.nh, self.dh, self.E = p, d, n_heads, d // n_heads, len(init_seeds)
        names = ["W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_U"]
        mats = {n: [] for n in names}
        nh, dh = n_heads, d // n_heads
        for seed, nu in zip(init_seeds, init_scales):
            g = torch.Generator().manual_seed(int(seed))
            mats["W_E"].append(_normal(g, (p + 1, d), nu))
            mats["W_pos"].append(_normal(g, (3, d), nu))
            mats["W_Q"].append(_normal(g, (nh, d, dh), nu / math.sqrt(d)))
            mats["W_K"].append(_normal(g, (nh, d, dh), nu / math.sqrt(d)))
            mats["W_V"].append(_normal(g, (nh, d, dh), nu / math.sqrt(d)))
            mats["W_O"].append(_normal(g, (nh, dh, d), nu / math.sqrt(d)))
            mats["W_in"].append(_normal(g, (d, 4 * d), nu / math.sqrt(d)))
            mats["W_out"].append(_normal(g, (4 * d, d), nu / math.sqrt(4 * d)))
            mats["W_U"].append(_normal(g, (d, p), nu / math.sqrt(d)))
        for n in names:
            setattr(self, n, nn.Parameter(torch.stack(mats[n])))
        self.b_in = nn.Parameter(torch.zeros(self.E, 4 * d))
        self.b_out = nn.Parameter(torch.zeros(self.E, d))
        self.register_buffer("out_scale", torch.tensor(out_scales, dtype=torch.float32).view(-1, 1, 1))

    def forward(self, x):
        e = torch.arange(self.E, device=x.device)[:, None, None]
        resid = self.W_E[e, x] + self.W_pos[:, None]
        q = torch.einsum("ebd,ehdk->ebhk", resid[:, :, 2], self.W_Q)
        k = torch.einsum("ebtd,ehdk->ebhtk", resid, self.W_K)
        v = torch.einsum("ebtd,ehdk->ebhtk", resid, self.W_V)
        att = torch.softmax(torch.einsum("ebhk,ebhtk->ebht", q, k) / math.sqrt(self.dh), dim=-1)
        z = torch.einsum("ebht,ebhtk->ebhk", att, v)
        r = resid[:, :, 2] + torch.einsum("ebhk,ehkd->ebd", z, self.W_O)
        hid = F.relu(torch.einsum("ebd,edf->ebf", r, self.W_in) + self.b_in[:, None])
        r = r + torch.einsum("ebf,efd->ebd", hid, self.W_out) + self.b_out[:, None]
        return self.out_scale * torch.einsum("ebd,edp->ebp", r, self.W_U)


def build_model(model, p, width, members):
    seeds = [m["init_seed"] for m in members]
    nus = [m.get("init_scale", 1.0) for m in members]
    alphas = [m.get("out_scale", 1.0) for m in members]
    cls = EnsembleMLP if model == "mlp" else EnsembleTransformer
    return cls(p, width, seeds, nus, alphas).to(DEV)


def n_params_per_member(m):
    return sum(t[0].numel() for t in m.parameters())


def fwd_flops_per_example(model, p, width):
    if model == "transformer":
        d = width
        return 32 * d * d + 12 * d + 2 * d * p
    return 2 * width * p


def train_flops_per_step(model, p, width, n_train):
    return 3 * n_train * fwd_flops_per_example(model, p, width)


class EnsembleAdamW:
    def __init__(self, params, lrs, wds, betas=(0.9, 0.98), eps=1e-8):
        self.params = list(params)
        dt, dev = self.params[0].dtype, self.params[0].device
        self.lrs = torch.as_tensor(lrs, dtype=dt, device=dev)
        self.wds = torch.as_tensor(wds, dtype=dt, device=dev)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def _view(self, vec, p):
        return vec.view(-1, *([1] * (p.dim() - 1)))

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.b1, self.b2
        bc1 = 1 - b1 ** self.t
        bc2 = 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            lr = self._view(self.lrs, p)
            wd = self._view(self.wds, p)
            p.mul_(1 - lr * wd)
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
            p.sub_((lr / bc1) * m / denom)

    def state_dict(self):
        return {"t": self.t, "m": [x.clone() for x in self.m], "v": [x.clone() for x in self.v]}

    def load_state_dict(self, sd):
        self.t = sd["t"]
        for dst, src in zip(self.m, sd["m"]):
            dst.copy_(src)
        for dst, src in zip(self.v, sd["v"]):
            dst.copy_(src)


def train_step(model, opt, Xtr, Ytr):
    logits = model(Xtr)
    E, B, P = logits.shape
    loss = F.cross_entropy(logits.reshape(-1, P), Ytr.reshape(-1), reduction="none")
    loss = loss.view(E, B).mean(1).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()


@torch.no_grad()
def evaluate(model, X, Y, train_idx, test_idx, seen, chunk=4096):
    E = model.E
    ce_all, ok_all, maxlog = [], [], torch.zeros(E, device=X.device)
    for s in range(0, X.shape[0], chunk):
        xb = X[s:s + chunk].unsqueeze(0).expand(E, -1, -1)
        yb = Y[s:s + chunk].unsqueeze(0).expand(E, -1)
        lo = model(xb)
        ce_all.append(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), yb.reshape(-1),
                                      reduction="none").view(E, -1))
        ok_all.append((lo.argmax(-1) == yb).float())
        maxlog = torch.maximum(maxlog, lo.abs().amax(dim=(1, 2)))
    ce, ok = torch.cat(ce_all, 1), torch.cat(ok_all, 1)
    ok_te = ok.gather(1, test_idx)
    seen_f = seen.float()
    w2 = sum(q.pow(2).flatten(1).sum(1) for q in model.parameters())
    last = model.W2 if model.kind == "mlp" else model.W_U
    return {
        "train_loss": ce.gather(1, train_idx).mean(1),
        "train_acc": ok.gather(1, train_idx).mean(1),
        "test_loss": ce.gather(1, test_idx).mean(1),
        "test_acc": ok_te.mean(1),
        "test_acc_seen": (ok_te * seen_f).sum(1) / seen_f.sum(1).clamp(min=1),
        "test_acc_unseen": (ok_te * (1 - seen_f)).sum(1) / (1 - seen_f).sum(1).clamp(min=1),
        "w_norm": w2.sqrt(),
        "max_abs_logit": maxlog,
        "zero_loss_frac": (ce.gather(1, train_idx) == 0).float().mean(1),
        "out_w_norm": last.flatten(1).norm(dim=1),
    }


def first_sustained(values, steps, thr, confirm):
    streak, cand = 0, None
    for v, s in zip(values, steps):
        if v >= thr:
            if streak == 0:
                cand = s
            streak += 1
            if streak >= confirm:
                return cand
        else:
            streak = 0
    return None


def summarize_member(rows, thr=0.99, confirm=3, grok_delay=1000):
    steps = [r["step"] for r in rows]
    mem = first_sustained([r["train_acc"] for r in rows], steps, thr, confirm)
    gen = first_sustained([r["test_acc"] for r in rows], steps, thr, confirm)
    gen_u = first_sustained([r["test_acc_unseen"] for r in rows], steps, thr, confirm)
    if gen is not None:
        if mem is None or gen - mem < grok_delay:
            phase = "comprehension"
        else:
            phase = "grokking"
    elif mem is not None:
        phase = "memorization"
    else:
        phase = "confusion"
    logit_at_mem = None
    if mem is not None:
        logit_at_mem = next(r["max_abs_logit"] for r in rows if r["step"] == mem)
    last = rows[-1]
    return {
        "mem_step": mem, "gen_step": gen, "gen_step_unseen": gen_u,
        "delay": (gen - mem) if (gen is not None and mem is not None) else None,
        "phase": phase, "censored": gen is None,
        "final_train_acc": last["train_acc"], "final_test_acc": last["test_acc"],
        "final_test_acc_unseen": last["test_acc_unseen"],
        "final_max_abs_logit": last["max_abs_logit"], "max_abs_logit_at_mem": logit_at_mem,
    }


class _Detector:
    def __init__(self, thr, confirm):
        self.thr, self.confirm = thr, confirm
        self.streak, self.cand, self.found = 0, None, None

    def update(self, step, value):
        if self.found is not None:
            return
        if value >= self.thr:
            if self.streak == 0:
                self.cand = step
            self.streak += 1
            if self.streak >= self.confirm:
                self.found = self.cand
        else:
            self.streak = 0


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_text(text, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _file_sha256():
    try:
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "unknown"


def _gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _member_params(model, i):
    return {n: t[i].detach().cpu().clone() for n, t in model.named_parameters()}


def _write_csv(path, cols, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])
    os.replace(tmp, path)


def build_job_data(job):
    p = job["p"]
    X, Y, mirror = make_table(p, job["op"])
    tr, te, sn = [], [], []
    for m in job["members"]:
        a, b = make_split(p, job["train_frac"], m["data_seed"])
        tr.append(a)
        te.append(b)
        sn.append(mirror_seen(a, b, mirror, p))
    train_idx = torch.stack(tr).to(DEV)
    test_idx = torch.stack(te).to(DEV)
    seen = torch.stack(sn).to(DEV)
    X, Y = X.to(DEV), Y.to(DEV)
    return X, Y, train_idx, test_idx, seen


JOB_DEFAULTS = dict(eval_every=50, ckpt_every=2000, patience=2000, thr=0.99, confirm=3,
                    log_every=1000, snapshot_member=0)


def run_job(job, root, _interrupt_at=None, quiet=False):
    job = {**JOB_DEFAULTS, **job}
    job_dir = os.path.join(root, "runs", job["job_id"])
    done_flag = os.path.join(job_dir, "DONE")
    if os.path.exists(done_flag):
        if not quiet:
            print(f"{job['job_id']}: already done")
        return job_dir
    os.makedirs(os.path.join(job_dir, "snapshots"), exist_ok=True)
    ckpt_path = os.path.join(job_dir, "ckpt.pt")
    assert job["ckpt_every"] % job["eval_every"] == 0

    members = job["members"]
    E, p = len(members), job["p"]
    X, Y, train_idx, test_idx, seen = build_job_data(job)
    Xtr, Ytr = X[train_idx], Y[train_idx]
    n_train = train_idx.shape[1]

    model = build_model(job["model"], p, job["width"], members)
    opt = EnsembleAdamW(model.parameters(), [m["lr"] for m in members], [m["wd"] for m in members])
    fps = train_flops_per_step(job["model"], p, job["width"], n_train)

    config = dict(job=job, code_version=CODE_VERSION, code_sha256=_file_sha256(),
                  torch_version=torch.__version__, device=_gpu_name(),
                  n_params=n_params_per_member(model), flops_per_step=fps, n_train=n_train)
    _atomic_text(json.dumps(config, indent=1), os.path.join(job_dir, "config.json"))

    hist = []
    det_gen = [_Detector(job["thr"], job["confirm"]) for _ in range(E)]
    start, sec_before = 0, 0.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        hist, det_gen, start, sec_before = ck["hist"], ck["det_gen"], ck["step"], ck["sec"]
        if not quiet:
            print(f"{job['job_id']}: resumed at step {start}")

    def do_eval(step, sec):
        mt = evaluate(model, X, Y, train_idx, test_idx, seen)
        cols = {k: v.tolist() for k, v in mt.items()}
        for i in range(E):
            hist.append([i, step, round(sec, 3)] + [cols[c][i] for c in HIST_COLS[3:]])
            det_gen[i].update(step, cols["test_acc"][i])
        return cols

    def all_done(step):
        return all(d.found is not None and step >= d.found + job["patience"] for d in det_gen)

    def snapshot(step):
        if step in SNAPSHOT_STEPS:
            _atomic_torch_save(_member_params(model, job["snapshot_member"]),
                               os.path.join(job_dir, "snapshots", f"step_{step:06d}.pt"))

    if start == 0:
        do_eval(0, 0.0)
        snapshot(0)

    if DEV == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    step = start
    stopped_early = False
    while step < job["max_steps"]:
        step += 1
        train_step(model, opt, Xtr, Ytr)
        if _interrupt_at is not None and step == _interrupt_at:
            raise RuntimeError(f"test interrupt at step {step}")
        if step % job["eval_every"] == 0 or step == job["max_steps"]:
            if DEV == "cuda":
                torch.cuda.synchronize()
            sec = sec_before + time.time() - t0
            cols = do_eval(step, sec)
            snapshot(step)
            if not quiet and job["log_every"] and step % job["log_every"] == 0:
                ta, te = sorted(cols["train_acc"]), sorted(cols["test_acc"])
                n_gen = sum(d.found is not None for d in det_gen)
                print(f"{job['job_id']} step {step:>6}/{job['max_steps']} | train acc med "
                      f"{ta[E // 2]:.3f} | test acc min/med/max {te[0]:.3f}/{te[E // 2]:.3f}/"
                      f"{te[-1]:.3f} | generalized {n_gen}/{E} | {sec / 60:.1f} min", flush=True)
            if all_done(step):
                stopped_early = True
            if step % job["ckpt_every"] == 0 and not stopped_early and step < job["max_steps"]:
                _atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), hist=hist,
                                        det_gen=det_gen, step=step, sec=sec), ckpt_path)
            if stopped_early:
                break

    torch.save({"params": {n: t.detach().cpu() for n, t in model.named_parameters()},
                "members": members}, os.path.join(job_dir, "final_params.pt"))
    _write_csv(os.path.join(job_dir, "history.csv"), HIST_COLS,
               [dict(zip(HIST_COLS, r)) for r in hist])
    n_params = n_params_per_member(model)
    summary = []
    for i, m in enumerate(members):
        rows = [dict(zip(HIST_COLS, r)) for r in hist if r[0] == i]
        s = summarize_member(rows, job["thr"], job["confirm"])
        summary.append(dict(job_id=job["job_id"], group=job["group"], model=job["model"],
                            width=job["width"], n_params=n_params, p=p, op=job["op"],
                            train_frac=job["train_frac"], data_seed=m["data_seed"],
                            init_seed=m["init_seed"], lr=m["lr"], wd=m["wd"],
                            init_scale=m.get("init_scale", 1.0), out_scale=m.get("out_scale", 1.0),
                            flops_per_step=fps, max_steps=job["max_steps"], steps_run=step,
                            code_version=CODE_VERSION, **s))
    _write_csv(os.path.join(job_dir, "summary.csv"), SUMMARY_COLS, summary)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    open(done_flag, "w").close()
    if not quiet:
        n_gen = sum(not s["censored"] for s in summary)
        print(f"{job['job_id']}: finished at step {step}, generalized {n_gen}/{E}", flush=True)
    return job_dir


P, TRAIN_FRAC, LR, WD = 97, 0.4, 1e-3, 1.0
CAP = 200_000
FLOP_CAP = 1e14
T_WIDTHS = [16, 24, 32, 48, 64, 96]
M_WIDTHS = [16, 32, 64, 128, 256, 512]
M_WIDTHS_EXTRA = [160, 192, 224, 320, 384, 768, 1024]
T_WIDTHS_EXTRA = [128, 192, 256]

GROUP_ORDER = ["main_add", "rq2_long", "rq2_mlp_widths", "rq2_tf_wide"]


def equal_flop_cap(model, width):
    fps = train_flops_per_step(model, P, width, round(TRAIN_FRAC * P * P))
    return max(CAP, int(math.ceil(FLOP_CAP / fps / 50)) * 50)


def member(s=None, lr=LR, wd=WD, init_scale=1.0, out_scale=1.0, data_seed=None, init_seed=None):
    return dict(data_seed=1000 + s if data_seed is None else data_seed,
                init_seed=2000 + s if init_seed is None else init_seed,
                lr=lr, wd=wd, init_scale=init_scale, out_scale=out_scale)


def _job(group, model, width, members, op="add", train_frac=TRAIN_FRAC, max_steps=CAP):
    return dict(job_id=f"{group}_{model}_w{width:04d}_{op}_tf{train_frac:.2f}", group=group,
                model=model, width=width, p=P, op=op, train_frac=train_frac,
                members=members, max_steps=max_steps)


def _both(t_widths, m_widths):
    return [("transformer", w) for w in t_widths] + [("mlp", w) for w in m_widths]


def make_jobs(group):
    seeds = [member(s) for s in range(10)]
    if group == "main_add":
        return [_job(group, model, w, seeds) for model, w in _both(T_WIDTHS, M_WIDTHS)]
    if group == "rq2_long":
        return [_job(group, model, w, seeds, max_steps=equal_flop_cap(model, w))
                for model, w in _both([16, 24, 32], [128])]
    if group == "rq2_mlp_widths":
        return [_job(group, "mlp", w, seeds, max_steps=equal_flop_cap("mlp", w))
                for w in M_WIDTHS_EXTRA]
    if group == "rq2_tf_wide":
        return [_job(group, "transformer", w, seeds, max_steps=equal_flop_cap("transformer", w))
                for w in T_WIDTHS_EXTRA]
    raise ValueError(f"unknown group {group!r}")


def run_group(group, root, time_limit_hours=None):
    t_start = time.time()
    jobs = make_jobs(group)
    for i, job in enumerate(jobs):
        if os.path.exists(os.path.join(root, "runs", job["job_id"], "DONE")):
            continue
        if time_limit_hours is not None and (time.time() - t_start) / 3600 > time_limit_hours:
            print(f"time limit reached; {len(jobs) - i} jobs left in {group}")
            return
        print(f"\n[{i + 1}/{len(jobs)}] {job['job_id']} ({len(job['members'])} members)", flush=True)
        run_job(job, root)
    print(f"group {group}: all {len(jobs)} jobs done")


def group_status(group, root):
    done = started = 0
    jobs = make_jobs(group)
    for job in jobs:
        d = os.path.join(root, "runs", job["job_id"])
        if os.path.exists(os.path.join(d, "DONE")):
            done += 1
        elif os.path.exists(os.path.join(d, "ckpt.pt")):
            started += 1
    return dict(group=group, jobs=len(jobs), done=done, in_progress=started,
                not_started=len(jobs) - done - started)
