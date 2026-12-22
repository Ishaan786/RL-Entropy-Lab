#!/usr/bin/env python3
"""
GRPO on a compositional task with a small Transformer policy (PyTorch).

Same experiment as the RL entropy lab page, written so every piece is visible:
  * task: a prompt is a pair (a, b); the answer is (f(a), g(b)) for two hidden maps f and g
  * warm-up: supervised cross-entropy on a labelled subset (stands in for SFT)
  * RL: GRPO / mean-baseline / REINFORCE with a verifiable or label-free (majority-vote) reward,
        an entropy coefficient and an exact KL penalty toward the warm-up policy
  * metrics are exact, because the answer vocabulary has only Q*Q tokens
  * results are written as JSON that the lab page can import ("Import runs from JSON")

Example:
  python grpo_compositional.py --name "GRPO verifiable" --seeds 5 --out runs.json
  python grpo_compositional.py --name "GRPO + entropy 0.3" --beta-h 0.3 --seeds 5 --out runs.json --append
  python grpo_compositional.py --name "label-free" --reward majority --lr 0.0003 --seeds 5 --out runs.json --append

Then paste runs.json into the lab page.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KS = [1, 2, 4, 8, 16, 32, 64]
KEYS = ["acc_test", "acc_rl", "acc_sft", "ent_test", "ent_rl", "kl",
        "pass8_test", "conf_wrong_test", "agree", "reward"]


# ----------------------------------------------------------------------------- task
class Task:
    def __init__(self, A, Q, sft_frac, test_frac, seed, device):
        rng = np.random.RandomState(seed)

        def balanced():
            m = np.arange(A) % Q
            rng.shuffle(m)
            return m

        self.A, self.Q, self.V = A, Q, Q * Q
        self.f, self.g = balanced(), balanced()           # the two hidden skills
        n = A * A
        ids = rng.permutation(n)
        n_test, n_sft = round(test_frac * n), round(sft_frac * n)
        self.a = torch.arange(n, device=device) // A
        self.b = torch.arange(n, device=device) % A
        self.y = torch.tensor(self.f[(np.arange(n) // A)] * Q + self.g[(np.arange(n) % A)],
                              device=device, dtype=torch.long)
        t = lambda x: torch.tensor(x, device=device, dtype=torch.long)
        self.split = {"test": t(ids[:n_test]), "sft": t(ids[n_test:n_test + n_sft]),
                      "rl": t(ids[n_test + n_sft:])}


# ----------------------------------------------------------------------------- policy
class Policy(nn.Module):
    """Transformer encoder over three tokens: [CLS, a, b]. The CLS output gives logits over Q*Q answers."""

    def __init__(self, A, V, d=64, heads=4, layers=2):
        super().__init__()
        self.A = A
        self.tok = nn.Embedding(2 * A, d)                 # a-values, then b-values
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, V)

    def forward(self, a, b):
        x = torch.stack([self.tok(a), self.tok(b + self.A)], dim=1)       # [N, 2, d]
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1) + self.pos
        return self.out(self.enc(x)[:, 0])                                # [N, V]


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, ref, task, T):
    logits = model(task.a, task.b) / T
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    ent = -(p * logp).sum(-1)
    p_correct = p.gather(1, task.y[:, None]).squeeze(1)
    conf, guess = p.max(-1)
    out = {}
    for name, idx in task.split.items():
        out["acc_" + name] = p_correct[idx].mean().item() if len(idx) else float("nan")
        out["ent_" + name] = ent[idx].mean().item() if len(idx) else float("nan")
    te = task.split["test"]
    out["pass8_test"] = (1 - (1 - p_correct[te]) ** 8).mean().item()
    out["conf_wrong_test"] = ((guess[te] != task.y[te]) & (conf[te] > 0.8)).float().mean().item()
    idx = task.split["rl"] if len(task.split["rl"]) else task.split["sft"]
    if ref is None:
        out["kl"] = 0.0
    else:
        logq = F.log_softmax(ref(task.a[idx], task.b[idx]) / T, -1)
        out["kl"] = (p[idx] * (logp[idx] - logq)).sum(-1).mean().item()
    return out


@torch.no_grad()
def pass_at_k(model, task, T):
    p = F.softmax(model(task.a, task.b) / T, -1).gather(1, task.y[:, None]).squeeze(1)[task.split["test"]]
    return [(1 - (1 - p) ** k).mean().item() for k in KS]


# ----------------------------------------------------------------------------- training steps
def sft_step(model, opt, task):
    idx = task.split["sft"]
    loss = F.cross_entropy(model(task.a[idx], task.b[idx]), task.y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()


def rl_step(model, ref, opt, task, args):
    pool = task.split["rl"] if len(task.split["rl"]) else task.split["sft"]
    idx = pool[torch.randint(len(pool), (args.B,), device=pool.device)]
    a, b, y = task.a[idx], task.b[idx], task.y[idx]

    logits = model(a, b) / args.T
    logp = F.log_softmax(logits, -1)                      # [B, V]
    p = logp.exp()
    samples = torch.distributions.Categorical(logits=logits.detach()).sample((args.G,)).T   # [B, G]

    truth = (samples == y[:, None]).float()
    if args.reward == "majority":                         # label-free: agree with the group's most common answer
        counts = F.one_hot(samples, task.V).sum(1).float()
        majority = (counts + 1e-3 * p.detach()).argmax(-1)    # ties go to the more likely answer
        r = (samples == majority[:, None]).float()
    else:                                                 # verifiable: compare with the label
        r = truth

    mean = r.mean(1, keepdim=True)
    if args.algo == "grpo":
        std = ((r - mean) ** 2).mean(1, keepdim=True).sqrt()
        adv = (r - mean) / (std + 1e-6)
    elif args.algo == "baseline":
        adv = r - mean
    else:                                                 # reinforce: no baseline
        adv = r

    pg_loss = -(adv.detach() * logp.gather(1, samples)).mean()
    entropy = -(p * logp).sum(-1).mean()
    loss = pg_loss - args.beta_h * entropy
    if args.beta_kl > 0:
        with torch.no_grad():
            logq = F.log_softmax(ref(a, b) / args.T, -1)
        loss = loss + args.beta_kl * (p * (logp - logq)).sum(-1).mean()

    opt.zero_grad()
    loss.backward()
    opt.step()
    return {"reward": r.mean().item(), "agree": (r == truth).float().mean().item()}


# ----------------------------------------------------------------------------- one seeded run
def run_seed(args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = Task(args.A, args.Q, args.sft_frac, args.test_frac, seed, device)
    model = Policy(args.A, task.V, d=args.d, layers=args.layers).to(device)
    hist = {k: [] for k in KEYS}
    steps = []
    ref = None
    step = 0

    def record(extra=None):
        m = evaluate(model, ref, task, args.T)
        steps.append(step)
        for k in KEYS:
            if k in ("agree", "reward"):
                hist[k].append(extra[k] if extra else float("nan"))
            else:
                hist[k].append(m[k])

    record()
    opt = torch.optim.Adam(model.parameters(), lr=args.sft_lr, weight_decay=0.0)
    for i in range(args.sft_steps):
        sft_step(model, opt, task)
        step += 1
        if step % 2 == 0 or i == args.sft_steps - 1:
            record()
    ref = Policy(args.A, task.V, d=args.d, layers=args.layers).to(device)
    ref.load_state_dict(model.state_dict())
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for i in range(args.rl_steps):
        extra = rl_step(model, ref, opt, task, args)
        step += 1
        if step % 2 == 0 or i == args.rl_steps - 1:
            record(extra)
    return steps, hist, pass_at_k(model, task, args.T)


def nan_to_none(x):
    return None if (isinstance(x, float) and not math.isfinite(x)) else (round(x, 5) if isinstance(x, float) else x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="GRPO (PyTorch)")
    ap.add_argument("--out", default="runs.json")
    ap.add_argument("--append", action="store_true", help="add to an existing JSON file instead of replacing it")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--A", type=int, default=14, help="values per factor")
    ap.add_argument("--Q", type=int, default=5, help="outputs per skill; answers = Q*Q")
    ap.add_argument("--sft-frac", type=float, default=0.30)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--sft-steps", type=int, default=150)
    ap.add_argument("--rl-steps", type=int, default=300)
    ap.add_argument("--sft-lr", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--algo", choices=["grpo", "baseline", "reinforce"], default="grpo")
    ap.add_argument("--reward", choices=["verifiable", "majority"], default="verifiable")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--beta-h", type=float, default=0.0, help="entropy coefficient; below 0 minimizes entropy")
    ap.add_argument("--beta-kl", type=float, default=0.0)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_steps, all_hist, all_pk = [], [], []
    for s in range(args.seeds):
        steps, hist, pk = run_seed(args, s, device)
        all_steps.append(steps); all_hist.append(hist); all_pk.append(pk)
        print(f"seed {s}: held-out accuracy {hist['acc_test'][-1]:.3f}, entropy {hist['ent_test'][-1]:.3f}")

    metrics, sd = {}, {}
    for k in KEYS:
        arr = np.array([h[k] for h in all_hist], dtype=float)            # [seeds, T]
        with np.errstate(all="ignore"):
            metrics[k] = [nan_to_none(float(v)) for v in np.nanmean(arr, axis=0)]
            sd[k] = [nan_to_none(float(v)) for v in np.nanstd(arr, axis=0)]
    run = {"name": args.name, "seeds": args.seeds, "steps": all_steps[0], "metrics": metrics, "sd": sd,
           "passk": {"k": KS, "test": [round(float(v), 5) for v in np.mean(all_pk, axis=0)]}}

    path = Path(args.out)
    runs = []
    if args.append and path.exists():
        runs = json.loads(path.read_text())["runs"]
    runs.append(run)
    path.write_text(json.dumps({"runs": runs}))
    print(f"wrote {len(runs)} run(s) to {path}")


if __name__ == "__main__":
    main()
