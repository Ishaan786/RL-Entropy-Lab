# RL entropy lab

An interactive study of how reward type, entropy coefficient and KL penalty change what reinforcement learning does to a small policy, measured on prompt combinations the model never saw.

**Live demo:** https://YOUR-USERNAME.github.io/YOUR-REPO/

## What is in this repo

| Path | What it is |
|---|---|
| `index.html`, `engine.js`, `app.js` | The lab page. `engine.js` trains a small network in the browser (warm-up, then GRPO, mean-baseline or REINFORCE). `app.js` draws the charts, policy map and inspector. |
| `train/grpo_compositional.py` | The same experiment in PyTorch with a small Transformer policy. Writes `runs.json`. |
| `runs.json` | Results from the PyTorch runs. The page loads this file on open and overlays it. |

## The task

A prompt is a pair `(a, b)`. Two hidden maps turn it into an answer `(f(a), g(b))`. The policy trains on some pairs and is tested on pairs it never saw, so held-out accuracy measures whether the two skills combine.

## Reproduce the results

```bash
pip install torch numpy
python train/grpo_compositional.py --name "GRPO, verifiable" --seeds 5 --out runs.json
python train/grpo_compositional.py --name "Entropy +0.3" --beta-h 0.3 --seeds 5 --out runs.json --append
python train/grpo_compositional.py --name "Label-free, 30% warm-up" --reward majority --seeds 5 --out runs.json --append
```

## Results

Mean over 5 seeds, held-out prompts. Replace this table with your own measurements.

| Setting | Held-out accuracy (warm-up to end) | pass@32 | Entropy |
|---|---|---|---|
| Verifiable, GRPO | | | |
| Entropy coefficient +0.3 | | | |
| Entropy coefficient -0.1 | | | |
| Label-free, weak warm-up | | | |
| Label-free, strong warm-up | | | |

## Limitations

- A single-step policy on a toy task. Held-out prompts share skills with training prompts, so this measures compositional generalization, not out-of-domain transfer.
- The label-free reward is majority vote. It is related to, not the same as, entropy minimization in latent space.
- The reward is a verifier or a majority vote, with no human preference model, so this is RL with verifiable rewards rather than RLHF.
