# RL entropy lab

An interactive study of how reward type, entropy coefficient and KL penalty change what reinforcement learning does to a small policy, measured on prompt combinations the model never saw during training.

**Live demo:** https://ishaan786.github.io/RL-Entropy-Lab/

## What is in this repo

| Path | What it is |
|---|---|
| `index.html`, `engine.js`, `app.js` | The lab page. `engine.js` trains a small network in the browser (warm-up, then GRPO, mean-baseline or REINFORCE). `app.js` draws the charts, the policy map and the network inspector. |
| `train/grpo_compositional.py` | The same experiment in PyTorch with a small Transformer policy. It writes `runs.json`. |
| `runs.json` | Results from the PyTorch runs (5 seeds per setting). The page loads this file when it opens and overlays the runs on the charts. |

## The task

A prompt is a pair `(a, b)`. Two hidden maps turn it into an answer `(f(a), g(b))`. The policy is first warmed up with supervised labels on some pairs, then trained with RL on other pairs using reward only, and finally tested on pairs it never saw. Held-out accuracy therefore measures whether the two learned skills combine on new pairs.

## How to use the page

- Pick a reward (verifiable, or label-free majority vote), the advantage type, the entropy coefficient and the KL coefficient, then press **Run RL**. Sliders marked "live" can be changed while training runs.
- Click any cell of the **policy map** to inspect that prompt: its answer distribution, sampled rollouts, and the network's hidden activations.
- **Run 5 seeds and save** repeats the run with different task splits and initializations and draws the mean with a band of one standard deviation.
- **Import runs from JSON** overlays your own results. This page opens with the PyTorch runs from `runs.json` already loaded.

## Results (PyTorch, 5 seeds)

Held-out prompts, mean over 5 seeds. Held-out accuracy at the start of RL (after warm-up) was **0.360 ± 0.107** for every setting, because they share the same warm-up. Values are read from the table in the live page and rounded to two decimals.

| Setting | Held-out accuracy at end | Change vs warm-up | Entropy (nats) | pass@8 | Confidently wrong |
|---|---|---|---|---|---|
| Verifiable reward, GRPO | 0.69 | +0.33 | 0.32 | 0.73 | 0.13 |
| Entropy coefficient +0.3 | 0.73 | +0.37 | 0.53 | 0.85 | 0.02 |
| Entropy coefficient -0.1 | 0.64 | +0.28 | 0.25 | 0.69 | 0.23 |
| Label-free (majority vote) | 0.34 | -0.02 | 0.30 | 0.41 | 0.47 |

What the runs show:

- A verifiable reward lifts held-out accuracy well above the warm-up level.
- A positive entropy coefficient keeps the policy more spread out and leaves very few answers that are confidently wrong (0.02, against 0.13 for plain GRPO and 0.23 when entropy is pushed down).
- The label-free majority-vote reward, started from this weak warm-up, does not improve held-out accuracy, and nearly half of its held-out answers are confidently wrong.

## Reproduce the PyTorch results

```bash
pip install torch numpy
python train/grpo_compositional.py --name "GRPO, verifiable" --seeds 5 --out runs.json
python train/grpo_compositional.py --name "Entropy +0.3" --beta-h 0.3 --seeds 5 --out runs.json --append
python train/grpo_compositional.py --name "Entropy -0.1" --beta-h -0.1 --seeds 5 --out runs.json --append
python train/grpo_compositional.py --name "Label-free" --reward majority --seeds 5 --out runs.json --append
```

This runs on a CPU in a couple of minutes, including on the free tier of Google Colab. Run `python train/grpo_compositional.py --help` to see every option.

## Limitations

- This is a small toy task with a single-step policy. Held-out prompts share their two skills with the training prompts, so the experiment measures compositional generalization, not transfer to a new domain.
- Five seeds is a small sample, and the seed-to-seed spread is large (the warm-up alone is 0.360 ± 0.107). The differences in final accuracy between the verifiable, +0.3 and -0.1 settings are small compared with that spread, so read them as a trend, not a proven ranking. The gap in the confidently-wrong rate is larger and clearer.
- The label-free reward is a majority vote over sampled answers. It is related to, but not the same as, minimizing entropy in a latent space.
- The reward comes from a verifier or a majority vote, with no model of human preference, so this is reinforcement learning with verifiable rewards rather than full RLHF.
- The in-browser engine and the PyTorch script use different models and training budgets. The numbers above come from the PyTorch runs only.
