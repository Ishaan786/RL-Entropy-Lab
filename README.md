# RL entropy lab

An interactive study of how reward type, entropy coefficient and KL penalty change what reinforcement learning does to a small model (the policy), measured on pair combinations the model never saw during training.

**Live demo:** https://ishaan786.github.io/RL-Entropy-Lab/

## The question, in plain words

Can a model that is only told "right" or "wrong" still answer combinations it never practised, and does keeping it a little uncertain while it learns help?

In technical terms: how the reward type, the entropy coefficient and the KL penalty affect held-out compositional generalization under reinforcement learning with verifiable rewards.

**The task.** Every question is a pair of codes, `a` and `b`. Two secret rules translate them: Rule 1 turns `a` into a new code and Rule 2 turns `b` into a new code. The correct answer is the two new codes together. The model is never shown the rules. Example: for the pair (4, 10), Rule 1 might turn 4 into 4 and Rule 2 turn 10 into 3, so the answer is 4·3.

**Three steps.**
1. Warm-up: the model is shown the right answers for some pairs.
2. Reinforcement learning: on other pairs it only gets a 1 for right or a 0 for wrong, and repeats what worked.
3. Exam: it is scored on pairs it has never seen. A good score means it learned the two rules and can combine them.

**Why two codes and not one.** With a single random lookup table, a held-out value would be one the model never saw, so nothing it learned could help. With two independent codes, every held-out pair is a new combination of values the model has seen in other pairs. This is a minimal, controlled form of held-out combinations, not a deep test of composition.

## What is in this repo

| Path | What it is |
|---|---|
| `index.html`, `engine.js`, `app.js` | The lab page. `engine.js` trains a small network in the browser (warm-up, then GRPO, mean-baseline or REINFORCE). `app.js` draws the charts, the policy map and the network inspector. |
| `train/grpo_compositional.py` | The same experiment in PyTorch with a small Transformer policy. It writes `runs.json`. |
| `runs.json` | Results from the PyTorch runs (5 seeds per setting). The page loads this file when it opens and overlays the runs on the charts. |
| `train/trl_grpo_entropy.ipynb` | Colab notebook that repeats the study on a real language model (Qwen2.5-0.5B-Instruct) with Hugging Face Transformers and TRL. |
| `train/trl_results.json` | Raw results from that notebook (3 seeds per setting). |

## How to use the page

- Read the **Start here** box at the top. It explains the task with a live example from the current run, and has a glossary.
- **Try this** has two parts. The quick-look buttons run one training run. **Fair test** runs the baseline and the uncertainty bonus on 5 seeds each and reports the averages.
- Pick a reward (verifiable, or label-free majority vote), the advantage type, the entropy coefficient and the KL coefficient, then press **Run RL**. Sliders marked "live" can be changed while training runs.
- Click any square of the **map of every pair** to inspect that pair: its answer probabilities and sampled guesses. Under "Advanced: look inside the network" you can see the network's hidden activations.
- **Run 5 seeds and save** repeats the run with different task splits and initializations and draws the mean with a band of one standard deviation.
- **Import runs from JSON** overlays your own results. The page opens with the PyTorch runs from `runs.json` already loaded and marked "PyTorch". Runs you save on the page are marked "browser".

## Results (PyTorch, 5 seeds)

Held-out pairs, mean over 5 seeds. Held-out accuracy at the start of RL (after warm-up) was **0.360 ± 0.107** for every setting, because they share the same warm-up. Values are read from the table in the live page and rounded to two decimals.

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

### The in-browser version is a separate, easier setup

The page's own training engine is smaller and reaches a higher starting point (about 0.5 held-out accuracy after warm-up, against 0.36 in PyTorch), so its numbers are not comparable with the table above. The **Fair test** button on the page reports its own 5-seed comparison. With the default settings and seeds 0 to 4, it gave held-out accuracy 0.86 ± 0.09 for the baseline and 0.95 ± 0.02 for the +0.3 bonus, with no confidently wrong answers in either. So the confidently-wrong gap in the table above comes from the PyTorch version only, and the browser version shows it only when entropy is pushed down (coefficient -0.1).

## Reproduce the PyTorch results

```
pip install torch numpy
python train/grpo_compositional.py --name "GRPO, verifiable" --seeds 5 --out runs.json
python train/grpo_compositional.py --name "Entropy +0.3" --beta-h 0.3 --seeds 5 --out runs.json --append
python train/grpo_compositional.py --name "Entropy -0.1" --beta-h -0.1 --seeds 5 --out runs.json --append
python train/grpo_compositional.py --name "Label-free" --reward majority --seeds 5 --out runs.json --append
```

This runs on a CPU in a couple of minutes, including on the free tier of Google Colab. Run `python train/grpo_compositional.py --help` to see every option.

## Extension: the same question on a real language model (Hugging Face TRL)

`train/trl_grpo_entropy.ipynb` repeats the experiment on Qwen2.5-0.5B-Instruct, using Hugging Face Transformers and TRL's `GRPOTrainer`. Each prompt gives two small arithmetic expressions, and the model must work them out and finish with `Answer: A B`. Some `(a, b)` pairs are held out and never used in training. The run used 3 seeds, 20 steps and a learning rate of 2e-6 on a Colab T4 GPU. Raw results are in `train/trl_results.json`.

| Setting | Held-out accuracy (before → after) | pass@4 after | Entropy per token after |
|---|---|---|---|
| Plain GRPO (entropy coefficient 0.0) | 0.06 → 0.99 | 1.00 | 0.11 |
| Entropy bonus 0.05 | 0.06 → 0.57 | 0.87 | 0.98 |

- Plain GRPO learned the task in about 16 steps. Most of the starting error was output format. Entropy fell from about 0.42 to 0.11 per token, and to 0.01 in one seed.
- An entropy coefficient of 0.05 was too large here. In 2 of 3 seeds entropy rose above 1.2 and accuracy fell to 0.62 and 0.20. The third seed (0.90) behaved more like plain GRPO.
- Unlike the small lab model, the bonus did not help. TRL's coefficient is on a different scale (mean per-token entropy of a language model), so the values are not comparable across the two setups. The result shows that the coefficient has to be tuned.

## Limitations

- This is a small toy task with a single-step model. Held-out pairs use the same two rules as the training pairs, so the experiment measures compositional generalization, not transfer to a new domain.
- Five seeds is a small sample, and the seed-to-seed spread is large (the warm-up alone is 0.360 ± 0.107). The differences in final accuracy between the verifiable, +0.3 and -0.1 settings are small compared with that spread, so read them as a trend, not a proven ranking. The gap in the confidently-wrong rate is larger and clearer.
- With very few values per factor (for example 6), the held-out set is tiny (7 pairs) and the model has too little data to learn the rules. In the in-browser version, over 10 seeds, held-out accuracy went only from 0.11 to 0.16, while accuracy on the practice pairs reached 0.61. At the default 14 values it went from 0.50 to 0.90.
- The label-free reward is a majority vote over sampled answers. It is related to, but not the same as, minimizing entropy in a latent space.
- The PyTorch model is a small Transformer, chosen to resemble language-model architecture. The task itself does not need one (the browser version uses a one-hidden-layer network), and the two architectures were not compared.
- The reward comes from a verifier or a majority vote, with no model of human preference, so this is reinforcement learning with verifiable rewards rather than full RLHF.
- The in-browser engine and the PyTorch script use different models and training budgets. The first results table comes from the PyTorch runs only.
- The TRL extension used 3 seeds, one positive entropy coefficient and a task that plain GRPO solves almost completely. A learning rate of 1e-5 was unstable in an early test and is not in the table.

**Acknowledgement:** The design, code and text was developed by Ishaan Gupta, with AI assistance for formatting and proofreading.