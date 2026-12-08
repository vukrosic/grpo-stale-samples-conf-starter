<!-- starter-top:start -->
# Stale Samples Cost GRPO Nothing Until the Learner Drifts From the Sampler

**Paper starter** · RL post-training (GRPO) · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** How many updates of staleness can GRPO samples have before pass@1 drops, does the answer depend on the learning rate, and which published loss for stale samples is best?

**Result:** At each method's best learning rate, 32 steps of staleness cost every correction at most 0.019 pass@1 while ignoring staleness loses 0.27-0.46; the damage follows the measured learner-sampler gap (all 58 corrected runs above 0.2 nats lose more than 0.05), and above the tuned rate PPO clipping against the sampler beats the other losses in most settings.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/grpo-stale-samples-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/grpo-stale-samples-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/grpo-stale-samples-conf-starter
cd grpo-stale-samples-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 4-7 s on one CPU thread. Base command: `python3 testbed/grpo.py --sft 1000 --lr 3e-4 --stale 16 --corr clip --tag NAME --out runs/ideas.jsonl`.

**Gap-adaptive learning rate.** Lower the rate whenever the logged gap passes 0.1 nats: does staleness 32 at rate 1e-3 then match on-policy at the tuned rate?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Stale Samples Cost GRPO Nothing Until the Learner Drifts From the Sampler".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
An 84k-parameter transformer learns two-digit addition with GRPO while its answers are sampled by a copy of itself 1-32 updates old, as in asynchronous RL. Six losses on the stale samples (ignore the gap, PPO clip against the sampler as in GRPO, clip-higher as in DAPO, decoupled PPO as in AReaL, truncated importance weights as in IMPALA, the second-moment mask of M2PO) are crossed with four learning rates and four supervised starts. At the best learning rate, 32 steps of staleness cost every correction at most 0.019 pass@1, while ignoring staleness loses 0.27-0.46. The damage follows the measured log-probability gap between learner and sampler, which grows with learning rate times staleness. Above the best rate, clipping against the sampler keeps the gap smallest and is the safest loss. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: training on answers from a slightly old copy of the model is fine as long as the model has not moved far from that copy, which a small learning rate guarantees, and any standard correction then works.

| Path | What it is |
|---|---|
| `testbed/game.py` | Two-digit addition prompts, tokens and exact-match reward. |
| `testbed/grpo.py` | Small transformer, cached supervised start (`--sft` steps), GRPO; `--stale k` samples from the model k updates old, `--stale_mode lag|stage`, `--corr none|clip|dec|tis|m2` picks the loss on stale samples, `--clip_high`, `--is_cap`, `--m2_tau`. One JSON row per run with pass@1, the learner-sampler gap (`gap_mean`), clipped and masked token shares, and timings. |
| `runs/new.jsonl` | All 366 runs, listed in `runs/jobs.jsonl` (`jobs1.jsonl` main grid, `jobs2.jsonl` low rates, stage refresh, start 2,000). |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published losses and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each pass rate. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 30 s (first run builds the supervised checkpoint)
python3 analysis/run_many.py runs/jobs.jsonl runs/new.jsonl    # all runs, about 16 min
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 84k parameters, answers of 2-3 digits, 100 RL steps, 1,000 report problems per run, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
