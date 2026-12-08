# Baselines: 5 published losses for stale samples

Every row uses `testbed/grpo.py` from the supervised start with pass@1 0.785 (`--sft 1000`), 16 prompts by 8 answers, 100 steps, Adam. Cells are pass@1 after RL at staleness k (`--stale k`); on-policy GRPO reaches 0.825 at learning rate 3e-4, 0.844 at 1e-4 and 0.686 at 1e-3.

| # | Loss | Source | Flags | lr 3e-4, k 4 | lr 3e-4, k 16 | lr 3e-4, k 32 | lr 1e-4, k 32 | lr 1e-3, k 4 |
|---|---|---|---|---|---|---|---|---|
| 1 | PPO clip (0.2) against the sampler | Shao et al. 2024 (GRPO), arXiv:2402.03300 | `--corr clip` | 0.845 | 0.822 | 0.738 | 0.842 | 0.629 |
| 2 | Clip-higher, upper bound 0.28 | Yu et al. 2025 (DAPO), arXiv:2503.14476 | `--corr clip --clip_high 0.28` | 0.823 | 0.820 | 0.744 | | 0.625 |
| 3 | Decoupled PPO, behaviour weight capped at 5 | Fu et al. 2025 (AReaL), arXiv:2505.24298 | `--corr dec` | 0.828 | 0.797 | 0.695 | 0.834 | 0.462 |
| 4 | Truncated importance weight min(π/μ, 1) | Espeholt et al. 2018 (IMPALA), arXiv:1802.01561 | `--corr tis` | 0.822 | 0.815 | 0.744 | 0.839 | 0.378 |
| 5 | Second-moment mask, tau 0.04, no clipping | Zheng et al. 2025 (M2PO), arXiv:2510.01161 | `--corr m2` | 0.838 | 0.790 | 0.620 | 0.833 | 0.310 |

Rows keep only each paper's loss on stale tokens: no dynamic sampling or overlong penalty from DAPO, no interruptible generation from AReaL, no value function or V-trace targets from IMPALA (GRPO has none). The setting this starter recommends: tune the learning rate first; at the tuned rate any row works up to 32 steps of staleness; log the learner-sampler gap and keep it below 0.1 nats per token; above the tuned rate use row 1.
