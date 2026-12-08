# Stale Samples Cost GRPO Nothing Until the Learner Drifts From the Sampler

## Abstract

Asynchronous RL for language models trains on answers sampled by a model several updates old, and recent work proposes corrections for these stale samples, including M2PO (Zheng et al. 2025), which argues that PPO clipping discards useful tokens. An 84k-parameter transformer learns 2-digit addition with GRPO from four supervised starts; samples come from the model 1-32 steps old, and we compare ignoring the gap with five published losses over four learning rates (366 runs of 4-7 s). At each method's best learning rate, 32 steps of staleness cost every correction at most 0.019 pass@1, while ignoring staleness loses 0.27-0.46. Damage follows one measured quantity, the mean per-token log-probability gap between learner and sampler: below 0.05 nats, 2 of 67 corrected runs lose more than 0.05; above 0.2, all 58 do. The gap grows with learning rate times staleness. PPO clipping against the sampler keeps the gap smallest and gives the best result in 12 of 18 high-rate settings, beating M2PO in 17. Refreshing the sampler every k+1 steps beats a fixed k-step lag in 40 of 48 pairs.

![](figs/fig1_main.png)

**Figure 1.** Pass@1 after 100 RL steps minus on-policy GRPO at the same learning rate. (a, b) Start with pass@1 0.78, staleness 0-32 steps: at learning rate 1e-4 every correction stays within 0.011 of on-policy at 32 steps, and ignoring staleness (grey) loses 0.27. (c) All 192 corrected runs and 42 runs that ignore staleness from the three useful starts: the loss against on-policy follows the mean learner-sampler log-probability gap; the dotted line marks 0.1 nats per token.

## 1 Introduction

On-policy GRPO (Shao et al. 2024) waits for every batch of answers to finish before the next update. Asynchronous systems let generation run ahead, so a batch is sampled by weights k updates old. AReaL (Fu et al. 2025) corrects this with a decoupled PPO loss that weights tokens by the ratio between the learner before the update and the sampler; IMPALA (Espeholt et al. 2018) truncates the importance weight at 1; M2PO (Zheng et al. 2025) masks only the tokens with the most extreme ratios and drops clipping, reporting that stale data stays useful for 256 updates at 1.7B-32B parameters and that PPO clipping wastes informative tokens under staleness; Mu-GRPO (Tian et al. 2026) relaxes clipping for stale data. Each paper reports one learning rate and a few staleness levels, so it is unclear how much of the damage is staleness and how much is step size, and which loss to pick.

We cross staleness 0-32 with six losses, four learning rates and four supervised starts in a testbed where one run takes under 7 s. Contributions. (1) At each method's best learning rate, staleness 32 costs every correction at most 0.019 pass@1, and ignoring staleness loses 0.27-0.46, so any of the four corrections works once the rate is tuned. (2) The loss against on-policy is predicted by the measured learner-sampler gap (rank correlation -0.85 over 192 runs), and the gap grows with learning rate times staleness (correlation 0.94 in logs for the clipped loss). (3) Above the best learning rate, PPO clipping against the sampler keeps the gap smallest and beats decoupled PPO, truncated IS and M2PO in 15, 16 and 17 of 18 settings, the opposite of the ranking reported for M2PO at LLM scale.

## 2 Setup

Task (`testbed/game.py`): prompts "a+b=" with a, b below 100; reward 1 for the exact sum. Model (`testbed/grpo.py`): a 2-layer transformer, width 64, 84k parameters, started from a cached supervised model after 200, 500, 1,000 or 2,000 steps (pass@1 0.06, 0.55, 0.78, 0.90). RL: 16 prompts by 8 answers per step, group-mean-centred advantage, one update per batch, temperature 1, Adam, 100 steps. Staleness k (`--stale k`): answers are sampled by the model from k updates earlier (the start model for the first k steps); `--stale_mode stage` instead refreshes the sampler every k+1 steps, so staleness cycles from 0 to k. Losses (`--corr`), with learner π, learner before the update π_old and sampler μ: none, PPO clip on π/π_old as if the batch were on-policy; clip, PPO clip (0.2) on π/μ; cliphi, the same with upper bound 0.28; dec, min(π_old/μ, 5) times PPO clip on π/π_old; tis, min(π/μ, 1) times the policy gradient; m2, π/μ without clipping, masking the tokens with the largest (log π/μ)² until their batch mean is at most 0.04. At k = 0 all six losses are the same. The gap is the mean of |log π_old - log μ| over answer tokens and steps. Learning rates 1e-4, 2e-4, 3e-4 and 1e-3. Pass@1 uses 1,000 report problems with 4 samples each. 366 runs took 3.9-6.8 s each; 4 first runs that built a supervised checkpoint took over 10 s and were rerun from the cached checkpoint.

## 3 Results

| Loss on stale samples (start 0.78) | Source | lr 3e-4, k 4 | lr 3e-4, k 16 | lr 3e-4, k 32 | lr 1e-4, k 32 | lr 1e-3, k 4 |
|---|---|---|---|---|---|---|
| 1. PPO clip against the sampler (GRPO) | Shao et al. 2024 | **0.845** | **0.822** | 0.738 | **0.842** | **0.629** |
| 2. Clip-higher, upper bound 0.28 | Yu et al. 2025 | 0.823 | 0.820 | **0.744** | | 0.625 |
| 3. Decoupled PPO, capped behaviour weight | Fu et al. 2025 | 0.828 | 0.797 | 0.695 | 0.834 | 0.462 |
| 4. Truncated importance weight | Espeholt et al. 2018 | 0.822 | 0.815 | **0.744** | 0.839 | 0.378 |
| 5. Second-moment mask (M2PO) | Zheng et al. 2025 | 0.838 | 0.790 | 0.620 | 0.833 | 0.310 |
| ignore staleness | | 0.783 | 0.189 | 0.164 | 0.577 | 0.279 |
| on-policy (k = 0) | | 0.825 | 0.825 | 0.825 | 0.844 | 0.686 |

**Table 1.** Pass@1 after 100 RL steps from the start with pass@1 0.785, at staleness k. Bold marks the best loss in each column. Standard error is about 0.007.

### 3.1 At a tuned learning rate, staleness 32 is nearly free

At learning rates 1e-4 and 2e-4, from the starts with pass@1 0.55 and 0.78, staleness 32 changes pass@1 by -0.066 to +0.001 for the four corrections (clip, dec, tis, m2) against on-policy at the same rate, and by -0.64 to -0.27 when the gap is ignored (Figure 1b). Taking each method's best rate, on-policy reaches 0.628 and 0.846; at staleness 32 clip reaches 0.621 and 0.842, dec 0.630 and 0.834, tis 0.609 and 0.839, and m2 0.626 and 0.833, while ignoring staleness reaches 0.167 and 0.577. At staleness 16 the corrections are within 0.014 of on-policy. The weakest start (pass@1 0.06) does not improve under any setting (best 0.074), so it is left out of the comparisons below.

### 3.2 The learner-sampler gap predicts the damage

Every corrected run logs the mean per-token gap between the learner before each update and the sampler. Over the 192 corrected runs from the three useful starts, the rank correlation between the gap and the change against on-policy is -0.85. Below a gap of 0.05 nats, 2 of 67 runs lose more than 0.05 pass@1 (mean change +0.004); between 0.05 and 0.1, 5 of 35 (mean -0.008); between 0.1 and 0.2, 14 of 32 (mean -0.052); above 0.2, all 58 (Figure 1c). Runs that ignore staleness follow the same curve but reach large gaps faster: 30 of their 42 runs have a gap above 0.1. For the clipped loss the log gap correlates at 0.94 with the log of learning rate times staleness, so halving the rate buys roughly twice the staleness at the same gap.

### 3.3 Above the best rate, clipping against the sampler is the safest loss

At learning rates 3e-4 and 1e-3, staleness 4, 16 and 32, and starts 0.55, 0.78 and 0.90 (18 settings), the plain clipped loss is best in 12, clip-higher in 2, decoupled PPO in 3, M2PO in 1 and truncated IS in none; clip beats decoupled PPO, truncated IS and M2PO in 15, 16 and 17 of 18. The ranking matches the gap: at rate 1e-3 and staleness 8, clip keeps it at 0.27-0.35 nats, decoupled PPO at 0.49-0.56, M2PO at 0.43-0.51, truncated IS at 0.62-0.64 and the uncorrected loss at 0.90-1.00. Clipping against the sampler limits how far each update moves from the sampler, while the other losses only reweight tokens. Clipping touches at most 22% of tokens and M2PO masks up to 36%. At rate 1e-3, which is too high for on-policy GRPO, clip with staleness 1-4 beats on-policy by 0.14-0.17 at the start 0.55 (Figure 2a): the clip against an older sampler acts as a smaller step, but on-policy at 1e-4 (0.628) is still better.

## 4 Related work

GRPO (Shao et al. 2024) and DAPO (Yu et al. 2025) clip the ratio to the sampling policy. AReaL (Fu et al. 2025) runs generation and training asynchronously with a decoupled PPO objective and a bound on staleness. IMPALA (Espeholt et al. 2018) introduced truncated importance weights for actors that lag the learner. M2PO (Zheng et al. 2025) bounds the second moment of the importance weights and reports stable training with 256 updates of staleness on LLMs; Mu-GRPO (Tian et al. 2026) trains in a few long generation stages with relaxed clipping and a veto on negative advantages. We find that at a tuned learning rate the choice among these losses matters little, and that the measured gap, not the staleness count, decides the damage.

## 5 Limits and open questions

The model has 84k parameters, answers are 2-3 tokens of digits, training is 100 steps, and a run measures pass@1 on 1,000 problems. Staleness is counted in updates at equal steps, so the throughput that motivates asynchronous training is not modelled; a fair comparison at equal wall-clock time would give the stale runs more steps. M2PO's claim that clipping discards informative high-entropy tokens may hold for long answers, where a clipped token blocks a whole reasoning step; our answers are too short to test it. Open: does the 0.1-nat gap threshold hold for longer answers and larger models, and can a learning rate that adapts to the measured gap replace the corrections?

## References

Espeholt, L., Soyer, H., Munos, R., et al. IMPALA: Scalable distributed deep-RL with importance weighted actor-learner architectures. arXiv:1802.01561, 2018.

Fu, W., Gao, J., Shen, X., et al. AReaL: A large-scale asynchronous reinforcement learning system for language reasoning. arXiv:2505.24298, 2025.

Shao, Z., Wang, P., Zhu, Q., et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.

Tian, M., Xie, Y., Wei, C. How off-policy can GRPO be? Mu-GRPO for efficient LLM reinforcement learning. arXiv:2605.17570, 2026.

Yu, Q., et al. DAPO: An open-source LLM reinforcement learning system at scale. arXiv:2503.14476, 2025.

Zheng, H., Zhao, J., Chen, B. Prosperity before collapse: How far can off-policy RL reach with stale data on LLMs? arXiv:2510.01161, 2025.

## Appendix A: Other starts and stage refresh

![](figs/fig2_more.png)

**Figure 2.** (a) Start 0.55 at learning rate 1e-3, above the best rate: clip and clip-higher with staleness 1-4 beat on-policy at the same rate. (b) Start 0.90 at rate 3e-4: clip stays within 0.015 of on-policy at staleness 32, and truncated IS loses 0.21 at 16. (c) Each point pairs a fixed k-step lag with refreshing the sampler every k+1 steps (k 4-32, two starts, rates 3e-4 and 1e-3; grey ignore staleness, blue clip, orange truncated IS): the refreshed sampler is better in 40 of 48 pairs, by 0.06-0.10 on average, because its staleness averages k/2.
