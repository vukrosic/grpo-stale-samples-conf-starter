# Open questions

Each run takes 4-7 s on one CPU thread. Base command: `python3 testbed/grpo.py --sft 1000 --lr 3e-4 --stale 16 --corr clip --tag NAME --out runs/ideas.jsonl`.

1. **Gap-adaptive learning rate.** Lower the rate whenever the logged gap passes 0.1 nats: does staleness 32 at rate 1e-3 then match on-policy at the tuned rate?
2. **Equal wall-clock.** Give a stale run k/(k+1) more steps to model the generation it overlaps (`--steps 150 --stale 8`): does staleness then win over on-policy?
3. **Longer answers.** Three-digit addition (`--digits 3`): does M2PO's advantage over clipping, reported for long answers, appear once answers are longer?
4. **Staleness beyond 32.** `--stale 64` and `--stale 128` at `--lr 1e-4`: where does the gap pass 0.1, and does the corrected loss still hold?
5. **Sample reuse plus staleness.** `--epochs 2 --stale 8`: do two kinds of off-policy data add up in the gap?
6. **Why clipping wins at high rates.** Log the share of positive-advantage tokens that clipping blocks: does it fall on the tokens whose ratio already grew, as a trust region should?
