# When Do Boundary Rankings Change in Building Change Detection?

Verification scripts, plotting code, and frozen raw count records accompanying the manuscript *"When Do Boundary Rankings Change in Building Change Detection?"* (Yunhan Yang and Qiman Zheng, Sun Yat-sen University). All paths below are repository-relative.

## Recommended Reproduction Order

1. **Recompute main-text `Fig. 2(b)` intervals, `Table III`, and multi-tolerance CIs from raw block/scene counts:**
   ```bash
   python paired_bootstrap_protocol.py
   ```
   Uses `data/whu_48blocks_and_38objblocks_counts.npz` and `data/levir_8models_128scenes_counts.npz` ($B = 20{,}000$, seed `20261209`).
2. **Re-plot main-text `Fig. 2` (`fig2_tolerance_and_filtering.pdf` and `.png`) from verified result JSON:**
   ```bash
   python plot_fig2_resubmission.py
   ```
   Reads `data/step4_manuscript_verified_numbers.json`.
3. **Verify the `587`-tile definition, `118`-tile one-sided FP reversal, and spatial-block scale sensitivity:**
   ```bash
   python verify_whu_subsets_and_blocks.py
   ```
   Uses `data/whu_2537tiles_7buckets_counts.npz` to verify all seven WHU-CD subgroups (`587` comparable vs. `1,950` excluded), the sequential `1.0` m adaptive BF1 shift (`-0.7014 -> +0.2398 -> +0.3260` pp), and `1,024 / 2,048 / 4,096` px spatial-block sensitivity.

## Additional Scripts and Data

- `boundary_claim_acceptance.py` and `check_claims.py`: Deterministic leave-one-out direction checker ($G_{\min} > 0$).
- `rscd_metrics.py`: Regional IoU, F1, inner-contour BF1, and Boundary IoU calculation helpers.
- `plot_fig2_eligibility.py` and `reproduce_table3_checks.py`: Reproduces Supplementary Fig. S2 (`fig2_eligibility_aggregation.pdf`) and WHU-CD 342-tile / 38-block object-level audits.
- `data/step4_manuscript_verified_numbers.json`: Full archived verification tables across WHU-CD and LEVIR-CD (`levir_128`, `levir_126`, `whu`).
