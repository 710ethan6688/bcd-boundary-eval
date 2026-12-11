"""Verify WHU-CD 7-bucket 2,537/587 partitioning, 118-tile one-sided FP reversal,
and multi-scale spatial-block bootstrap sensitivity (1,024 / 2,048 / 4,096 px)
from repo-relative per-tile count arrays in `data/`.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

TILE_NPZ = Path(__file__).resolve().parent / "data" / "whu_2537tiles_7buckets_counts.npz"
B_BOOT = 20000
BOOT_SEED = 20261209


def bf1_from_arr4(arr4: np.ndarray) -> np.ndarray:
    pm, gm, pb, gb = arr4[..., 0], arr4[..., 1], arr4[..., 2], arr4[..., 3]
    p = np.divide(pm, pb, out=np.zeros_like(pm, dtype=np.float64), where=pb > 0)
    r = np.divide(gm, gb, out=np.zeros_like(gm, dtype=np.float64), where=gb > 0)
    d = p + r
    return 100.0 * np.divide(2.0 * p * r, d, out=np.zeros_like(d, dtype=np.float64), where=d > 0)


def main() -> int:
    z = np.load(TILE_NPZ, allow_pickle=False)
    names = z["bucket_names"].tolist()
    yx = z["yx"]
    bid = z["bucket_id"]
    in587 = z["in_comp587"]
    sw_a = z["switched_adapt77"]
    sw_f = z["switched_fix70"]
    u_1m = z["unet_adapt_bf1"][:, 1, :]
    s_1m = z["siam_adapt_bf1"][:, 1, :]

    counts = {names[i]: int((bid == i).sum()) for i in range(len(names))}
    assert counts == {
        "inc_555_gt_in_11px": 555,
        "inc_2_gt_border_dual_fp": 2,
        "inc_30_gt0_dual_fp": 30,
        "exc_36_gt_border_only": 36,
        "exc_1796_gt0_both_empty": 1796,
        "exc_85_gt0_siam_only_fp": 85,
        "exc_33_gt0_unet_only_fp": 33,
    }
    assert int(in587.sum()) == 587
    assert int(sw_a.sum()) == 77 and int(sw_f.sum()) == 70

    # 1.0 m adaptive BF1 sequential filtering trajectory (SiamDiff - U-Net)
    drop_118 = (bid == names.index("exc_85_gt0_siam_only_fp")) | (bid == names.index("exc_33_gt0_unet_only_fp"))
    assert int(drop_118.sum()) == 118
    keep_2419 = ~drop_118

    d_all = float(bf1_from_arr4(s_1m.sum(0)) - bf1_from_arr4(u_1m.sum(0)))
    d_2419 = float(bf1_from_arr4(s_1m[keep_2419].sum(0)) - bf1_from_arr4(u_1m[keep_2419].sum(0)))
    d_587 = float(bf1_from_arr4(s_1m[in587].sum(0)) - bf1_from_arr4(u_1m[in587].sum(0)))

    print("=== WHU-CD 7-Bucket Definition & One-Sided FP Flip (1.0 m Adaptive BF1) ===")
    print(f"  All 2,537 tiles      : {d_all:+.4f} pp")
    print(f"  Drop 85+33 FP (2,419): {d_2419:+.4f} pp (shift {d_2419 - d_all:+.4f} pp)")
    print(f"  Comparable 587 tiles : {d_587:+.4f} pp (total shift {d_587 - d_all:+.4f} pp)")
    assert round(d_all, 4) == -0.7014
    assert round(d_2419, 4) == 0.2398
    assert round(d_587, 4) == 0.3260

    print("\n=== Multi-Scale Square Spatial-Block Bootstrap Sensitivity (587 - 2,537 Shift) ===")
    expected_cis = {
        1024: (165, [0.364, 1.902]),
        2048: (48, [0.423, 1.914]),
        4096: (12, [0.448, 2.197]),
    }
    for bsz in (1024, 2048, 4096):
        blks = sorted({(int(y // bsz), int(x // bsz)) for y, x in yx})
        bidx = {b: i for i, b in enumerate(blks)}
        g = len(blks)
        ca_all = np.zeros((g, 2, 4), dtype=np.int64)
        ca_587 = np.zeros((g, 2, 4), dtype=np.int64)
        for t_i, (y, x) in enumerate(yx):
            bi = bidx[(int(y // bsz), int(x // bsz))]
            ca_all[bi, 0] += u_1m[t_i]
            ca_all[bi, 1] += s_1m[t_i]
            if in587[t_i]:
                ca_587[bi, 0] += u_1m[t_i]
                ca_587[bi, 1] += s_1m[t_i]
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, g, size=(B_BOOT, g))
        sh = (
            (bf1_from_arr4(ca_587[idx, 1].sum(1)) - bf1_from_arr4(ca_587[idx, 0].sum(1)))
            - (bf1_from_arr4(ca_all[idx, 1].sum(1)) - bf1_from_arr4(ca_all[idx, 0].sum(1)))
        )
        ci = [round(float(v), 3) for v in np.percentile(sh, [2.5, 97.5])]
        obs = float(
            (bf1_from_arr4(ca_587[:, 1].sum(0)) - bf1_from_arr4(ca_587[:, 0].sum(0)))
            - (bf1_from_arr4(ca_all[:, 1].sum(0)) - bf1_from_arr4(ca_all[:, 0].sum(0)))
        )
        print(f"  {bsz:4d} px ({g:3d} blocks): shift={obs:+.3f} pp | 95% CI={ci}")
        assert g == expected_cis[bsz][0] and ci == expected_cis[bsz][1]

    print("\nWHU 7-bucket & multi-scale spatial-block assertions PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
