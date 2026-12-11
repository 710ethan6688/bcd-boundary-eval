"""Independently recompute all point estimates, leave-one-out G_min values, and
paired bootstrap 95% confidence intervals (B = 20,000, seed = 20261209) directly
from raw per-scene and per-spatial-block integer counts in `data/`.

Outputs verify main-text Fig. 2(a)-(b), Table I-III, and Supplementary Tables S5-S10
without reading summary JSON files during computation.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
WHU_NPZ = DATA_DIR / "whu_48blocks_and_38objblocks_counts.npz"
LEVIR_NPZ = DATA_DIR / "levir_8models_128scenes_counts.npz"

B_BOOT = 20000
BOOT_SEED = 20261209


def bf1_from_arr4(arr4: np.ndarray) -> np.ndarray:
    pm, gm, pb, gb = arr4[..., 0], arr4[..., 1], arr4[..., 2], arr4[..., 3]
    p = np.divide(pm, pb, out=np.zeros_like(pm, dtype=np.float64), where=pb > 0)
    r = np.divide(gm, gb, out=np.zeros_like(gm, dtype=np.float64), where=gb > 0)
    denom = p + r
    return 100.0 * np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)


def biou_from_arr2(arr2: np.ndarray) -> np.ndarray:
    inter, union = arr2[..., 0], arr2[..., 1]
    return 100.0 * np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)


def iou_from_reg(reg: np.ndarray) -> float:
    tp, fp, fn = float(reg[0]), float(reg[1]), float(reg[2])
    return 100.0 * tp / (tp + fp + fn)


def verify_whu() -> None:
    z = np.load(WHU_NPZ, allow_pickle=False)
    subsets = z["subsets"].tolist()   # ['all_2537', 'orig_587', 'gt_593']
    models = z["models"].tolist()     # ['U-Net', 'SiamDiff', 'LRNet']
    s_all, s_587 = subsets.index("all_2537"), subsets.index("orig_587")
    m_u, m_s, m_l = models.index("U-Net"), models.index("SiamDiff"), models.index("LRNet")

    rng = np.random.default_rng(BOOT_SEED)
    idx_48 = rng.integers(0, 48, size=(B_BOOT, 48))
    idx_38 = rng.integers(0, 38, size=(B_BOOT, 38))

    # Full-set regional IoUs
    reg_all = z["reg_b"][s_all].sum(axis=0)
    iou_u, iou_s, iou_l = iou_from_reg(reg_all[m_u]), iou_from_reg(reg_all[m_s]), iou_from_reg(reg_all[m_l])

    # Fig. 2(a) WHU: LRNet - U-Net Fixed-11-px BF1 (all 2,537) & Adaptive 3-px BIoU
    bf1_f11 = z["bf1_fix11_b"]
    u_f11_obs = bf1_from_arr4(bf1_f11[s_all, :, m_u].sum(0))
    l_f11_obs = bf1_from_arr4(bf1_f11[s_all, :, m_l].sum(0))
    d_lu_f11_obs = l_f11_obs - u_f11_obs
    d_lu_f11_boot = bf1_from_arr4(bf1_f11[s_all][idx_48][:, :, m_l].sum(1)) - bf1_from_arr4(bf1_f11[s_all][idx_48][:, :, m_u].sum(1))
    ci_lu_f11 = np.percentile(d_lu_f11_boot, [2.5, 97.5], axis=0).T

    biou_a = z["biou_adapt_b"]
    d_lu_bio3_obs = (biou_from_arr2(biou_a[s_all, :, m_l, :, :2].sum(0)) - biou_from_arr2(biou_a[s_all, :, m_u, :, :2].sum(0)))[0]
    d_lu_bio3_boot = (biou_from_arr2(biou_a[s_all][idx_48][:, :, m_l, :, :2].sum(1)) - biou_from_arr2(biou_a[s_all][idx_48][:, :, m_u, :, :2].sum(1)))[:, 0]
    ci_lu_bio3 = np.percentile(d_lu_bio3_boot, [2.5, 97.5])

    # Fig. 2(b) WHU: SiamDiff - U-Net 1.0 m Adaptive BF1 (All 2,537 vs Orig 587 & Paired Shift)
    bf1_a = z["bf1_adapt_b"]
    d_su_all_obs = bf1_from_arr4(bf1_a[s_all, :, m_s].sum(0)) - bf1_from_arr4(bf1_a[s_all, :, m_u].sum(0))
    d_su_587_obs = bf1_from_arr4(bf1_a[s_587, :, m_s].sum(0)) - bf1_from_arr4(bf1_a[s_587, :, m_u].sum(0))
    d_su_all_boot = bf1_from_arr4(bf1_a[s_all][idx_48][:, :, m_s].sum(1)) - bf1_from_arr4(bf1_a[s_all][idx_48][:, :, m_u].sum(1))
    d_su_587_boot = bf1_from_arr4(bf1_a[s_587][idx_48][:, :, m_s].sum(1)) - bf1_from_arr4(bf1_a[s_587][idx_48][:, :, m_u].sum(1))
    shift_su_boot = d_su_587_boot - d_su_all_boot

    ci_su_all_1m = np.percentile(d_su_all_boot[:, 1], [2.5, 97.5])
    ci_su_587_1m = np.percentile(d_su_587_boot[:, 1], [2.5, 97.5])
    ci_su_sh_1m = np.percentile(shift_su_boot[:, 1], [2.5, 97.5])
    pos_su_sh_1m = int((shift_su_boot[:, 1] > 0).sum())

    # Fixed-11-px 3-px BIoU filtering shift (SiamDiff - U-Net)
    biou_f11 = z["biou_fix11_b"]
    d_su_biou_all = (biou_from_arr2(biou_f11[s_all, :, m_s, :, :2].sum(0)) - biou_from_arr2(biou_f11[s_all, :, m_u, :, :2].sum(0)))[0]
    d_su_biou_587 = (biou_from_arr2(biou_f11[s_587, :, m_s, :, :2].sum(0)) - biou_from_arr2(biou_f11[s_587, :, m_u, :, :2].sum(0)))[0]
    sh_su_biou_boot = (
        (biou_from_arr2(biou_f11[s_587][idx_48][:, :, m_s, :, :2].sum(1)) - biou_from_arr2(biou_f11[s_587][idx_48][:, :, m_u, :, :2].sum(1)))[:, 0]
        - (biou_from_arr2(biou_f11[s_all][idx_48][:, :, m_s, :, :2].sum(1)) - biou_from_arr2(biou_f11[s_all][idx_48][:, :, m_u, :, :2].sum(1)))[:, 0]
    )
    ci_su_biou_sh = np.percentile(sh_su_biou_boot, [2.5, 97.5])

    # WHU 38-block 342-tile / 741-object (tau=0.50) LOO & Bootstrap (Table III Row 5)
    gc38, gd38, gn38 = z["gc38"].astype(np.float64), z["gd38"], z["gn38"].astype(np.float64)
    obs_e38 = 100.0 * (gd38.sum(0) / gn38.sum())
    loo_e = [obs_e38] + [100.0 * ((gd38.sum(0) - gd38[i]) / (gn38.sum() - gn38[i])) for i in range(38)]
    loo_e_gmin = float(np.vstack(loo_e).min())
    boot_e38 = 100.0 * (gd38[idx_38].sum(1) / gn38[idx_38].sum(1)[:, None])
    ci_e38_min = np.percentile(boot_e38.min(axis=1), [2.5, 97.5])
    pos_e38 = int((boot_e38.min(axis=1) > 0).sum())

    # 692-object (tau=0.75) aggregation reversal
    c692, d692_sum = z["c692"].astype(np.float64), z["d692_sum"]
    pooled_692 = bf1_from_arr4(c692[1]) - bf1_from_arr4(c692[0])
    equal_692 = 100.0 * (d692_sum / 692.0)

    print("=== WHU-CD Recomputation From Raw Block Counts (48 & 38 blocks) ===")
    print(f"  Region IoU: U-Net={iou_u:.3f}%, SiamDiff={iou_s:.3f}%, LRNet={iou_l:.3f}% (dIoU LRNet-U={iou_l - iou_u:+.3f} pp)")
    print(f"  LRNet - U-Net Fix-11 BF1: {np.round(d_lu_f11_obs, 3).tolist()} | 95% CIs={np.round(ci_lu_f11, 3).tolist()}")
    print(f"  LRNet - U-Net Adpt 3-px BIoU: {d_lu_bio3_obs:+.3f} pp | 95% CI={np.round(ci_lu_bio3, 3).tolist()}")
    print(f"  Fig. 2(b) SiamDiff - U-Net 1.0 m Adpt BF1:")
    print(f"    All 2,537 : {d_su_all_obs[1]:+.3f} pp | 95% CI={np.round(ci_su_all_1m, 3).tolist()}")
    print(f"    Orig 587  : {d_su_587_obs[1]:+.3f} pp | 95% CI={np.round(ci_su_587_1m, 3).tolist()}")
    print(f"    Shift     : {d_su_587_obs[1] - d_su_all_obs[1]:+.3f} pp | 95% CI={np.round(ci_su_sh_1m, 3).tolist()} ({pos_su_sh_1m}/20000 > 0)")
    print(f"  WHU Fix-11 3-px BIoU flip: {d_su_biou_all:+.3f} -> {d_su_biou_587:+.3f} | shift={d_su_biou_587 - d_su_biou_all:+.3f} pp CI={np.round(ci_su_biou_sh, 3).tolist()}")
    print(f"  Table III Row 5 (342 tiles / 741 objs Equal): LOO G_min={loo_e_gmin:+.4f} pp | Min-3 CI={np.round(ci_e38_min, 3).tolist()} ({pos_e38}/20000 > 0)")
    print(f"  692-obj weighting reversal (0.5 m): pooled={pooled_692[0]:+.3f} -> equal={equal_692[0]:+.3f} pp")

    assert [round(float(v), 3) for v in d_lu_f11_obs] == [-1.149, 1.186, 1.541]
    assert [round(float(v), 3) for v in ci_lu_bio3] == [-4.535, -0.640]
    assert round(float(d_su_587_obs[1] - d_su_all_obs[1]), 3) == 1.027
    assert [round(float(v), 3) for v in ci_su_sh_1m] == [0.423, 1.914]
    assert pos_su_sh_1m == 19998
    assert round(loo_e_gmin, 4) == 0.0426
    assert [round(float(v), 3) for v in ci_e38_min] == [-0.509, 0.779]
    assert pos_e38 == 13574


def verify_levir() -> None:
    z = np.load(LEVIR_NPZ, allow_pickle=False)
    scenes = z["scenes"].tolist()
    models = z["models"].tolist()

    subsets = {
        "official_128": list(range(len(scenes))),
        "excl2_126": [i for i, sc in enumerate(scenes) if sc not in {"test_9", "test_19"}],
    }
    pairs = [
        ("FC-Siam-Diff", "LRNet", "bf1_fix5"),
        ("U-Net", "LRNet", "bf1_fix5"),
        ("SiamDiff", "CDMamba", "bf1_adapt"),
        ("LRNet", "CDMamba", "bf1_fix5"),
        ("LRNet", "EGPNet", "bf1_fix5"),
        ("LRNet", "AYANet", "bf1_fix5"),
        ("BIT", "CDMamba", "bf1_fix5"),
        ("BIT", "EGPNet", "bf1_fix5"),
        ("BIT", "AYANet", "bf1_fix5"),
        ("CDMamba", "EGPNet", "bf1_fix5"),
    ]

    print("\n=== LEVIR-CD Recomputation From Raw Scene Counts (128 & 126 scenes) ===")
    for sname, sidx in subsets.items():
        idx_arr = np.asarray(sidx, dtype=np.int64)
        n_sub = len(idx_arr)
        rng = np.random.default_rng(BOOT_SEED)
        idx_boot = rng.integers(0, n_sub, size=(B_BOOT, n_sub))

        print(f"  [{sname}, n={n_sub}]")
        for left, right, mkey in pairs:
            li, ri = models.index(left), models.index(right)
            sub_arr = z[mkey][idx_arr]
            tot_l, tot_r = sub_arr[:, li].sum(0), sub_arr[:, ri].sum(0)
            obs = bf1_from_arr4(tot_r) - bf1_from_arr4(tot_l)
            loo = [obs] + [bf1_from_arr4(tot_r - sub_arr[k, ri]) - bf1_from_arr4(tot_l - sub_arr[k, li]) for k in range(n_sub)]
            loo_gmin = float(np.vstack(loo).min())
            boot = bf1_from_arr4(sub_arr[idx_boot, ri].sum(1)) - bf1_from_arr4(sub_arr[idx_boot, li].sum(1))
            ci_lvl = np.percentile(boot, [2.5, 97.5], axis=0).T
            ci_min = np.percentile(boot.min(axis=1), [2.5, 97.5])
            pos = int((boot.min(axis=1) > 0).sum())
            print(f"    {left:12s} -> {right:8s} ({mkey:9s}): diff={np.round(obs, 3).tolist()} | LOO={loo_gmin:+.3f} | Min3-CI={np.round(ci_min, 3).tolist()} ({pos}/20000)")

            if sname == "official_128":
                if (left, right, mkey) == ("FC-Siam-Diff", "LRNet", "bf1_fix5"):
                    assert [round(float(v), 3) for v in ci_min] == [5.857, 9.540]
                    assert round(loo_gmin, 3) == 7.340
                elif (left, right, mkey) == ("SiamDiff", "CDMamba", "bf1_adapt"):
                    assert [round(float(v), 3) for v in ci_min] == [-0.092, 0.701]
                    assert round(loo_gmin, 3) == 0.183
                elif (left, right, mkey) == ("LRNet", "CDMamba", "bf1_fix5"):
                    assert [round(float(v), 3) for v in ci_min] == [0.006, 0.729]
                elif (left, right, mkey) == ("U-Net", "LRNet", "bf1_fix5"):
                    assert [round(float(v), 3) for v in obs] == [1.557, 0.422, 0.080]
                    assert [round(float(v), 3) for v in ci_lvl[0]] == [0.502, 2.727]
                    assert [round(float(v), 3) for v in ci_min] == [-0.359, 0.520]
                    assert round(loo_gmin, 3) == 0.016
                elif (left, right, mkey) == ("BIT", "AYANet", "bf1_fix5"):
                    assert [round(float(v), 3) for v in ci_min] == [0.992, 1.888]
                    assert round(loo_gmin, 3) == 1.316
            else:
                if (left, right, mkey) == ("LRNet", "CDMamba", "bf1_fix5"):
                    assert [round(float(v), 3) for v in ci_min] == [0.023, 0.746]


def main() -> int:
    verify_whu()
    verify_levir()
    print("\nIndependent raw-count recomputation & assertions PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
