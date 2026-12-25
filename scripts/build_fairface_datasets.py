"""
Build two clean, dual-model cross-checked YOLOv8 datasets from predictions_fairface.csv
(cross-checked with predictions.csv) and raw/images/, without modifying any existing
CSV or yolo_dataset* folders:

1. yolo_dataset_race_ff/ (4 classes: 0=white, 1=asian, 2=black, 3=latino hispanic)
   + yolo_dataset_race_ff.zip
2. yolo_dataset_gender_ff/ (2 classes: 0=Male, 1=Female)
   + yolo_dataset_gender_ff.zip
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_DIR = Path(__file__).resolve().parent

RACE4_NAMES = ["white", "asian", "black", "latino hispanic"]
RACE4_TO_ID = {name: idx for idx, name in enumerate(RACE4_NAMES)}
RACE4_SET = set(RACE4_NAMES)

ALL6_RACES = ["white", "asian", "black", "latino hispanic", "middle eastern", "indian"]

GENDER_NAMES = ["Male", "Female"]
GENDER_TO_ID = {name: idx for idx, name in enumerate(GENDER_NAMES)}


def bbox_to_yolo(
    x0: float, y0: float, x1: float, y1: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    x0 = max(0.0, min(float(img_w), float(x0)))
    x1 = max(0.0, min(float(img_w), float(x1)))
    y0 = max(0.0, min(float(img_h), float(y0)))
    y1 = max(0.0, min(float(img_h), float(y1)))

    xc = ((x0 + x1) / 2.0) / img_w
    yc = ((y0 + y1) / 2.0) / img_h
    bw = (x1 - x0) / img_w
    bh = (y1 - y0) / img_h

    return (
        min(max(xc, 0.0), 1.0),
        min(max(yc, 0.0), 1.0),
        min(max(bw, 0.0), 1.0),
        min(max(bh, 0.0), 1.0),
    )


def ensure_aligned_race(df_ff: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure aligned 6-class race column exists, merging East Asian & Southeast Asian
    into 'asian' if needed.
    """
    df = df_ff.copy()
    if "race" not in df.columns and "race_fairface7" in df.columns:
        ff7_map = {
            "White": "white",
            "Black": "black",
            "Latino_Hispanic": "latino hispanic",
            "East Asian": "asian",
            "Southeast Asian": "asian",
            "Indian": "indian",
            "Middle Eastern": "middle eastern",
        }
        df["race"] = df["race_fairface7"].map(ff7_map)
    return df


def split_images_multistratified(
    selected_df: pd.DataFrame,
    primary_col: str,
    primary_vals: list[str],
    secondary_col: str,
    secondary_vals: list[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, str]:
    """
    Assign each selected IMAGE to train / val / test (zero image leakage), balancing
    image counts AND face counts across (primary_col, secondary_col) to 70/20/10.
    """
    splits = ["train", "val", "test"]
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    p_totals = selected_df[primary_col].value_counts().to_dict()
    target_sp: dict[tuple[str, str], float] = {}
    for p in primary_vals:
        n = int(p_totals.get(p, 0))
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        n_te = n - n_tr - n_va
        target_sp[("train", p)] = float(n_tr)
        target_sp[("val", p)] = float(n_va)
        target_sp[("test", p)] = float(n_te)

    ps_totals = selected_df.groupby([primary_col, secondary_col]).size().to_dict()
    target_sps: dict[tuple[str, str, str], float] = {}
    for p in primary_vals:
        for s in secondary_vals:
            cnt = float(ps_totals.get((p, s), 0))
            for sp in splits:
                target_sps[(sp, p, s)] = cnt * ratios[sp]

    img_meta: dict[str, dict] = {}
    for img_name, g in selected_df.groupby("image_name", sort=False):
        pc = {p: 0 for p in primary_vals}
        psc = {(p, s): 0 for p in primary_vals for s in secondary_vals}
        for row in g.itertuples(index=False):
            pv = getattr(row, primary_col)
            sv = getattr(row, secondary_col)
            pc[pv] += 1
            if (pv, sv) in psc:
                psc[(pv, sv)] += 1
        img_meta[str(img_name)] = {"n": len(g), "pc": pc, "psc": psc}

    n_imgs = len(img_meta)
    n_tr_i = int(round(n_imgs * train_ratio))
    n_va_i = int(round(n_imgs * val_ratio))
    target_img = {
        "train": float(n_tr_i),
        "val": float(n_va_i),
        "test": float(n_imgs - n_tr_i - n_va_i),
    }

    rng = np.random.default_rng(seed)
    tie = {img: float(rng.random()) for img in sorted(img_meta.keys())}
    rarity = {p: idx for idx, p in enumerate(reversed(primary_vals))}

    def order_key(img: str) -> tuple:
        m = img_meta[img]
        rarest = min(rarity[p] for p, c in m["pc"].items() if c > 0)
        return (-m["n"], rarest, tie[img])

    ordered_imgs = sorted(img_meta.keys(), key=order_key)

    cur_img = {sp: 0.0 for sp in splits}
    cur_sp = {(sp, p): 0.0 for sp in splits for p in primary_vals}
    cur_sps = {(sp, p, s): 0.0 for sp in splits for p in primary_vals for s in secondary_vals}
    img_split: dict[str, str] = {}

    def loss_delta(sp: str, m: dict) -> float:
        delta = 3.0 * ((cur_img[sp] + 1.0 - target_img[sp]) ** 2 - (cur_img[sp] - target_img[sp]) ** 2)
        for p in primary_vals:
            c = m["pc"][p]
            if c == 0:
                continue
            b = (cur_sp[(sp, p)] - target_sp[(sp, p)]) ** 2
            a = (cur_sp[(sp, p)] + c - target_sp[(sp, p)]) ** 2
            ob = max(0.0, cur_sp[(sp, p)] - target_sp[(sp, p)]) ** 2
            oa = max(0.0, cur_sp[(sp, p)] + c - target_sp[(sp, p)]) ** 2
            delta += 12.0 * (a - b) + 25.0 * (oa - ob)
            for s in secondary_vals:
                cs = m["psc"][(p, s)]
                if cs == 0:
                    continue
                sb = (cur_sps[(sp, p, s)] - target_sps[(sp, p, s)]) ** 2
                sa = (cur_sps[(sp, p, s)] + cs - target_sps[(sp, p, s)]) ** 2
                delta += 1.5 * (sa - sb)
        return delta

    for img in ordered_imgs:
        m = img_meta[img]
        best_sp = min(splits, key=lambda sp: (loss_delta(sp, m), tie[img]))
        img_split[img] = best_sp
        cur_img[best_sp] += 1.0
        for p in primary_vals:
            cur_sp[(best_sp, p)] += m["pc"][p]
            for s in secondary_vals:
                cur_sps[(best_sp, p, s)] += m["psc"][(p, s)]

    def total_loss() -> float:
        tot = 0.0
        for sp in splits:
            di = cur_img[sp] - target_img[sp]
            tot += 3.0 * (di * di)
            for p in primary_vals:
                dp = cur_sp[(sp, p)] - target_sp[(sp, p)]
                tot += 12.0 * (dp * dp)
                for s in secondary_vals:
                    ds = cur_sps[(sp, p, s)] - target_sps[(sp, p, s)]
                    tot += 1.5 * (ds * ds)
        return tot

    def move_img(img: str, old_sp: str, new_sp: str) -> None:
        m = img_meta[img]
        cur_img[old_sp] -= 1.0
        cur_img[new_sp] += 1.0
        for p in primary_vals:
            c = m["pc"][p]
            cur_sp[(old_sp, p)] -= c
            cur_sp[(new_sp, p)] += c
            for s in secondary_vals:
                cs = m["psc"][(p, s)]
                cur_sps[(old_sp, p, s)] -= cs
                cur_sps[(new_sp, p, s)] += cs
        img_split[img] = new_sp

    for _ in range(6):
        improved = False
        cur_loss = total_loss()
        for img in ordered_imgs:
            old_sp = img_split[img]
            best_sp = old_sp
            best_loss = cur_loss
            for sp in splits:
                if sp == old_sp:
                    continue
                move_img(img, old_sp, sp)
                cand = total_loss()
                if cand + 1e-9 < best_loss:
                    best_loss = cand
                    best_sp = sp
                move_img(img, sp, old_sp)
            if best_sp != old_sp:
                move_img(img, old_sp, best_sp)
                cur_loss = best_loss
                improved = True
        if not improved:
            break

    return img_split


def write_yolo_dataset(
    selected_df: pd.DataFrame,
    class_names: list[str],
    images_dir: Path,
    output_dir: Path,
    meta_csv_name: str,
) -> Path:
    """Write images, normalized YOLOv8 .txt labels, data.yaml, and metadata CSV."""
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for sp in ("train", "val", "test"):
        (output_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    yolo_coords = [
        bbox_to_yolo(r.x0, r.y0, r.x1, r.y1, int(r.img_width), int(r.img_height))
        for r in selected_df.itertuples(index=False)
    ]
    out_df = selected_df.copy()
    out_df["yolo_xc"] = [c[0] for c in yolo_coords]
    out_df["yolo_yc"] = [c[1] for c in yolo_coords]
    out_df["yolo_w"] = [c[2] for c in yolo_coords]
    out_df["yolo_h"] = [c[3] for c in yolo_coords]
    out_df = out_df.sort_values(["split", "image_name", "face_id"]).reset_index(drop=True)

    for (sp, img_name), group in out_df.groupby(["split", "image_name"], sort=False):
        src_img = images_dir / str(img_name)
        if not src_img.exists():
            raise FileNotFoundError(f"Missing source image: {src_img}")
        shutil.copy2(src_img, output_dir / str(sp) / "images" / str(img_name))

        lines = [
            f"{int(r.class_id)} {r.yolo_xc:.6f} {r.yolo_yc:.6f} {r.yolo_w:.6f} {r.yolo_h:.6f}"
            for r in group.itertuples(index=False)
        ]
        lbl_path = output_dir / str(sp) / "labels" / f"{Path(str(img_name)).stem}.txt"
        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_df.to_csv(output_dir / meta_csv_name, index=False)

    data_yaml = {
        "path": output_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = output_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    return yaml_path


def zip_directory(src_dir: Path, zip_path: Path) -> None:
    """Compress all files inside src_dir into zip_path with clean relative paths."""
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(src_dir).as_posix())


# ==============================================================================
# Dataset 1: yolo_dataset_race_ff (4 classes)
# ==============================================================================
def build_race_ff_dataset(
    merged: pd.DataFrame,
    images_dir: Path,
    output_dir: Path,
    target_per_class: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    # Keep ONLY images where ALL faces belong to the 4 target FairFace classes
    all_in_top4 = merged.groupby("image_name")["race"].transform(lambda s: s.isin(RACE4_SET).all())
    clean = merged[all_in_top4].copy()

    # Precompute image-level stats
    img_info: dict[str, dict] = {}
    for img_name, g in clean.groupby("image_name", sort=False):
        r_counts = {r: 0 for r in RACE4_NAMES}
        rg_counts = {(r, gn): 0 for r in RACE4_NAMES for gn in GENDER_NAMES}
        for row in g.itertuples(index=False):
            r_counts[row.race] += 1
            rg_counts[(row.race, row.gender)] += 1
        lh_g = g[g["race"] == "latino hispanic"]
        bf_g = g[(g["race"] == "black") & (g["gender"] == "Female")]
        img_info[str(img_name)] = {
            "n_faces": len(g),
            "r_counts": r_counts,
            "rg_counts": rg_counts,
            "all_race_agree": bool(g["race_agree"].all()),
            "race_agree_frac": float(g["race_agree"].mean()),
            "lh_agree_count": int(lh_g["race_agree"].sum()) if len(lh_g) else 0,
            "lh_mean_conf": float(lh_g["race_conf"].mean()) if len(lh_g) else 0.0,
            "lh_min_conf": float(lh_g["race_conf"].min()) if len(lh_g) else 0.0,
            "mean_conf": float(g["race_conf"].mean()),
            "min_conf": float(g["race_conf"].min()),
            "bf_agree_count": int(bf_g["race_agree"].sum()) if len(bf_g) else 0,
            "bf_count": len(bf_g),
            "bf_mean_conf": float(bf_g["race_conf"].mean()) if len(bf_g) else 0.0,
        }

    rng = np.random.default_rng(seed)
    tie = {img: float(rng.random()) for img in sorted(img_info.keys())}

    max_lh = int((clean["race"] == "latino hispanic").sum())
    target = min(target_per_class, max_lh)

    selected: list[str] = []
    selected_set: set[str] = set()
    cur_r = {r: 0 for r in RACE4_NAMES}
    cur_rg = {(r, gn): 0 for r in RACE4_NAMES for gn in GENDER_NAMES}

    def can_add(img: str) -> bool:
        if img in selected_set:
            return False
        rc = img_info[img]["r_counts"]
        return all(cur_r[r] + rc[r] <= target for r in RACE4_NAMES)

    def add_img(img: str) -> None:
        selected.append(img)
        selected_set.add(img)
        for r in RACE4_NAMES:
            cur_r[r] += img_info[img]["r_counts"][r]
            for gn in GENDER_NAMES:
                cur_rg[(r, gn)] += img_info[img]["rg_counts"][(r, gn)]

    # Stage 1: Select latino hispanic images — agreed faces FIRST, then highest FF confidence
    lh_imgs = [img for img, m in img_info.items() if m["r_counts"]["latino hispanic"] > 0]
    lh_imgs.sort(
        key=lambda img: (
            1 if img_info[img]["lh_agree_count"] > 0 else 0,
            1 if img_info[img]["all_race_agree"] else 0,
            round(img_info[img]["lh_mean_conf"], 4),
            round(img_info[img]["race_agree_frac"], 4),
            round(img_info[img]["mean_conf"], 4),
            -img_info[img]["n_faces"],
            tie[img],
        ),
        reverse=True,
    )
    for img in lh_imgs:
        if cur_r["latino hispanic"] >= target:
            break
        if can_add(img):
            add_img(img)

    target = cur_r["latino hispanic"]
    half = target / 2.0

    # Stage 2: Remaining pool (no latino hispanic) — prioritize ALL-race-agreed images first
    rem_pool = [
        img
        for img, m in img_info.items()
        if img not in selected_set and m["r_counts"]["latino hispanic"] == 0
    ]

    # First preserve ALL all-face-race-agreed black Female images, then high-conf black Female
    # images where the black Female face agrees with DeepFace (to boost black Female balance)
    bf_agreed = [img for img in rem_pool if img_info[img]["all_race_agree"] and img_info[img]["bf_count"] > 0]
    bf_agreed.sort(
        key=lambda img: (
            img_info[img]["bf_count"],
            round(img_info[img]["bf_mean_conf"], 4),
            round(img_info[img]["mean_conf"], 4),
            tie[img],
        ),
        reverse=True,
    )
    for img in bf_agreed:
        if can_add(img):
            add_img(img)

    # Also take high-confidence black Female images (race_agree on black Female, all faces conf >= 0.55)
    bf_extra = [
        img
        for img in rem_pool
        if img not in selected_set
        and img_info[img]["bf_agree_count"] > 0
        and img_info[img]["min_conf"] >= 0.55
    ]
    bf_extra.sort(
        key=lambda img: (
            img_info[img]["bf_agree_count"],
            round(img_info[img]["race_agree_frac"], 4),
            round(img_info[img]["bf_mean_conf"], 4),
            tie[img],
        ),
        reverse=True,
    )
    for img in bf_extra:
        if can_add(img):
            add_img(img)

    # Stage 3: Fill black -> asian -> white to exact `target`, prioritizing ALL-race-agreed images,
    # Male/Female balance within each race, and highest FairFace confidence
    def score_race_cand(img: str, focus_race: str) -> tuple:
        m = img_info[img]
        rc = m["r_counts"]
        rgc = m["rg_counts"]
        if rc[focus_race] == 0:
            return (-1e9,)

        balance_gain = 0.0
        for r in ("black", "asian", "white"):
            if rc[r] == 0:
                continue
            fb = cur_rg[(r, "Female")]
            mb = cur_rg[(r, "Male")]
            fa = fb + rgc[(r, "Female")]
            ma = mb + rgc[(r, "Male")]
            if r == "black":
                balance_gain += 5.0 * rgc[(r, "Female")]
                # If black Female already exhausted in agreed pool, neutral for Male
            else:
                over_b = max(0.0, fb - half) + max(0.0, mb - half)
                over_a = max(0.0, fa - half) + max(0.0, ma - half)
                want_f = 1.0 if fb < mb else (0.5 if fb == mb else 0.0)
                want_m = 1.0 if mb < fb else (0.5 if fb == mb else 0.0)
                balance_gain += (
                    want_f * rgc[(r, "Female")]
                    + want_m * rgc[(r, "Male")]
                    - 3.0 * (over_a - over_b)
                )

        # Tier: all faces in image agree on race (1) > partial agree (0)
        all_ag = 1 if m["all_race_agree"] else 0
        pure_focus = 1 if m["n_faces"] == rc[focus_race] else 0
        return (
            all_ag,
            round(m["race_agree_frac"], 4),
            round(balance_gain, 4),
            pure_focus,
            round(m["mean_conf"], 4),
            tie[img],
        )

    for focus_race in ("black", "asian", "white"):
        while cur_r[focus_race] < target:
            cands = [
                img
                for img in rem_pool
                if img not in selected_set
                and img_info[img]["r_counts"][focus_race] > 0
                and can_add(img)
            ]
            if not cands:
                break
            best_img = max(cands, key=lambda img: score_race_cand(img, focus_race))
            add_img(best_img)

    for r in RACE4_NAMES:
        if cur_r[r] != target:
            raise RuntimeError(f"Race '{r}' reached {cur_r[r]} != {target}")

    sel_df = clean[clean["image_name"].isin(selected)].copy()
    sel_df["class_id"] = sel_df["race"].map(RACE4_TO_ID)

    img_split = split_images_multistratified(
        selected_df=sel_df,
        primary_col="race",
        primary_vals=RACE4_NAMES,
        secondary_col="gender",
        secondary_vals=GENDER_NAMES,
        seed=seed,
    )
    sel_df["split"] = sel_df["image_name"].map(img_split)

    write_yolo_dataset(
        selected_df=sel_df,
        class_names=RACE4_NAMES,
        images_dir=images_dir,
        output_dir=output_dir,
        meta_csv_name="selected_faces_race_ff.csv",
    )
    return sel_df


# ==============================================================================
# Dataset 2: yolo_dataset_gender_ff (2 classes: 0=Male, 1=Female)
# ==============================================================================
def build_gender_ff_dataset(
    merged: pd.DataFrame,
    images_dir: Path,
    output_dir: Path,
    target_per_gender: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    # Keep images where ALL faces agree on gender between FairFace and DeepFace
    all_g_agree = merged.groupby("image_name")["gender_agree"].transform("all")
    pool = merged[all_g_agree].copy()

    img_info: dict[str, dict] = {}
    for img_name, g in pool.groupby("image_name", sort=False):
        g_counts = {gn: 0 for gn in GENDER_NAMES}
        gr_counts = {(gn, r): 0 for gn in GENDER_NAMES for r in ALL6_RACES}
        for row in g.itertuples(index=False):
            g_counts[row.gender] += 1
            gr_counts[(row.gender, row.race)] += 1
        img_info[str(img_name)] = {
            "n_faces": len(g),
            "g_counts": g_counts,
            "gr_counts": gr_counts,
            "mean_g_conf": float(g["gender_conf"].mean()),
            "min_g_conf": float(g["gender_conf"].min()),
            "all_race_agree": bool(g["race_agree"].all()),
        }

    # Compute water-fill race targets per gender (max-min balanced across 6 races)
    race_target: dict[tuple[str, str], int] = {}
    for gn in GENDER_NAMES:
        avail_r = pool[pool["gender"] == gn]["race"].value_counts().to_dict()
        avail_r = {r: int(avail_r.get(r, 0)) for r in ALL6_RACES}
        quotas = {r: 0 for r in ALL6_RACES}
        rem = target_per_gender
        while rem > 0:
            elig = [r for r in ALL6_RACES if quotas[r] < avail_r[r]]
            if not elig:
                break
            share = max(1, rem // len(elig))
            for r in elig:
                if rem == 0:
                    break
                add = min(share, avail_r[r] - quotas[r], rem)
                quotas[r] += add
                rem -= add
        for r in ALL6_RACES:
            race_target[(gn, r)] = quotas[r]

    rng = np.random.default_rng(seed)
    tie = {img: float(rng.random()) for img in sorted(img_info.keys())}

    selected: list[str] = []
    selected_set: set[str] = set()
    cur_g = {gn: 0 for gn in GENDER_NAMES}
    cur_gr = {(gn, r): 0 for gn in GENDER_NAMES for r in ALL6_RACES}

    def can_add(img: str) -> bool:
        if img in selected_set:
            return False
        gc = img_info[img]["g_counts"]
        return all(cur_g[gn] + gc[gn] <= target_per_gender for gn in GENDER_NAMES)

    def add_img(img: str) -> None:
        selected.append(img)
        selected_set.add(img)
        for gn in GENDER_NAMES:
            cur_g[gn] += img_info[img]["g_counts"][gn]
            for r in ALL6_RACES:
                cur_gr[(gn, r)] += img_info[img]["gr_counts"][(gn, r)]

    all_imgs = list(img_info.keys())

    def score_gender_cand(img: str, focus_g: str) -> tuple:
        m = img_info[img]
        gc = m["g_counts"]
        grc = m["gr_counts"]
        if gc[focus_g] == 0:
            return (-1e9,)

        # Reward filling underrepresented (gender, race) quotas without overshooting
        gain = 0.0
        for gn in GENDER_NAMES:
            for r in ALL6_RACES:
                c = grc[(gn, r)]
                if c == 0:
                    continue
                need = race_target[(gn, r)] - cur_gr[(gn, r)]
                if need > 0:
                    gain += 3.0 * min(c, need) - 1.5 * max(0, c - need)
                else:
                    gain -= 1.5 * c

        # Bonus for rare Female races (black, indian, middle eastern) to keep diverse representation
        rare_bonus = (
            grc[("Female", "indian")]
            + grc[("Female", "middle eastern")]
            + grc[("Female", "black")]
        )
        return (
            round(gain, 4),
            rare_bonus,
            1 if m["all_race_agree"] else 0,
            round(m["mean_g_conf"], 4),
            tie[img],
        )

    # Fill Female first (scarcer across minority races), then Male
    for focus_g in ("Female", "Male"):
        while cur_g[focus_g] < target_per_gender:
            cands = [
                img
                for img in all_imgs
                if img not in selected_set
                and img_info[img]["g_counts"][focus_g] > 0
                and can_add(img)
            ]
            if not cands:
                break
            best_img = max(cands, key=lambda img: score_gender_cand(img, focus_g))
            add_img(best_img)

    for gn in GENDER_NAMES:
        if cur_g[gn] != target_per_gender:
            raise RuntimeError(f"Gender '{gn}' reached {cur_g[gn]} != {target_per_gender}")

    sel_df = pool[pool["image_name"].isin(selected)].copy()
    sel_df["class_id"] = sel_df["gender"].map(GENDER_TO_ID)

    img_split = split_images_multistratified(
        selected_df=sel_df,
        primary_col="gender",
        primary_vals=GENDER_NAMES,
        secondary_col="race",
        secondary_vals=ALL6_RACES,
        seed=seed + 100,
    )
    sel_df["split"] = sel_df["image_name"].map(img_split)

    write_yolo_dataset(
        selected_df=sel_df,
        class_names=GENDER_NAMES,
        images_dir=images_dir,
        output_dir=output_dir,
        meta_csv_name="selected_faces_gender_ff.csv",
    )
    return sel_df


def print_dataset_report(title: str, df: pd.DataFrame, primary_col: str, primary_vals: list[str], secondary_col: str, secondary_vals: list[str], agree_col: str) -> None:
    split_order = ["train", "val", "test"]
    n_imgs = df["image_name"].nunique()
    fpi = df.groupby("image_name")["face_id"].count()
    print(f"\n============================================================")
    print(f"{title}")
    print(f"============================================================")
    print(
        f"Total: {len(df)} faces across {n_imgs} images "
        f"({int((fpi == 1).sum())} single-face, {int((fpi > 1).sum())} multi-face)"
    )
    print(f"Dual-model agreement ({agree_col}): {int(df[agree_col].sum())}/{len(df)} ({100.0 * df[agree_col].mean():.1f}%)")
    for p in primary_vals:
        sub = df[df[primary_col] == p]
        conf_col = "race_conf" if primary_col == "race" else "gender_conf"
        print(
            f"  {p:16s}: n={len(sub):3d} | agreed={int(sub[agree_col].sum()):3d} "
            f"({100.0 * sub[agree_col].mean():5.1f}%) | "
            f"FF conf min={sub[conf_col].min():.3f}, med={sub[conf_col].median():.3f}, mean={sub[conf_col].mean():.3f}"
        )

    print(f"\n--- Face Counts: Split x {primary_col.title()} ---")
    ct_sp = pd.crosstab(df["split"], df[primary_col], margins=True)
    ct_sp = ct_sp.reindex(split_order + ["All"])[primary_vals + ["All"]]
    print(ct_sp.to_string())

    print("\n--- Image Counts by Split ---")
    img_sp = df.groupby("split")["image_name"].nunique().reindex(split_order)
    for sp in split_order:
        print(f"  {sp:5s}: {int(img_sp[sp]):3d} images ({100.0 * img_sp[sp] / n_imgs:.1f}%)")

    print(f"\n--- Face Counts: {primary_col.title()} x {secondary_col.title()} ---")
    ct_ps = pd.crosstab(df[primary_col], df[secondary_col], margins=True)
    cols_present = [c for c in secondary_vals if c in ct_ps.columns]
    ct_ps = ct_ps.reindex(primary_vals + ["All"])[cols_present + ["All"]]
    print(ct_ps.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FairFace cross-checked race & gender YOLOv8 datasets and zip archives."
    )
    parser.add_argument("--fairface-csv", type=Path, default=PROJECT_DIR / "predictions_fairface.csv")
    parser.add_argument("--deepface-csv", type=Path, default=PROJECT_DIR / "predictions.csv")
    parser.add_argument("--images-dir", type=Path, default=PROJECT_DIR / "raw" / "images")
    parser.add_argument("--race-dir", type=Path, default=PROJECT_DIR / "yolo_dataset_race_ff")
    parser.add_argument("--gender-dir", type=Path, default=PROJECT_DIR / "yolo_dataset_gender_ff")
    parser.add_argument("--race-per-class", type=int, default=200)
    parser.add_argument("--gender-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df_ff = ensure_aligned_race(pd.read_csv(args.fairface_csv))
    df_df = pd.read_csv(args.deepface_csv)

    merged = df_ff.merge(
        df_df[["face_id", "gender", "gender_conf", "race", "race_conf"]],
        on="face_id",
        suffixes=("", "_df"),
        how="inner",
    )
    merged["race_agree"] = merged["race"] == merged["race_df"]
    merged["gender_agree"] = merged["gender"] == merged["gender_df"]

    # 1. Build yolo_dataset_race_ff
    race_df = build_race_ff_dataset(
        merged=merged,
        images_dir=args.images_dir,
        output_dir=args.race_dir,
        target_per_class=args.race_per_class,
        seed=args.seed,
    )
    print_dataset_report(
        title="DATASET 1: yolo_dataset_race_ff (4 Race Classes)",
        df=race_df,
        primary_col="race",
        primary_vals=RACE4_NAMES,
        secondary_col="gender",
        secondary_vals=GENDER_NAMES,
        agree_col="race_agree",
    )

    # 2. Build yolo_dataset_gender_ff
    gender_df = build_gender_ff_dataset(
        merged=merged,
        images_dir=args.images_dir,
        output_dir=args.gender_dir,
        target_per_gender=args.gender_per_class,
        seed=args.seed,
    )
    print_dataset_report(
        title="DATASET 2: yolo_dataset_gender_ff (2 Gender Classes)",
        df=gender_df,
        primary_col="gender",
        primary_vals=GENDER_NAMES,
        secondary_col="race",
        secondary_vals=ALL6_RACES,
        agree_col="gender_agree",
    )

    # 3. Compress both datasets into zip archives in project root
    race_zip = PROJECT_DIR / "yolo_dataset_race_ff.zip"
    gender_zip = PROJECT_DIR / "yolo_dataset_gender_ff.zip"
    print(f"\nCompressing {args.race_dir} -> {race_zip} ...")
    zip_directory(args.race_dir, race_zip)
    print(f"Compressing {args.gender_dir} -> {gender_zip} ...")
    zip_directory(args.gender_dir, gender_zip)
    print(
        f"Done! Zip sizes: "
        f"{race_zip.name}={race_zip.stat().st_size / (1024 * 1024):.1f} MB | "
        f"{gender_zip.name}={gender_zip.stat().st_size / (1024 * 1024):.1f} MB"
    )


if __name__ == "__main__":
    main()
