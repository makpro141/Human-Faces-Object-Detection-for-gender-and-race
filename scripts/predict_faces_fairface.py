"""
Predict race, gender, and age for all faces in faces.csv / images/ using the
official FairFace pretrained ResNet34 model (res34_fair_align_multi_7_20190809.pt),
saving results to predictions_fairface.csv (never overwriting predictions.csv),
and compare agreement rates against DeepFace predictions.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "models" / "fairface" / "res34_fair_align_multi_7_20190809.pt"
FAIRFACE_GDRIVE_ID = "11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB"

FF7_RACES = [
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
]
FF_GENDERS = ["Male", "Female"]
FF_AGES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

# DeepFace-aligned 6-race labels
DF6_RACES = [
    "asian",
    "indian",
    "black",
    "white",
    "middle eastern",
    "latino hispanic",
]

FF7_TO_DF6 = {
    "White": "white",
    "Black": "black",
    "Latino_Hispanic": "latino hispanic",
    "East Asian": "asian",
    "Southeast Asian": "asian",
    "Indian": "indian",
    "Middle Eastern": "middle eastern",
}


def ensure_weights(weights_path: Path) -> Path:
    if weights_path.exists() and weights_path.stat().st_size > 50_000_000:
        return weights_path
    import gdown

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading FairFace ResNet34 weights to {weights_path} ...")
    gdown.download(id=FAIRFACE_GDRIVE_ID, output=str(weights_path), quiet=False)
    if not weights_path.exists():
        raise FileNotFoundError(f"Failed to download FairFace weights to {weights_path}")
    return weights_path


def build_fairface_model(weights_path: Path, device: torch.device) -> nn.Module:
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 18)
    state_dict = torch.load(str(weights_path), map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def crop_with_padding(
    img_rgb: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    padding: float = 0.0,
) -> np.ndarray | None:
    """
    Crop face bounding box with optional relative padding (default 0.0 because
    faces.csv boxes already include full-head margin), clamped to image bounds.
    """
    h, w = img_rgb.shape[:2]
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0 or bh <= 0:
        return None

    px = bw * padding
    py = bh * padding
    cx0 = max(0, int(round(x0 - px)))
    cy0 = max(0, int(round(y0 - py)))
    cx1 = min(w, int(round(x1 + px)))
    cy1 = min(h, int(round(y1 + py)))

    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return img_rgb[cy0:cy1, cx0:cx1]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def run_fairface_predictions(
    raw_dir: Path,
    output_csv: Path,
    weights_path: Path = DEFAULT_WEIGHTS,
    batch_size: int = 64,
    padding: float = 0.0,
    limit: int | None = None,
) -> pd.DataFrame:
    if output_csv.resolve().name.lower() == "predictions.csv":
        raise ValueError("Refusing to overwrite predictions.csv! Use predictions_fairface.csv.")

    csv_path = raw_dir / "faces.csv"
    images_dir = raw_dir / "images"
    if not csv_path.exists() or not images_dir.exists():
        raise FileNotFoundError(f"Expected faces.csv and images/ inside {raw_dir}")

    weights_path = ensure_weights(weights_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading FairFace ResNet34 on {device} from {weights_path} (padding={padding}) ...")
    model = build_fairface_model(weights_path, device)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    df = pd.read_csv(csv_path)
    df["face_id"] = np.arange(len(df))
    if limit is not None:
        df = df.head(limit).copy()

    print(f"Loaded {len(df)} face annotations across {df['image_name'].nunique()} unique images.")

    records: list[dict] = []
    batch_tensors: list[torch.Tensor] = []
    batch_meta: list[dict] = []
    skipped = 0
    t_start = time.time()

    @torch.no_grad()
    def flush_batch() -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device)
        logits = model(x).cpu().numpy()

        race7_probs = softmax_np(logits[:, 0:7])
        gender_probs = softmax_np(logits[:, 7:9])
        age_probs = softmax_np(logits[:, 9:18])

        for meta, rp7, gp, ap in zip(batch_meta, race7_probs, gender_probs, age_probs):
            ff7_idx = int(np.argmax(rp7))
            ff7_label = FF7_RACES[ff7_idx]
            ff7_conf = float(rp7[ff7_idx])

            # Merge East Asian + Southeast Asian into DeepFace-aligned 'asian'
            df6_probs = {
                "white": float(rp7[0]),
                "black": float(rp7[1]),
                "latino hispanic": float(rp7[2]),
                "asian": float(rp7[3] + rp7[4]),
                "indian": float(rp7[5]),
                "middle eastern": float(rp7[6]),
            }
            dom_race6 = max(DF6_RACES, key=lambda r: df6_probs[r])
            dom_race6_conf = df6_probs[dom_race6]

            g_idx = int(np.argmax(gp))
            dom_gender = FF_GENDERS[g_idx]
            g_conf = float(gp[g_idx])

            a_idx = int(np.argmax(ap))
            dom_age = FF_AGES[a_idx]
            a_conf = float(ap[a_idx])

            rec = dict(meta)
            rec["gender"] = dom_gender
            rec["gender_conf"] = round(g_conf, 6)
            rec["prob_male"] = round(float(gp[0]), 6)
            rec["prob_female"] = round(float(gp[1]), 6)

            rec["race"] = dom_race6
            rec["race_conf"] = round(dom_race6_conf, 6)
            for r_lbl in DF6_RACES:
                rec["prob_race_" + r_lbl.replace(" ", "_")] = round(df6_probs[r_lbl], 6)

            rec["race_fairface7"] = ff7_label
            rec["race_fairface7_conf"] = round(ff7_conf, 6)
            for r7_idx, r7_lbl in enumerate(FF7_RACES):
                rec["prob_ff7_" + r7_lbl.lower().replace(" ", "_")] = round(float(rp7[r7_idx]), 6)

            rec["age_group"] = dom_age
            rec["age_conf"] = round(a_conf, 6)
            records.append(rec)

        batch_tensors.clear()
        batch_meta.clear()

    grouped = df.groupby("image_name", sort=False)
    for image_name, group in tqdm(
        grouped, total=df["image_name"].nunique(), desc="FairFace ResNet34"
    ):
        img_bgr = cv2.imread(str(images_dir / str(image_name)))
        if img_bgr is None:
            skipped += len(group)
            continue
        actual_h, actual_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for row in group.itertuples(index=False):
            x0 = max(0, min(actual_w, int(round(row.x0))))
            y0 = max(0, min(actual_h, int(round(row.y0))))
            x1 = max(0, min(actual_w, int(round(row.x1))))
            y1 = max(0, min(actual_h, int(round(row.y1))))

            crop_rgb = crop_with_padding(img_rgb, x0, y0, x1, y1, padding=padding)
            if crop_rgb is None:
                skipped += 1
                continue

            pil_img = Image.fromarray(crop_rgb)
            batch_tensors.append(transform(pil_img))
            batch_meta.append(
                {
                    "face_id": int(row.face_id),
                    "image_name": str(image_name),
                    "csv_width": int(row.width),
                    "csv_height": int(row.height),
                    "img_width": actual_w,
                    "img_height": actual_h,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                }
            )
            if len(batch_tensors) >= batch_size:
                flush_batch()

    flush_batch()
    elapsed = time.time() - t_start

    out_df = pd.DataFrame(records).sort_values("face_id").reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    print(
        f"\nDone in {elapsed:.1f}s ({len(out_df) / max(elapsed, 1e-6):.1f} faces/sec). "
        f"Predicted: {len(out_df)} | Skipped: {skipped}"
    )
    print(f"Saved FairFace predictions to: {output_csv}")

    print("\n--- FairFace Gender Distribution ---")
    print(out_df["gender"].value_counts().to_string())
    print("\n--- FairFace Race (6-class aligned) Distribution ---")
    print(out_df["race"].value_counts().to_string())
    print("\n--- FairFace Race (native 7-class) Distribution ---")
    print(out_df["race_fairface7"].value_counts().to_string())
    print("\n--- FairFace Race (6-class) x Gender ---")
    print(pd.crosstab(out_df["race"], out_df["gender"], margins=True).to_string())

    return out_df


def compare_with_deepface(fairface_csv: Path, deepface_csv: Path) -> None:
    ff = pd.read_csv(fairface_csv)
    df = pd.read_csv(deepface_csv)
    merged = df.merge(ff, on="face_id", suffixes=("_df", "_ff"), how="inner")
    n = len(merged)

    print(f"\n============================================================")
    print(f"AGREEMENT REPORT: DeepFace (predictions.csv) vs FairFace ResNet34 ({n} faces)")
    print(f"============================================================")

    # 1. Gender agreement
    g_agree = (merged["gender_df"] == merged["gender_ff"]).mean()
    print(f"\nOverall Gender Agreement: {100.0 * g_agree:.2f}% ({(merged['gender_df'] == merged['gender_ff']).sum()}/{n})")
    print("\nPer-Class Gender Agreement:")
    print(f"{'Class':10s} | {'DF Count':>8s} | {'FF Count':>8s} | {'Both Agree':>10s} | {'Agree|DF':>9s} | {'Agree|FF':>9s} | {'Jaccard':>8s}")
    print("-" * 78)
    for g in ["Male", "Female"]:
        df_mask = merged["gender_df"] == g
        ff_mask = merged["gender_ff"] == g
        both = int((df_mask & ff_mask).sum())
        n_df = int(df_mask.sum())
        n_ff = int(ff_mask.sum())
        union = int((df_mask | ff_mask).sum())
        a_df = 100.0 * both / n_df if n_df else 0.0
        a_ff = 100.0 * both / n_ff if n_ff else 0.0
        jacc = 100.0 * both / union if union else 0.0
        print(f"{g:10s} | {n_df:8d} | {n_ff:8d} | {both:10d} | {a_df:8.2f}% | {a_ff:8.2f}% | {jacc:7.2f}%")

    print("\nGender Confusion Matrix (rows=DeepFace, cols=FairFace):")
    print(pd.crosstab(merged["gender_df"], merged["gender_ff"], margins=True).to_string())

    # 2. Race agreement (6-class aligned)
    r_agree = (merged["race_df"] == merged["race_ff"]).mean()
    print(f"\nOverall Race Agreement (6-class): {100.0 * r_agree:.2f}% ({(merged['race_df'] == merged['race_ff']).sum()}/{n})")
    print("\nPer-Class Race Agreement:")
    print(f"{'Class':16s} | {'DF Count':>8s} | {'FF Count':>8s} | {'Both Agree':>10s} | {'Agree|DF':>9s} | {'Agree|FF':>9s} | {'Jaccard':>8s}")
    print("-" * 84)
    for r in ["white", "asian", "black", "latino hispanic", "middle eastern", "indian"]:
        df_mask = merged["race_df"] == r
        ff_mask = merged["race_ff"] == r
        both = int((df_mask & ff_mask).sum())
        n_df = int(df_mask.sum())
        n_ff = int(ff_mask.sum())
        union = int((df_mask | ff_mask).sum())
        a_df = 100.0 * both / n_df if n_df else 0.0
        a_ff = 100.0 * both / n_ff if n_ff else 0.0
        jacc = 100.0 * both / union if union else 0.0
        print(f"{r:16s} | {n_df:8d} | {n_ff:8d} | {both:10d} | {a_df:8.2f}% | {a_ff:8.2f}% | {jacc:7.2f}%")

    print("\nRace Confusion Matrix (rows=DeepFace, cols=FairFace):")
    order = ["white", "asian", "black", "latino hispanic", "middle eastern", "indian"]
    cm = pd.crosstab(merged["race_df"], merged["race_ff"], margins=True)
    cm = cm.reindex(order + ["All"])[order + ["All"]]
    print(cm.to_string())

    # 3. Joint Race + Gender agreement
    both_agree = (merged["race_df"] == merged["race_ff"]) & (merged["gender_df"] == merged["gender_ff"])
    print(f"\nJoint (Race AND Gender) Agreement: {100.0 * both_agree.mean():.2f}% ({int(both_agree.sum())}/{n})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict gender and race using FairFace ResNet34 and compare with DeepFace."
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_DIR / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "predictions_fairface.csv")
    parser.add_argument("--deepface-csv", type=Path, default=PROJECT_DIR / "predictions.csv")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--padding", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()

    if not args.compare_only:
        run_fairface_predictions(
            raw_dir=args.raw_dir,
            output_csv=args.output,
            weights_path=args.weights,
            batch_size=args.batch_size,
            padding=args.padding,
            limit=args.limit,
        )

    if args.deepface_csv.exists():
        compare_with_deepface(args.output, args.deepface_csv)


if __name__ == "__main__":
    main()
