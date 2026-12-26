"""
Human Face Gender & Race Object Detection Dashboard
===================================================
A Streamlit deployment application powered by dual Ultralytics RT-DETR-L models
trained on FairFace-derived datasets:
  - Gender model: 2 classes (Male, Female)
  - Race model:   4 classes (white, asian, black, latino hispanic)

Key design principles for students learning CV deployment:
  1. Never train or silently download generic weights inside the web app.
  2. Read and validate class mappings directly from each checkpoint's `model.names`.
  3. Match the confirmed training/evaluation inference setup (RGB input, imgsz=640,
     end-to-end RT-DETR outputs with no extra NMS assumptions).
  4. Fuse dual-model boxes via greedy IoU matching (preferring the higher-mAP50-95
     Gender RT-DETR-L box when matched, while preserving unmatched detections).
  5. Separate live inference estimates from held-out test-set benchmark metrics.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

try:
    from ultralytics import RTDETR
except ImportError:  # Handled gracefully in the UI if Ultralytics is not installed
    RTDETR = None  # type: ignore[assignment]


# ==============================================================================
# 1. CONFIGURATION CONSTANTS & PATH CANDIDATES
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent

# Fixed inference image size confirmed during training and held-out evaluation.
FIXED_IMGSZ = 640

# Expected class sets validated directly against `model.names` after checkpoint load.
EXPECTED_GENDER_CLASSES = {"male", "female"}
EXPECTED_RACE_CLASSES = {"white", "asian", "black", "latino hispanic"}

# Ordered search paths: relative deployment paths first, Colab fallbacks second.
GENDER_MODEL_CANDIDATES: Tuple[str, ...] = (
    str(APP_DIR / "models" / "gender_best.pt"),
    "/content/runs/detect/ff_gender_rtdetrl/weights/best.pt",
    "/content/models/gender_best.pt",
)
RACE_MODEL_CANDIDATES: Tuple[str, ...] = (
    str(APP_DIR / "models" / "race_best.pt"),
    "/content/runs/detect/ff_race_rtdetrl/weights/best.pt",
    "/content/models/race_best.pt",
)
GENDER_BENCHMARK_CANDIDATES: Tuple[str, ...] = (
    str(APP_DIR / "results" / "gender" / "model_comparison_gender.csv"),
    "/content/model_comparison_gender.csv",
    "/content/results/gender/model_comparison_gender.csv",
)
RACE_BENCHMARK_CANDIDATES: Tuple[str, ...] = (
    str(APP_DIR / "results" / "race" / "model_comparison_race.csv"),
    "/content/model_comparison_race.csv",
    "/content/results/race/model_comparison_race.csv",
)

# Colour palette (RGB tuples for OpenCV drawing on RGB NumPy arrays)
COLOR_MATCHED = (13, 148, 136)      # Teal: matched Gender + Race
COLOR_GENDER_ONLY = (29, 78, 216)   # Deep Royal Blue: Gender only
COLOR_RACE_ONLY = (217, 119, 6)     # Warm Amber: Race only
COLOR_TEXT_LIGHT = (255, 255, 255)

DISCLAIMER_TEXT = (
    "This dashboard is developed for teaching and learning. Predictions are visual "
    "estimates from machine-learning object-detection models trained on "
    "FairFace-derived datasets. Demographic attributes such as gender and race "
    "cannot be definitively determined from appearance alone, and these outputs must "
    "not be used for identity verification, profiling, surveillance, or high-stakes "
    "decision-making."
)


# ==============================================================================
# 2. DATA STRUCTURES
# ==============================================================================
@dataclass
class ModelBundle:
    """Holds a loaded RT-DETR-L model and its checkpoint validation status."""

    task_name: str
    architecture: str = "RT-DETR-L"
    model: Any = None
    loaded_path: Optional[Path] = None
    class_names: Dict[int, str] = field(default_factory=dict)
    is_available: bool = False
    error_message: Optional[str] = None


@dataclass
class BenchmarkBundle:
    """Holds a loaded benchmark CSV DataFrame and column-validation status."""

    task_name: str
    df: Optional[pd.DataFrame] = None
    loaded_path: Optional[Path] = None
    is_available: bool = False
    missing_columns: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


@dataclass
class RawDetection:
    """Single bounding-box prediction directly from one RT-DETR-L checkpoint."""

    box: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel coordinates
    class_id: int
    label: str
    confidence: float


@dataclass
class FusedFaceDetection:
    """Final face record after optional greedy IoU fusion of Gender & Race boxes."""

    face_index: int
    box: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel coordinates
    gender_label: Optional[str]
    gender_conf: Optional[float]
    race_label: Optional[str]
    race_conf: Optional[float]
    match_status: str  # "Matched", "Gender Only", or "Race Only"
    match_iou: Optional[float] = None


# ==============================================================================
# 3. PAGE CONFIG & RESTRAINED CUSTOM CSS (DEEP NAVY / TEAL / WHITE THEME)
# ==============================================================================
def configure_page() -> None:
    """Configure Streamlit wide layout and inject clean, responsive theme CSS."""
    st.set_page_config(
        page_title="Human Face Gender & Race Detection",
        page_icon="👤",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        /* Main container spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        /* Header hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F2537 0%, #163A54 60%, #0D9488 100%);
            color: #FFFFFF;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 37, 55, 0.14);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.01em;
        }
        .hero-banner .hero-subtitle {
            margin: 0 0 0.65rem 0;
            font-size: 1.05rem;
            font-weight: 500;
            color: #CCFBF1;
        }
        .hero-banner .hero-instruction {
            margin: 0;
            font-size: 0.92rem;
            color: #E2E8F0;
        }

        /* Rounded summary metric cards */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0D9488;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 37, 55, 0.05);
            height: 100%;
        }
        .metric-card.navy-accent {
            border-top-color: #0F2537;
        }
        .metric-label {
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 0.3rem;
        }
        .metric-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F2537;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        /* Section headings */
        .section-heading {
            color: #0F2537;
            font-size: 1.2rem;
            font-weight: 700;
            border-left: 4px solid #0D9488;
            padding-left: 0.65rem;
            margin: 1.2rem 0 0.75rem 0;
        }

        /* Status pills for legend */
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin: 0.4rem 0 0.85rem 0;
        }
        .legend-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            color: #0F2537;
        }
        .legend-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Disclaimer and footer cards */
        .disclaimer-box {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            border-left: 4px solid #0D9488;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            color: #134E4A;
            font-size: 0.9rem;
            margin-top: 1.5rem;
        }
        .footer-box {
            margin-top: 1.5rem;
            padding: 1rem 1.25rem;
            border-top: 2px solid #E2E8F0;
            text-align: center;
            color: #334155;
            font-size: 0.9rem;
            line-height: 1.6;
        }
        .footer-box strong {
            color: #0F2537;
        }

        /* Primary form submit button styling */
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #0D9488;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.4rem;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #0F766E;
            color: #FFFFFF;
        }

        /* Sidebar typography contrast */
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 4. FILE RESOLUTION, MODEL LOADING & CLASS VALIDATION
# ==============================================================================
def resolve_existing_file(candidates: Sequence[str]) -> Optional[Path]:
    """Return the first existing file from ordered deployment/Colab candidates."""
    for raw_candidate in candidates:
        candidate = Path(raw_candidate)
        try:
            if candidate.exists() and candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def extract_model_names(raw_names: Any) -> Dict[int, str]:
    """Normalize Ultralytics `model.names` (dict or list) into `{int: str}`."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


@st.cache_resource(show_spinner=False)
def load_rtdetr_model(
    task_name: str,
    candidates: Tuple[str, ...],
    expected_classes: frozenset[str],
) -> ModelBundle:
    """
    Load a trained RT-DETR-L checkpoint without falling back to generic downloads,
    then verify that `model.names` matches the expected task classes.
    """
    if RTDETR is None:
        return ModelBundle(
            task_name=task_name,
            is_available=False,
            error_message=(
                "The `ultralytics` package is not installed in this environment. "
                "Install dependencies from `requirements.txt` first."
            ),
        )

    # IMPORTANT: Confirm the local weight file exists BEFORE instantiating RTDETR().
    # Calling RTDETR("rtdetr-l.pt") or passing a non-existent standard filename could
    # trigger an unwanted download of generic COCO weights.
    weight_path = resolve_existing_file(candidates)
    if weight_path is None:
        searched = ", ".join(str(p) for p in candidates)
        return ModelBundle(
            task_name=task_name,
            is_available=False,
            error_message=(
                f"Missing trained {task_name} weights. No fallback weights were downloaded. "
                f"Searched: {searched}"
            ),
        )

    try:
        model = RTDETR(str(weight_path))
        class_names = extract_model_names(getattr(model, "names", None))
    except Exception as exc:  # noqa: BLE001
        return ModelBundle(
            task_name=task_name,
            loaded_path=weight_path,
            is_available=False,
            error_message=f"Failed to load {task_name} checkpoint `{weight_path}`: {exc}",
        )

    # Validate checkpoint class mapping against the expected task classes.
    actual_normalized = {label.strip().lower() for label in class_names.values()}
    if len(class_names) != len(expected_classes) or actual_normalized != set(expected_classes):
        return ModelBundle(
            task_name=task_name,
            loaded_path=weight_path,
            class_names=class_names,
            is_available=False,
            error_message=(
                f"Incompatible {task_name} model classes in `{weight_path.name}`. "
                f"Expected {sorted(expected_classes)}, but checkpoint `model.names` "
                f"contains {class_names}."
            ),
        )

    return ModelBundle(
        task_name=task_name,
        architecture="RT-DETR-L",
        model=model,
        loaded_path=weight_path,
        class_names=class_names,
        is_available=True,
        error_message=None,
    )


# ==============================================================================
# 5. BENCHMARK CSV LOADING & COLUMN RESOLUTION
# ==============================================================================
def _normalize_col_key(name: str) -> str:
    """Normalize a column header for resilient alias matching."""
    return (
        str(name)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
        .replace("(", "")
        .replace(")", "")
        .replace("@", "")
    )


def find_column(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    """Find the first matching column name in `df` from a list of known aliases."""
    normalized_map = {_normalize_col_key(col): col for col in df.columns}
    for alias in aliases:
        hit = normalized_map.get(_normalize_col_key(alias))
        if hit is not None:
            return hit
    return None


@st.cache_data(show_spinner=False)
def load_benchmark_csv(
    task_name: str,
    candidates: Tuple[str, ...],
    required_metric_aliases: Dict[str, Tuple[str, ...]],
) -> BenchmarkBundle:
    """Load a held-out test-set model comparison CSV and validate expected columns."""
    csv_path = resolve_existing_file(candidates)
    if csv_path is None:
        searched = ", ".join(str(p) for p in candidates)
        return BenchmarkBundle(
            task_name=task_name,
            is_available=False,
            error_message=(
                f"{task_name} benchmark CSV not provided. Searched: {searched}"
            ),
        )

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:  # noqa: BLE001
        return BenchmarkBundle(
            task_name=task_name,
            loaded_path=csv_path,
            is_available=False,
            error_message=f"Could not read `{csv_path}`: {exc}",
        )

    if df.empty:
        return BenchmarkBundle(
            task_name=task_name,
            loaded_path=csv_path,
            is_available=False,
            error_message=f"Benchmark CSV `{csv_path}` is empty.",
        )

    missing: List[str] = []
    for display_name, aliases in required_metric_aliases.items():
        if find_column(df, aliases) is None:
            missing.append(display_name)

    return BenchmarkBundle(
        task_name=task_name,
        df=df,
        loaded_path=csv_path,
        is_available=True,
        missing_columns=missing,
        error_message=None,
    )


# ==============================================================================
# 6. IMAGE DECODING, INFERENCE, AND GREEDY IoU BOX FUSION
# ==============================================================================
def decode_uploaded_image(file_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Safely decode uploaded or camera-captured image bytes into an RGB uint8 NumPy array.
    Applies EXIF orientation transposition so mobile portrait photos stay upright.
    """
    if not file_bytes:
        return None, "The supplied image file is empty."

    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        image_rgb = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
    except Exception as exc:  # noqa: BLE001
        return None, f"Unable to decode image file: {exc}"

    if image_rgb.ndim != 3 or image_rgb.shape[0] <= 0 or image_rgb.shape[1] <= 0 or image_rgb.shape[2] != 3:
        return None, f"Invalid decoded image shape: {image_rgb.shape}. Expected non-empty RGB image."

    return image_rgb, None


def run_single_rtdetr_inference(
    bundle: ModelBundle,
    image_rgb: np.ndarray,
    conf_threshold: float,
) -> Tuple[List[RawDetection], float]:
    """
    Run end-to-end RT-DETR-L inference at fixed imgsz=640.

    Note on channel order:
    Ultralytics treats a NumPy array passed directly to `.predict()` as OpenCV BGR,
    whereas a `PIL.Image` in RGB mode is preserved as RGB. Passing `Image.fromarray(image_rgb)`
    guarantees RGB input matching training/evaluation with zero Red-Blue channel swap.
    """
    pil_rgb = Image.fromarray(image_rgb, mode="RGB")
    t0 = time.perf_counter()
    results = bundle.model.predict(
        source=pil_rgb,
        imgsz=FIXED_IMGSZ,
        conf=float(conf_threshold),
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    detections: List[RawDetection] = []
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return detections, elapsed_ms

    boxes = results[0].boxes
    xyxy_arr = boxes.xyxy.cpu().numpy()
    conf_arr = boxes.conf.cpu().numpy()
    cls_arr = boxes.cls.cpu().numpy().astype(int)

    img_h, img_w = image_rgb.shape[:2]
    for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
        x1 = float(np.clip(coords[0], 0.0, float(img_w)))
        y1 = float(np.clip(coords[1], 0.0, float(img_h)))
        x2 = float(np.clip(coords[2], 0.0, float(img_w)))
        y2 = float(np.clip(coords[3], 0.0, float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue
        # Always look up the label dynamically from the validated checkpoint mapping.
        label = bundle.class_names.get(int(cls_id), f"class_{int(cls_id)}")
        detections.append(
            RawDetection(
                box=(x1, y1, x2, y2),
                class_id=int(cls_id),
                label=label,
                confidence=float(conf),
            )
        )

    return detections, elapsed_ms


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two `(x1, y1, x2, y2)` boxes."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return float(inter_area / union_area) if union_area > 0.0 else 0.0


def fuse_gender_and_race_detections(
    gender_dets: List[RawDetection],
    race_dets: List[RawDetection],
    iou_threshold: float,
) -> List[FusedFaceDetection]:
    """
    Match Gender and Race bounding boxes using greedy highest-IoU assignment:
      - Matched pairs (IoU >= iou_threshold) adopt the Gender RT-DETR-L bounding box
        because the Gender checkpoint achieved higher localization mAP50-95.
      - Unmatched Gender-only and Race-only boxes are explicitly retained rather than
        silently discarded, so users can inspect every detection transparently.
    """
    candidate_pairs: List[Tuple[float, int, int]] = []
    for g_idx, g_det in enumerate(gender_dets):
        for r_idx, r_det in enumerate(race_dets):
            iou = compute_iou(g_det.box, r_det.box)
            if iou >= iou_threshold:
                candidate_pairs.append((iou, g_idx, r_idx))

    # Sort descending by IoU for greedy 1-to-1 matching.
    candidate_pairs.sort(key=lambda item: item[0], reverse=True)

    matched_g: set[int] = set()
    matched_r: set[int] = set()
    fused: List[FusedFaceDetection] = []

    for iou, g_idx, r_idx in candidate_pairs:
        if g_idx in matched_g or r_idx in matched_r:
            continue
        matched_g.add(g_idx)
        matched_r.add(r_idx)
        g_det = gender_dets[g_idx]
        r_det = race_dets[r_idx]
        fused.append(
            FusedFaceDetection(
                face_index=0,
                box=g_det.box,  # Prefer Gender RT-DETR-L box for matched pairs
                gender_label=g_det.label,
                gender_conf=g_det.confidence,
                race_label=r_det.label,
                race_conf=r_det.confidence,
                match_status="Matched",
                match_iou=iou,
            )
        )

    # Retain unmatched Gender detections
    for g_idx, g_det in enumerate(gender_dets):
        if g_idx not in matched_g:
            fused.append(
                FusedFaceDetection(
                    face_index=0,
                    box=g_det.box,
                    gender_label=g_det.label,
                    gender_conf=g_det.confidence,
                    race_label=None,
                    race_conf=None,
                    match_status="Gender Only",
                    match_iou=None,
                )
            )

    # Retain unmatched Race detections
    for r_idx, r_det in enumerate(race_dets):
        if r_idx not in matched_r:
            fused.append(
                FusedFaceDetection(
                    face_index=0,
                    box=r_det.box,
                    gender_label=None,
                    gender_conf=None,
                    race_label=r_det.label,
                    race_conf=r_det.confidence,
                    match_status="Race Only",
                    match_iou=None,
                )
            )

    # Sort left-to-right (x1, then y1) so Face #1, #2, ... match reading order.
    fused.sort(key=lambda d: (d.box[0], d.box[1]))
    for idx, det in enumerate(fused, start=1):
        det.face_index = idx
    return fused


def run_detection_pipeline(
    image_rgb: np.ndarray,
    mode: str,
    gender_bundle: ModelBundle,
    race_bundle: ModelBundle,
    gender_conf: float,
    race_conf: float,
    iou_threshold: float,
) -> Dict[str, Any]:
    """Execute active RT-DETR-L model(s), fuse detections when combined, and return full record."""
    gender_dets: List[RawDetection] = []
    race_dets: List[RawDetection] = []
    gender_ms = 0.0
    race_ms = 0.0
    active_models: List[str] = []

    run_gender = mode in ("Combined (Gender + Race)", "Gender Only")
    run_race = mode in ("Combined (Gender + Race)", "Race Only")

    if run_gender:
        if not gender_bundle.is_available:
            raise RuntimeError(gender_bundle.error_message or "Gender model unavailable.")
        gender_dets, gender_ms = run_single_rtdetr_inference(gender_bundle, image_rgb, gender_conf)
        active_models.append("Gender RT-DETR-L")

    if run_race:
        if not race_bundle.is_available:
            raise RuntimeError(race_bundle.error_message or "Race model unavailable.")
        race_dets, race_ms = run_single_rtdetr_inference(race_bundle, image_rgb, race_conf)
        active_models.append("Race RT-DETR-L")

    if run_gender and run_race:
        fused = fuse_gender_and_race_detections(gender_dets, race_dets, iou_threshold)
    elif run_gender:
        fused = fuse_gender_and_race_detections(gender_dets, [], iou_threshold)
    else:
        fused = fuse_gender_and_race_detections([], race_dets, iou_threshold)

    total_ms = gender_ms + race_ms
    fps = 1000.0 / total_ms if total_ms > 0.0 else 0.0
    now_local = datetime.now().astimezone()
    raw_offset = now_local.strftime("%z")  # e.g., +0800 or +0000
    tz_label = f"UTC{raw_offset[:3]}:{raw_offset[3:]}" if len(raw_offset) == 5 else "UTC"
    timestamp_str = f"{now_local.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"

    return {
        "fused_detections": fused,
        "raw_gender_count": len(gender_dets),
        "raw_race_count": len(race_dets),
        "gender_ms": gender_ms,
        "race_ms": race_ms,
        "total_ms": total_ms,
        "fps": fps,
        "active_models": active_models,
        "timestamp": timestamp_str,
    }


# ==============================================================================
# 7. VISUALIZATION & FORMATTING HELPERS
# ==============================================================================
def confidence_band(conf: Optional[float]) -> str:
    """Map a numeric score to a human-readable interface display tier."""
    if conf is None:
        return "N/A"
    if conf >= 0.75:
        return "High (>= 0.75)"
    if conf >= 0.50:
        return "Moderate (0.50–0.74)"
    return "Low (< 0.50)"


def format_box_label(det: FusedFaceDetection, show_conf: bool) -> str:
    """Build concise on-image annotation text for a face bounding box."""
    prefix = f"#{det.face_index} "
    if det.match_status == "Matched":
        if show_conf and det.gender_conf is not None and det.race_conf is not None:
            return (
                f"{prefix}{det.gender_label} ({det.gender_conf:.2f}) | "
                f"{det.race_label} ({det.race_conf:.2f})"
            )
        return f"{prefix}{det.gender_label} | {det.race_label}"

    if det.match_status == "Gender Only":
        if show_conf and det.gender_conf is not None:
            return f"{prefix}{det.gender_label} ({det.gender_conf:.2f})"
        return f"{prefix}{det.gender_label}"

    if show_conf and det.race_conf is not None:
        return f"{prefix}{det.race_label} ({det.race_conf:.2f})"
    return f"{prefix}{det.race_label}"


def annotate_image(
    image_rgb: np.ndarray,
    detections: List[FusedFaceDetection],
    show_conf: bool = True,
) -> np.ndarray:
    """Draw colour-coded bounding boxes and readable label pills onto an RGB image copy."""
    canvas = image_rgb.copy()
    img_h, img_w = canvas.shape[:2]

    # Scale stroke thickness and font size proportionally to image dimensions.
    base_scale = max(img_h, img_w) / 1000.0
    box_thickness = max(2, int(round(2.5 * base_scale)))
    font_scale = max(0.45, min(1.0, 0.55 * base_scale))
    font_thickness = max(1, int(round(1.6 * base_scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        if det.match_status == "Matched":
            color = COLOR_MATCHED
        elif det.match_status == "Gender Only":
            color = COLOR_GENDER_ONLY
        else:
            color = COLOR_RACE_ONLY

        x1, y1, x2, y2 = [int(round(v)) for v in det.box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

        label_text = format_box_label(det, show_conf=show_conf)
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)

        pad_x = 6
        pad_y = 5
        pill_w = text_w + 2 * pad_x
        pill_h = text_h + baseline + 2 * pad_y

        # Place label pill above box if room permits; otherwise anchor inside top edge.
        pill_x1 = max(0, min(x1, img_w - pill_w))
        if y1 - pill_h >= 0:
            pill_y1 = y1 - pill_h
        else:
            pill_y1 = min(img_h - pill_h, y1)
        pill_y1 = max(0, pill_y1)
        pill_x2 = min(img_w, pill_x1 + pill_w)
        pill_y2 = min(img_h, pill_y1 + pill_h)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, cv2.FILLED)
        text_org = (pill_x1 + pad_x, pill_y2 - baseline - pad_y)
        cv2.putText(
            canvas,
            label_text,
            text_org,
            font,
            font_scale,
            COLOR_TEXT_LIGHT,
            font_thickness,
            lineType=cv2.LINE_AA,
        )

    return canvas


def encode_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Serialize an RGB NumPy array into PNG bytes for Streamlit download."""
    buffer = io.BytesIO()
    Image.fromarray(image_rgb, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def build_detection_table(
    detections: List[FusedFaceDetection],
    timestamp_str: str,
) -> pd.DataFrame:
    """Convert fused detections into a clean, presentation-ready DataFrame."""
    rows: List[Dict[str, Any]] = []
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.box]
        confs = [c for c in (det.gender_conf, det.race_conf) if c is not None]
        min_conf = min(confs) if confs else None

        rows.append(
            {
                "Face #": det.face_index,
                "Predicted Gender": det.gender_label if det.gender_label is not None else "—",
                "Gender Confidence": f"{det.gender_conf:.3f}" if det.gender_conf is not None else "—",
                "Predicted Race": det.race_label if det.race_label is not None else "—",
                "Race Confidence": f"{det.race_conf:.3f}" if det.race_conf is not None else "—",
                "Display Tier": confidence_band(min_conf),
                "Match Status": det.match_status,
                "Bounding Box (x1, y1, x2, y2 px)": f"{x1}, {y1}, {x2}, {y2}",
                "Prediction Timestamp (Timezone)": timestamp_str,
            }
        )
    return pd.DataFrame(rows)


# ==============================================================================
# 8. SIDEBAR RENDERING
# ==============================================================================
def render_sidebar(
    gender_bundle: ModelBundle,
    race_bundle: ModelBundle,
    gender_bench: BenchmarkBundle,
    race_bench: BenchmarkBundle,
) -> None:
    """Render project context, RT-DETR overview, checkpoint status, and ethical notice."""
    with st.sidebar:
        st.markdown("### About the System")
        st.write(
            "This dashboard deploys two independently trained **RT-DETR-L** object "
            "detectors to localize human faces and estimate **Gender** and **Race** "
            "attributes on single-person or group images."
        )

        with st.expander("Object Detection & Why RT-DETR?", expanded=False):
            st.markdown(
                "**Object detection** simultaneously predicts *where* each face is "
                "(bounding box) and *what* attribute class it belongs to.\n\n"
                "**RT-DETR (Real-Time Detection Transformer)** differs from CNN-based "
                "YOLO detectors in two key ways:\n"
                "- **Global Transformer Context:** Its hybrid encoder applies self-attention "
                "across multi-scale features, helping disambiguate overlapping faces.\n"
                "- **End-to-End (NMS-Free):** Trained with Hungarian bipartite matching, "
                "RT-DETR emits one-to-one object queries directly without relying on "
                "hand-tuned Non-Maximum Suppression (NMS)."
            )

        st.markdown("### Loaded Model Status")
        for bundle in (gender_bundle, race_bundle):
            if bundle.is_available:
                st.success(f"**{bundle.task_name} ({bundle.architecture})** — Ready")
                st.caption(f"Weights: `{bundle.loaded_path}`")
                st.caption(f"Verified `model.names`: `{bundle.class_names}`")
            else:
                st.error(f"**{bundle.task_name} ({bundle.architecture})** — Unavailable")
                st.caption(bundle.error_message or "Checkpoint not loaded.")

        st.markdown("### Dataset Scope")
        st.info(
            "- **Gender model:** 2 balanced classes (`Male`, `Female`) stratified across "
            "all 6 FairFace racial groups.\n"
            "- **Race model:** 4 balanced classes (`white`, `asian`, `black`, "
            "`latino hispanic`). `indian` and `middle eastern` are intentionally excluded "
            "to prevent severe long-tail class imbalance."
        )

        st.markdown("### Held-Out Test Summary (RT-DETR-L)")
        _render_sidebar_benchmark_snippet("Gender", gender_bench)
        _render_sidebar_benchmark_snippet("Race", race_bench)

        st.markdown("### Ethical & Educational Disclaimer")
        st.caption(DISCLAIMER_TEXT)


def _render_sidebar_benchmark_snippet(task_label: str, bench: BenchmarkBundle) -> None:
    """Display verified RT-DETR-L held-out summary metrics in the sidebar if CSV is present."""
    if not bench.is_available or bench.df is None:
        st.caption(f"**{task_label}:** Not provided (benchmark CSV missing).")
        return

    df = bench.df
    model_col = find_column(df, ("Model", "Architecture", "model_name"))
    map50_col = find_column(df, ("mAP50", "mAP@50", "mAP_50"))
    map95_col = find_column(df, ("mAP50-95", "mAP50_95", "mAP@50-95", "mAP_50_95"))
    gap_col = find_column(
        df,
        ("Fairness Gap (Max-Min AP50)", "Fairness_Gap", "Fairness_Gap_AP50", "Fairness Gap", "Max-Min AP50"),
    )

    if model_col is None:
        st.caption(f"**{task_label}:** CSV missing `Model` column.")
        return

    rtdetr_rows = df[df[model_col].astype(str).str.contains("rt-?detr", case=False, regex=True)]
    if rtdetr_rows.empty:
        st.caption(f"**{task_label}:** No RT-DETR-L row found in CSV.")
        return

    row = rtdetr_rows.iloc[0]
    parts: List[str] = []
    if map50_col is not None and pd.notna(row[map50_col]):
        parts.append(f"mAP50={float(row[map50_col]):.3f}")
    if map95_col is not None and pd.notna(row[map95_col]):
        parts.append(f"mAP50-95={float(row[map95_col]):.3f}")
    if gap_col is not None and pd.notna(row[gap_col]):
        parts.append(f"Gap={float(row[gap_col]):.3f}")
    summary = ", ".join(parts) if parts else "Metrics columns not found"
    st.caption(f"**{task_label}:** {summary}")


# ==============================================================================
# 9. LIVE DETECTION TAB (INPUT FORM, RESULTS, CARDS, TABLE, CHARTS)
# ==============================================================================
def render_live_detection_tab(
    gender_bundle: ModelBundle,
    race_bundle: ModelBundle,
) -> None:
    """Render the interactive image upload / camera form and persistent prediction panel."""
    available_modes: List[str] = []
    if gender_bundle.is_available and race_bundle.is_available:
        available_modes = ["Combined (Gender + Race)", "Gender Only", "Race Only"]
    elif gender_bundle.is_available:
        available_modes = ["Gender Only"]
        st.warning(
            "Race model is unavailable; running in **Gender Only** mode. "
            f"Details: {race_bundle.error_message}"
        )
    elif race_bundle.is_available:
        available_modes = ["Race Only"]
        st.warning(
            "Gender model is unavailable; running in **Race Only** mode. "
            f"Details: {gender_bundle.error_message}"
        )
    else:
        st.error(
            "Live prediction is disabled because neither trained RT-DETR-L checkpoint "
            "could be loaded. Place `models/gender_best.pt` and `models/race_best.pt` "
            "relative to `app.py` (or in the Colab fallback paths) and reload."
        )
        return

    st.markdown('<div class="section-heading">Detection Controls & Image Input</div>', unsafe_allow_html=True)

    with st.form(key="face_detection_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3)

        with col1:
            detection_mode = st.selectbox(
                "Detection Mode",
                options=available_modes,
                index=0,
                help="Choose dual-model fusion or single-task RT-DETR-L inference.",
            )
            show_conf = st.toggle(
                "Show Confidence Scores",
                value=True,
                help="Display per-attribute confidence values next to each predicted label.",
            )

        with col2:
            gender_conf = st.slider(
                "Gender Confidence Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.45,
                step=0.05,
                disabled=not gender_bundle.is_available,
                help="User-adjustable score filter for Gender RT-DETR-L detections.",
            )
            race_conf = st.slider(
                "Race Confidence Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.35,
                step=0.05,
                disabled=not race_bundle.is_available,
                help="User-adjustable score filter for Race RT-DETR-L detections.",
            )

        with col3:
            iou_threshold = st.slider(
                "Box Fusion IoU Threshold",
                min_value=0.10,
                max_value=0.80,
                value=0.40,
                step=0.05,
                disabled=not (gender_bundle.is_available and race_bundle.is_available),
                help="Minimum IoU overlap required to pair a Gender box with a Race box.",
            )
            image_source = st.radio(
                "Image Source",
                options=["Upload Image", "Camera Snapshot"],
                index=0,
                horizontal=True,
                help="Select whether to run detection on the uploaded file or camera photo below.",
            )

        st.caption(
            f"**Settings note:** Confidence and IoU sliders are adjustable at runtime. "
            f"The model inference input resolution is fixed at **`imgsz={FIXED_IMGSZ} ({FIXED_IMGSZ}×{FIXED_IMGSZ})`** "
            "to match the confirmed training and test-set evaluation setup."
        )

        # Render upload widget directly and keep camera capture in an expander so the browser
        # only requests camera permission when the user explicitly chooses to capture a photo.
        uploaded_file = st.file_uploader(
            "Upload a facial or group image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        with st.expander("📷 Camera Snapshot (open when using 'Camera Snapshot' source)", expanded=False):
            camera_photo = st.camera_input("Capture a photo with your webcam")

        submitted = st.form_submit_button("Run Face Detection", use_container_width=True)

    # Process new submission and persist all artifacts in st.session_state.
    if submitted:
        chosen_file = uploaded_file if image_source == "Upload Image" else camera_photo
        if chosen_file is None:
            if image_source == "Upload Image":
                st.warning("Please upload an image file before selecting **Run Face Detection**.")
            else:
                st.warning(
                    "Please open **Camera Snapshot** above and capture a photo before "
                    "selecting **Run Face Detection**."
                )
        else:
            raw_bytes = chosen_file.getvalue()
            image_rgb, decode_err = decode_uploaded_image(raw_bytes)
            if decode_err is not None or image_rgb is None:
                st.error(decode_err or "Failed to read the provided image.")
            else:
                try:
                    with st.spinner("Running RT-DETR-L face detection..."):
                        run_output = run_detection_pipeline(
                            image_rgb=image_rgb,
                            mode=detection_mode,
                            gender_bundle=gender_bundle,
                            race_bundle=race_bundle,
                            gender_conf=gender_conf,
                            race_conf=race_conf,
                            iou_threshold=iou_threshold,
                        )
                    annotated_rgb = annotate_image(
                        image_rgb=image_rgb,
                        detections=run_output["fused_detections"],
                        show_conf=show_conf,
                    )
                    st.session_state["last_prediction"] = {
                        "source_name": getattr(chosen_file, "name", "camera_snapshot.png"),
                        "image_source": image_source,
                        "original_rgb": image_rgb,
                        "annotated_rgb": annotated_rgb,
                        "annotated_png": encode_png_bytes(annotated_rgb),
                        "mode": detection_mode,
                        "show_conf": show_conf,
                        "gender_conf": gender_conf,
                        "race_conf": race_conf,
                        "iou_threshold": iou_threshold,
                        **run_output,
                    }
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Inference error: {exc}")

    # Render persisted prediction result so UI interactions never erase the last run.
    result = st.session_state.get("last_prediction")
    if result is None:
        st.info(
            "No prediction run yet. Upload an image (or capture a camera snapshot) above "
            "and click **Run Face Detection**."
        )
        return

    _render_prediction_results(result, gender_bundle, race_bundle)


def _render_prediction_results(
    result: Dict[str, Any],
    gender_bundle: ModelBundle,
    race_bundle: ModelBundle,
) -> None:
    """Display summary cards, annotated visuals, technical expander, table, and charts."""
    fused: List[FusedFaceDetection] = result["fused_detections"]
    mode: str = result["mode"]
    orig_h, orig_w = result["original_rgb"].shape[:2]

    st.markdown('<div class="section-heading">Prediction Result</div>', unsafe_allow_html=True)

    # 1. Summary Cards
    total_faces = len(fused)
    matched_count = sum(1 for d in fused if d.match_status == "Matched")
    gender_only_count = sum(1 for d in fused if d.match_status == "Gender Only")
    race_only_count = sum(1 for d in fused if d.match_status == "Race Only")

    if mode == "Combined (Gender + Race)":
        card2_label = "Matched Dual-Attribute Faces"
        card2_value = str(matched_count)
        card2_sub = f"Gender only: {gender_only_count} · Race only: {race_only_count}"
    else:
        card2_label = f"{mode} Detections"
        card2_value = str(total_faces)
        card2_sub = "Single-task mode (no IoU fusion applied)"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card navy-accent">
                <div class="metric-label">Total Faces Detected</div>
                <div class="metric-value">{total_faces}</div>
                <div class="metric-sub">Mode: {mode}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{card2_label}</div>
                <div class="metric-value">{card2_value}</div>
                <div class="metric-sub">{card2_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card navy-accent">
                <div class="metric-label">Inference Latency / FPS</div>
                <div class="metric-value">{result['total_ms']:.1f} ms</div>
                <div class="metric-sub">{result['fps']:.2f} FPS on current hardware</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Active Model(s)</div>
                <div class="metric-value">RT-DETR-L</div>
                <div class="metric-sub">{' + '.join(result['active_models'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # 2. Zero-face friendly feedback or colour-coded side-by-side images
    if total_faces == 0:
        active_thr_parts: List[str] = []
        if mode in ("Combined (Gender + Race)", "Gender Only"):
            active_thr_parts.append(f"Gender >= {result['gender_conf']:.2f}")
        if mode in ("Combined (Gender + Race)", "Race Only"):
            active_thr_parts.append(f"Race >= {result['race_conf']:.2f}")
        st.info(
            "No faces exceeded the active confidence threshold(s) "
            f"({', '.join(active_thr_parts)}). "
            "Try lowering the threshold sliders slightly or using a clearer, closer image."
        )
    else:
        st.markdown(
            """
            <div class="legend-row">
                <span class="legend-pill">
                    <span class="legend-dot" style="background:#0D9488;"></span>
                    Matched (Gender + Race)
                </span>
                <span class="legend-pill">
                    <span class="legend-dot" style="background:#1D4ED8;"></span>
                    Gender Only
                </span>
                <span class="legend-pill">
                    <span class="legend-dot" style="background:#D97706;"></span>
                    Race Only
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(
            result["original_rgb"],
            caption=f"Original Image ({orig_w} × {orig_h} px)",
            use_container_width=True,
        )
    with img_col2:
        st.image(
            result["annotated_rgb"],
            caption=f"Annotated Prediction ({total_faces} face{'s' if total_faces != 1 else ''})",
            use_container_width=True,
        )

    st.caption(
        "These labels are visual attribute estimates produced by machine-learning models "
        "and do not represent verified demographic ground truth."
    )

    stem = Path(str(result["source_name"])).stem or "prediction"
    st.download_button(
        label="⬇️ Download Annotated Image (PNG)",
        data=result["annotated_png"],
        file_name=f"{stem}_annotated.png",
        mime="image/png",
    )

    # 3. Expandable technical inspection panel (Section 6)
    with st.expander("How the inputs and detections are processed", expanded=False):
        st.markdown(
            f"- **Original Image Resolution:** `{orig_w} × {orig_h}` pixels (RGB)\n"
            f"- **Fixed Inference Image Size:** `{FIXED_IMGSZ} × {FIXED_IMGSZ}` (`imgsz={FIXED_IMGSZ}`)\n"
            f"- **Confirmed Gender Checkpoint `model.names`:** "
            f"`{gender_bundle.class_names if gender_bundle.is_available else 'Unavailable'}`\n"
            f"- **Confirmed Race Checkpoint `model.names`:** "
            f"`{race_bundle.class_names if race_bundle.is_available else 'Unavailable'}`\n"
            f"- **Raw Per-Model Detections (Before IoU Fusion):** "
            f"Gender RT-DETR-L = **{result['raw_gender_count']}** boxes "
            f"({result['gender_ms']:.1f} ms), "
            f"Race RT-DETR-L = **{result['raw_race_count']}** boxes "
            f"({result['race_ms']:.1f} ms). "
            "*Raw per-model outputs are separate detections prior to box fusion.*\n"
            f"- **Box-Fusion Rule:** Greedy 1-to-1 IoU matching with threshold "
            f"`IoU >= {result['iou_threshold']:.2f}` (active in Combined mode). "
            "Matched pairs adopt the Gender RT-DETR-L bounding box (stronger localization "
            "`mAP50-95`); unmatched single-model boxes are retained and labelled explicitly."
        )

    with st.expander("Note on Confidence Display Tiers", expanded=False):
        st.write(
            "Display tiers shown in the summary table — **High (>= 0.75)**, "
            "**Moderate (0.50–0.74)**, and **Low (< 0.50)** — are interface visual aids "
            "based on raw model confidence scores. They are **not** calibrated probability "
            "guarantees."
        )

    # 4. Detection Summary Table & Per-Image Attribute Charts
    if total_faces > 0:
        st.markdown('<div class="section-heading">Detection Summary Table</div>', unsafe_allow_html=True)
        table_df = build_detection_table(fused, result["timestamp"])
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="section-heading">Per-Image Attribute Breakdown</div>',
            unsafe_allow_html=True,
        )
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Detected Gender Counts (Current Image)**")
            g_labels = [d.gender_label for d in fused if d.gender_label is not None]
            if g_labels:
                g_counts = pd.Series(g_labels).value_counts().rename_axis("Gender").to_frame("Faces")
                st.bar_chart(g_counts, color="#0F2537")
            else:
                st.caption("No Gender detections in the current prediction.")

        with chart_col2:
            st.markdown("**Detected Race Counts (Current Image)**")
            r_labels = [d.race_label for d in fused if d.race_label is not None]
            if r_labels:
                r_counts = pd.Series(r_labels).value_counts().rename_axis("Race").to_frame("Faces")
                st.bar_chart(r_counts, color="#0D9488")
            else:
                st.caption("No Race detections in the current prediction.")


# ==============================================================================
# 10. BENCHMARK & FAIRNESS COMPARISON TAB
# ==============================================================================
def _render_single_benchmark_section(
    title: str,
    bench: BenchmarkBundle,
    per_class_cols: Sequence[Tuple[str, Tuple[str, ...]]],
) -> None:
    """Render verified held-out test metrics and built-in bar charts for one task."""
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)

    if not bench.is_available or bench.df is None:
        st.warning(
            f"**Not provided:** {bench.error_message}\n\n"
            "Live image prediction remains fully functional without benchmark CSV files."
        )
        return

    df = bench.df.copy()
    st.caption(f"Source file: `{bench.loaded_path}`")

    if bench.missing_columns:
        st.warning(
            "Some expected columns were not found in this CSV: "
            + ", ".join(f"`{c}`" for c in bench.missing_columns)
            + ". Available columns are shown below."
        )

    model_col = find_column(df, ("Model", "Architecture", "model_name"))
    map50_col = find_column(df, ("mAP50", "mAP@50", "mAP_50"))
    map95_col = find_column(df, ("mAP50-95", "mAP50_95", "mAP@50-95", "mAP_50_95"))
    fps_col = find_column(df, ("FPS", "fps", "Throughput (FPS)"))
    gap_col = find_column(
        df,
        (
            "Fairness Gap (Max-Min AP50)",
            "Fairness_Gap",
            "Fairness_Gap_AP50",
            "Fairness Gap",
            "Max-Min AP50",
            "AP50_Gap",
        ),
    )

    # Display full verified table directly from the CSV (no fabricated values).
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Built-in Streamlit bar charts across the four evaluated architectures
    if model_col is not None:
        chart_df = df.set_index(model_col)

        c_top1, c_top2 = st.columns(2)
        with c_top1:
            st.markdown("**mAP50 & mAP50-95 (Higher is Better)**")
            acc_cols = [c for c in (map50_col, map95_col) if c is not None]
            if acc_cols:
                st.bar_chart(chart_df[acc_cols].apply(pd.to_numeric, errors="coerce"))
            else:
                st.caption("`mAP50` / `mAP50-95` columns not provided in CSV.")

        with c_top2:
            st.markdown("**Fairness Gap — Max-Min AP50 (Lower is Better)**")
            if gap_col is not None:
                st.bar_chart(
                    chart_df[[gap_col]].apply(pd.to_numeric, errors="coerce"),
                    color="#D97706",
                )
            else:
                st.caption("`Fairness Gap (Max-Min AP50)` column not provided in CSV.")

        c_bot1, c_bot2 = st.columns(2)
        with c_bot1:
            st.markdown("**Inference Speed — FPS on T4 GPU (Higher is Better)**")
            if fps_col is not None:
                st.bar_chart(
                    chart_df[[fps_col]].apply(pd.to_numeric, errors="coerce"),
                    color="#0F2537",
                )
            else:
                st.caption("`FPS` column not provided in CSV.")

        with c_bot2:
            st.markdown("**Per-Class AP50 Breakdown**")
            resolved_cls_cols = [
                col for _, aliases in per_class_cols if (col := find_column(df, aliases)) is not None
            ]
            if resolved_cls_cols:
                st.bar_chart(chart_df[resolved_cls_cols].apply(pd.to_numeric, errors="coerce"))
            else:
                st.caption("Per-class AP50 columns not provided in CSV.")


def _format_rtdetr_selection_summary(
    gender_bench: BenchmarkBundle,
    race_bench: BenchmarkBundle,
) -> str:
    """Build a verified, CSV-grounded explanation of why RT-DETR-L was selected."""
    notes: List[str] = []
    for label, bench in (("Gender", gender_bench), ("Race", race_bench)):
        if not bench.is_available or bench.df is None:
            continue
        df = bench.df
        model_col = find_column(df, ("Model", "Architecture", "model_name"))
        map50_col = find_column(df, ("mAP50", "mAP@50", "mAP_50"))
        map95_col = find_column(df, ("mAP50-95", "mAP50_95", "mAP@50-95", "mAP_50_95"))
        gap_col = find_column(
            df,
            ("Fairness Gap (Max-Min AP50)", "Fairness_Gap", "Fairness_Gap_AP50", "Fairness Gap", "Max-Min AP50"),
        )
        if model_col is None:
            continue
        rows = df[df[model_col].astype(str).str.contains("rt-?detr", case=False, regex=True)]
        if rows.empty:
            continue
        r = rows.iloc[0]
        bits: List[str] = []
        if map50_col is not None and pd.notna(r[map50_col]):
            bits.append(f"`mAP50={float(r[map50_col]):.3f}`")
        if map95_col is not None and pd.notna(r[map95_col]):
            bits.append(f"`mAP50-95={float(r[map95_col]):.3f}`")
        if gap_col is not None and pd.notna(r[gap_col]):
            bits.append(f"`Fairness Gap={float(r[gap_col]):.3f}`")
        if bits:
            notes.append(f"**{label} RT-DETR-L:** " + ", ".join(bits))

    if notes:
        return (
            "Across the four evaluated architectures (`YOLOv8n`, `YOLOv8s`, `YOLO11s`, "
            "`RT-DETR-L`), **`RT-DETR-L`** was selected for deployment based on its "
            "end-to-end NMS-free transformer architecture and held-out test metrics — "
            + " | ".join(notes)
            + "."
        )
    return (
        "Across the four evaluated architectures (`YOLOv8n`, `YOLOv8s`, `YOLO11s`, "
        "`RT-DETR-L`), **`RT-DETR-L`** was selected for deployment for its strong "
        "localization (`mAP50-95`), competitive cross-group fairness, and end-to-end "
        "NMS-free transformer inference. Provide the benchmark CSVs to display exact "
        "held-out test figures here."
    )


def render_benchmark_tab(
    gender_bench: BenchmarkBundle,
    race_bench: BenchmarkBundle,
) -> None:
    """Render the dedicated held-out benchmark & cross-model fairness comparison view."""
    st.info(
        "The benchmark charts reflect held-out test-set performance measured on a T4 GPU "
        "using FairFace-derived datasets. Live image counts reflect model estimates under "
        "the selected confidence thresholds and do not establish demographic ground truth."
    )

    selection_summary = _format_rtdetr_selection_summary(gender_bench, race_bench)
    with st.expander("Understanding Detection & Fairness Metrics", expanded=True):
        st.markdown(
            "- **`mAP50` and `mAP50-95`** evaluate **both** bounding-box localization "
            "accuracy (IoU overlap) and class prediction quality across confidence "
            "thresholds; they are *not* simple classification accuracy percentages. "
            "Higher values indicate stronger detection performance.\n"
            "- **`Fairness Gap (Max-Min AP50)`** measures the spread between the highest- "
            "and lowest-performing demographic classes on the same held-out test set. "
            "Lower values indicate smaller cross-group performance disparity.\n"
            f"- **Why `RT-DETR-L` was selected for deployment:** {selection_summary}"
        )

    _render_single_benchmark_section(
        title="Gender Detection Benchmark (2 Classes: Male, Female)",
        bench=gender_bench,
        per_class_cols=(
            ("AP50_Male", ("AP50_Male", "AP50 Male")),
            ("AP50_Female", ("AP50_Female", "AP50 Female")),
        ),
    )

    _render_single_benchmark_section(
        title="Race Detection Benchmark (4 Classes: white, asian, black, latino hispanic)",
        bench=race_bench,
        per_class_cols=(
            ("AP50_white", ("AP50_white", "AP50 white")),
            ("AP50_asian", ("AP50_asian", "AP50 asian")),
            ("AP50_black", ("AP50_black", "AP50 black")),
            ("AP50_latino hispanic", ("AP50_latino hispanic", "AP50_latino_hispanic", "AP50 latino hispanic")),
        ),
    )


# ==============================================================================
# 11. OPTIONAL LOCAL LIVE WEBCAM TAB (GRACEFUL CLOUD DEGRADATION)
# ==============================================================================
def render_webcam_tab(
    gender_bundle: ModelBundle,
    race_bundle: ModelBundle,
) -> None:
    """Provide optional OpenCV live webcam streaming for local runs only."""
    st.markdown('<div class="section-heading">Local Live Webcam Stream (Optional)</div>', unsafe_allow_html=True)
    st.warning(
        "**Local execution only:** OpenCV `cv2.VideoCapture` accesses a physical webcam "
        "attached to the host machine. On **Streamlit Community Cloud** (or headless servers), "
        "no local camera device is available — please use **Camera Snapshot** inside the "
        "**Live Face Detection** tab instead."
    )

    available_modes: List[str] = []
    if gender_bundle.is_available and race_bundle.is_available:
        available_modes = ["Combined (Gender + Race)", "Gender Only", "Race Only"]
    elif gender_bundle.is_available:
        available_modes = ["Gender Only"]
    elif race_bundle.is_available:
        available_modes = ["Race Only"]
    else:
        st.error("No trained RT-DETR-L models are loaded; webcam inference is disabled.")
        return

    wcol1, wcol2, wcol3 = st.columns(3)
    with wcol1:
        wc_mode = st.selectbox("Webcam Mode", options=available_modes, key="wc_mode")
        cam_index = st.number_input("Camera Device Index", min_value=0, max_value=5, value=0, step=1)
    with wcol2:
        wc_g_conf = st.slider("Gender Conf", 0.10, 0.90, 0.45, 0.05, key="wc_g_conf")
        wc_r_conf = st.slider("Race Conf", 0.10, 0.90, 0.35, 0.05, key="wc_r_conf")
    with wcol3:
        wc_iou = st.slider("Fusion IoU", 0.10, 0.80, 0.40, 0.05, key="wc_iou")
        max_frames = st.slider("Max Frames per Session", 20, 300, 100, 10, key="wc_max_frames")

    run_webcam = st.checkbox("Start Local Webcam Stream", value=False, key="wc_run")
    frame_placeholder = st.empty()
    stats_placeholder = st.empty()

    if not run_webcam:
        st.caption("Toggle **Start Local Webcam Stream** above when running locally on a machine with a webcam.")
        return

    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        cap.release()
        st.error(
            f"Could not open local camera index `{int(cam_index)}`. "
            "If you are on Streamlit Community Cloud or have no webcam connected, "
            "use the **Camera Snapshot** option in the Live Face Detection tab."
        )
        return

    try:
        for frame_idx in range(int(max_frames)):
            if not st.session_state.get("wc_run", False):
                break
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                st.warning("Camera stream stopped returning frames.")
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            out = run_detection_pipeline(
                image_rgb=frame_rgb,
                mode=wc_mode,
                gender_bundle=gender_bundle,
                race_bundle=race_bundle,
                gender_conf=wc_g_conf,
                race_conf=wc_r_conf,
                iou_threshold=wc_iou,
            )
            annotated = annotate_image(frame_rgb, out["fused_detections"], show_conf=True)
            frame_placeholder.image(annotated, channels="RGB", use_container_width=True)
            stats_placeholder.caption(
                f"Frame {frame_idx + 1}/{int(max_frames)} | "
                f"Faces: {len(out['fused_detections'])} | "
                f"Latency: {out['total_ms']:.1f} ms ({out['fps']:.1f} FPS)"
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Webcam inference stopped due to an error: {exc}")
    finally:
        cap.release()


# ==============================================================================
# 12. MAIN APPLICATION ENTRY POINT
# ==============================================================================
def main() -> None:
    """Initialize theme, load cached resources, and render the complete dashboard."""
    configure_page()

    # Load trained RT-DETR-L checkpoints (cached across reruns; never falls back to downloads).
    gender_bundle = load_rtdetr_model(
        task_name="Gender",
        candidates=GENDER_MODEL_CANDIDATES,
        expected_classes=frozenset(EXPECTED_GENDER_CLASSES),
    )
    race_bundle = load_rtdetr_model(
        task_name="Race",
        candidates=RACE_MODEL_CANDIDATES,
        expected_classes=frozenset(EXPECTED_RACE_CLASSES),
    )

    # Load held-out test-set benchmark CSVs (cached; app stays functional if missing).
    common_required = {
        "Model": ("Model", "Architecture", "model_name"),
        "Params (M)": ("Params (M)", "Params_M", "Parameters (M)", "Params"),
        "Size (MB)": ("Size (MB)", "Size_MB", "Model Size (MB)", "Weight Size (MB)"),
        "Precision": ("Precision", "P", "Box_P"),
        "Recall": ("Recall", "R", "Box_R"),
        "mAP50": ("mAP50", "mAP@50", "mAP_50"),
        "mAP50-95": ("mAP50-95", "mAP50_95", "mAP@50-95", "mAP_50_95"),
        "Fairness Gap (Max-Min AP50)": (
            "Fairness Gap (Max-Min AP50)",
            "Fairness_Gap",
            "Fairness_Gap_AP50",
            "Fairness Gap",
            "Max-Min AP50",
            "AP50_Gap",
        ),
        "Inference (ms)": (
            "Inference (ms)",
            "Inference_ms",
            "Inference Time (ms)",
            "Latency (ms)",
            "Latency_ms",
        ),
        "FPS": ("FPS", "fps", "Throughput (FPS)"),
    }
    gender_required = {
        **common_required,
        "AP50_Male": ("AP50_Male", "AP50 Male"),
        "AP50_Female": ("AP50_Female", "AP50 Female"),
    }
    race_required = {
        **common_required,
        "AP50_white": ("AP50_white", "AP50 white"),
        "AP50_asian": ("AP50_asian", "AP50 asian"),
        "AP50_black": ("AP50_black", "AP50 black"),
        "AP50_latino hispanic": (
            "AP50_latino hispanic",
            "AP50_latino_hispanic",
            "AP50 latino hispanic",
        ),
    }

    gender_bench = load_benchmark_csv("Gender", GENDER_BENCHMARK_CANDIDATES, gender_required)
    race_bench = load_benchmark_csv("Race", RACE_BENCHMARK_CANDIDATES, race_required)

    # Sidebar
    render_sidebar(gender_bundle, race_bundle, gender_bench, race_bench)

    # Header banner
    st.markdown(
        """
        <div class="hero-banner">
            <h1>👤 Human Face Gender &amp; Race Detection</h1>
            <p class="hero-subtitle">AI-Based Object Detection Dashboard Powered by Dual RT-DETR-L Models</p>
            <p class="hero-instruction">
                Upload a facial or group image (or capture a photo), adjust the detection settings,
                and select <strong>Run Face Detection</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main tabs
    tab_live, tab_bench, tab_webcam = st.tabs(
        [
            "🔍 Live Face Detection",
            "📊 Benchmark & Fairness Comparison",
            "🎥 Local Live Webcam",
        ]
    )

    with tab_live:
        render_live_detection_tab(gender_bundle, race_bundle)

    with tab_bench:
        render_benchmark_tab(gender_bench, race_bench)

    with tab_webcam:
        render_webcam_tab(gender_bundle, race_bundle)

    # Educational & Ethical Disclaimer (Section 12)
    st.markdown(
        f'<div class="disclaimer-box"><strong>Educational &amp; Ethical Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )

    # Footer (Section 13)
    st.markdown(
        """
        <div class="footer-box">
            Developed by<br/>
            <strong>Mak Weng Leong</strong><br/>
            Bachelor of Computer Engineering (Hons.)<br/>
            Universiti Malaysia Perlis (UniMAP)
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()