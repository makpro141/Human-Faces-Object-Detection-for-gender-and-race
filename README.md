# Human Faces Object Detection for Gender and Race

🚀 **Live Interactive Dashboard:** [https://human-faces-object-detection-for-gender-and-race-axp8oba74jn3k.streamlit.app/]

Object detection and demographic attribute classification benchmarking using **YOLOv8n**, **YOLOv8s**, **YOLO11s**, and **RT-DETR-L** on cross-checked FairFace datasets, paired with an interactive Streamlit dashboard powered by dual **RT-DETR-L** models.

## Dataset Construction & Fairness Strategy
Raw face annotations were labeled with the official **FairFace ResNet34** model (`scripts/predict_faces_fairface.py`) and cross-checked against **DeepFace** predictions (`scripts/build_fairface_datasets.py`) to filter label noise and enforce image-level multi-stratified 70/20/10 splits (zero image leakage):

- **Race Dataset (`4 classes`):** `white`, `asian` (merged East & Southeast Asian), `black`, and `latino hispanic` — balanced at **200 faces per class (800 total)** with gender balance prioritized within each group. `indian` and `middle eastern` were excluded from the Race detector to avoid severe long-tail imbalance.
- **Gender Dataset (`2 classes`):** `Male` and `Female` — balanced at **300 faces per class (600 total)** with 100% dual-model gender agreement, stratified across **all 6 aligned racial groups** (including `indian` and `middle eastern`) to reduce cross-demographic gender bias.

## Benchmark Results (Test Set, T4 GPU)

### Gender Detection
| Model | Params (M) | Size (MB) | Precision | Recall | mAP50 | mAP50-95 | Male AP50 | Female AP50 | Fairness Gap | Infer (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n | 3.14 | 6.19 | 0.8416 | 0.8822 | 0.9099 | 0.5801 | 0.8609 | 0.9589 | 0.0980 | **6.08** | **164.5** |
| YOLOv8s | 11.14 | 21.46 | **0.8762** | 0.8781 | 0.8766 | 0.5855 | 0.8696 | 0.8835 | 0.0139 | 9.17 | 109.0 |
| YOLO11s | 9.43 | 18.27 | 0.8474 | 0.8441 | 0.8829 | 0.5973 | 0.8555 | 0.9103 | 0.0548 | 10.24 | 97.7 |
| **RT-DETR-L** | 32.81 | 63.16 | 0.8624 | **0.9322** | **0.9619** | **0.7477** | **0.9664** | **0.9575** | **0.0089** | 36.05 | 27.7 |

### Race Detection
| Model | Params (M) | Size (MB) | Precision | Recall | mAP50 | mAP50-95 | White | Asian | Black | Latino Hispanic | Fairness Gap | Infer (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv8n | 3.14 | 6.19 | 0.6628 | 0.6378 | 0.5630 | 0.3675 | 0.4973 | 0.5202 | 0.7609 | 0.4737 | 0.2872 | 10.65 | 93.9 |
| YOLOv8s | 11.14 | 21.46 | 0.6856 | 0.6394 | 0.5768 | 0.3943 | 0.5215 | 0.5014 | 0.8496 | 0.4348 | 0.4148 | 11.26 | 88.8 |
| YOLO11s | 9.43 | 18.27 | 0.6962 | **0.6697** | 0.6293 | 0.4253 | 0.5411 | 0.6504 | 0.7865 | 0.5392 | **0.2473** | **10.33** | **96.8** |
| **RT-DETR-L** | 32.81 | 63.16 | **0.7556** | 0.6257 | **0.7333** | **0.5634** | **0.6898** | **0.6798** | **0.9189** | **0.6447** | 0.2742 | 41.99 | 23.8 |

## Model Selection Rationale
**RT-DETR-L** was selected for deployment in both tasks:
- **Gender:** Achieves the highest accuracy (**0.9619 mAP50**, **0.7477 mAP50-95**) and the lowest demographic disparity (**0.0089 Fairness Gap**).
- **Race:** Outperforms the strongest YOLO baseline (`YOLO11s`) by **+10.40 pp mAP50** and **+13.81 pp mAP50-95**, leading across all four racial categories while maintaining a competitive fairness gap (**0.2742**).
- **Combined Deployment:** Dual RT-DETR-L weights run sequential inference at ~78 ms/frame (~12.8 FPS on T4 GPU) with IoU-based bounding box fusion in `app.py`.

## Repository Structure
```text
├── app.py                              # Streamlit Gender & Race detection dashboard
├── requirements.txt                    # Python dependencies
├── models/
│   ├── gender_best.pt                  # Trained RT-DETR-L Gender weights
│   └── race_best.pt                    # Trained RT-DETR-L Race weights
├── scripts/
│   ├── predict_faces_fairface.py       # FairFace ResNet34 labeling & DeepFace agreement check
│   └── build_fairface_datasets.py      # Balanced multi-stratified YOLO dataset builder
├── notebooks/
│   └── train_eval_models.ipynb         # 4-model training & evaluation workflow (Colab T4)
└── results/
    ├── gender/model_comparison_gender.csv
    └── race/model_comparison_race.csv
