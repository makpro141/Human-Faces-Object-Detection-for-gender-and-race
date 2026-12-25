# Human-Faces-Object-Detection-for-gender-and-race
To compile a demographically balanced dataset of human facial images spanning diverse racial and  genders to reduce algorithmic bias in facial detection

# FairFace Race & Gender Attribute Detection

Object detection and demographic attribute classification benchmarking using **YOLOv8n**, **YOLOv8s**, **YOLO11s**, and **RT-DETR-L** on FairFace-labeled datasets.

## Repository Structure
- `scripts/`: Dataset preparation and labeling scripts
- `notebooks/train_eval_models.ipynb`: Training and evaluation notebook (Colab T4)
- `results/`: Model comparison metrics (`CSV`) and evaluation plots for Race and Gender tasks

## Status
- [x] Dataset preparation & 4-model benchmarking (Race & Gender)
- [ ] Optimal model selection & Streamlit real-time dashboard (`app.py`)