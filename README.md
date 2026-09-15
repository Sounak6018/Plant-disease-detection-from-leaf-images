# Plant Disease Detection from Leaf Images

A CNN-based image classifier that identifies plant diseases from leaf photos, built using transfer learning on MobileNetV2.

## Overview
This project classifies leaf images into 15 categories across Tomato, Potato, and Pepper (Bell) plants — covering various diseases and healthy leaves.

## Dataset
- **Source**: [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (Kaggle)
- **Size**: 20,639 images across 15 classes
- **Split**: 70% train / 15% validation / 15% test

## Approach
- Base model: MobileNetV2 (pretrained on ImageNet), used via transfer learning
- Classification head trained first with the base model frozen
- Followed by fine-tuning the last 30 layers at a low learning rate (1e-5)
- Class weighting applied to handle dataset imbalance (e.g. Potato Healthy had only 152 images vs. 3,209 for Tomato Yellow Leaf Curl Virus)

## Results
- **Test accuracy**: 93.18%
- Full per-class precision/recall/F1 available in the notebook
- Confusion matrix shows the model occasionally confuses Tomato Early Blight and Spider Mite damage with Target Spot — likely due to visually similar lesion patterns

## Files
- `plant_disease_detection.ipynb` — full training notebook
- `best_model_finetuned.keras` — trained model weights
- `download.png` — confusion matrix visualization

## Team
- Sounak
- Sk Abu Tahir
