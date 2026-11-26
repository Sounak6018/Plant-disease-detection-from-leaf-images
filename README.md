# Plant Disease Detection from Leaf Images

Classifies a leaf photograph into 15 classes (healthy and diseased Tomato,
Potato and Bell Pepper) using transfer learning with MobileNetV2.
Built for the Artificial Intelligence course, Department of Information
Technology, Jalpaiguri Government Engineering College.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sounak6018/Plant-disease-detection-from-leaf-images/blob/main/notebooks/plant_disease_detection.ipynb)

## Results

| Metric | Value |
|---|---|
| Best validation accuracy (Phase 2) | 92.94% |
| Test accuracy | 93.18% |
| Test loss | 0.193 |

The main weakness is confusion between Tomato early blight, spider mites and
target spot. Details are in the report under `docs/`.

## Method

- Dataset: PlantVillage (Kaggle, `emmarex/plantdisease`), 20,639 images, 15 classes
- Split: 70% train / 15% validation / 15% test, fixed random seed
- Model: MobileNetV2 (ImageNet) + Global Average Pooling, Dense(128, ReLU), Dropout(0.3), Dense(15, Softmax)
- Class imbalance (about 21:1) handled with balanced class weights
- Phase 1: frozen base, learning rate 1e-3. Phase 2: last 30 layers unfrozen, learning rate 1e-5

## Repository structure

| Path | Description |
|---|---|
| `notebooks/plant_disease_detection.ipynb` | Full pipeline: data, training, evaluation |
| `models/best_model_finetuned.keras` | Trained model |
| `predict.py` | Classify a single leaf image |
| `results/` | Figures used in the report |
| `docs/` | Project report (PDF) |

## How to run

### Google Colab
1. Click the Open in Colab badge above.
2. Upload your Kaggle API key (`kaggle.json`) when asked.
3. Run all cells in order.

### Local machine
git clone https://github.com/Sounak6018/Plant-disease-detection-from-leaf-images
cd Plant-disease-detection-from-leaf-images
python -m venv venv
venv\Scripts\activate        # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

Download the dataset from Kaggle (`emmarex/plantdisease`), extract it, and set the
dataset path in the first cells of the notebook.

### Predict on one image
python predict.py path/to/leaf.jpg

The model expects a single leaf on a plain background, like the PlantVillage
photos. It was not trained on field images.

## Limitations

Three crops only, laboratory-style images, and possible train/test leakage
because PlantVillage has several photos of the same leaf.

## Authors

Sounak Dey and Sk Abu Tahir
