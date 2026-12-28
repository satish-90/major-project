# All-Crop PlantVillage Disease Detection

- Model: EfficientNetB3 pretrained on ImageNet, followed by partial fine-tuning.
- Input: 300x300 RGB images.
- Training: Google Colab GPU.
- Goal: maximize held-out test accuracy; 95%+ is not guaranteed.
- Important: PlantVillage images are controlled images. Real farm-photo accuracy may be lower.

## Local structure
```text
tomato_potato_disease_detection/
├── app.py
├── predict.py
├── train.py
├── evaluate.py
├── dataset_utils.py
├── train_colab.ipynb
├── requirements.txt
├── README.md
├── model/
│   ├── best_model.keras
│   └── class_names.json
└── sample_images/
    ├── tomato/
    └── potato/
```
The folder name can remain unchanged for compatibility even though the model supports all detected PlantVillage classes.

## Run app
```bash
pip install -r requirements.txt
streamlit run app.py
```

Train with `train_colab.ipynb`, then copy `best_model.keras` and `class_names.json` into the local `model/` folder. Do not divide input images by 255 manually: EfficientNetB3 contains its own rescaling.
