# Cognitive Twin — CPU Image-Based Visual Alertness Estimation

A small, research-oriented proof of concept that classifies an eye image as:
- `open` — visual alertness indicator
- `closed` — visual drowsiness indicator

This is **not** a measurement of brain activity or a complete measure of cognition. A single image only supports an eye-state prediction. Video and temporal analysis would be a later extension.

## 1. Requirements

- Windows 10/11
- Python 3.11
- CPU (GPU is not required)
- Your labelled images in two folders: `Open` and `Closed`

## 2. Put your images here

Copy your existing class folders into `raw_dataset`:

```text
Cognitive-Twin-CPU/
├── raw_dataset/
│   ├── Open/
│   │   ├── image001.png
│   │   └── ...
│   └── Closed/
│       ├── image001.png
│       └── ...
```

Folder names are case-insensitive. JPG/JPEG/PNG/BMP images are supported.
If your folders have different names, rename them to `Open` and `Closed`.

## 3. Create environment and install packages

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 4. Prepare the dataset

```powershell
python src\prepare_dataset.py --source raw_dataset --output dataset --seed 42
```

This creates a stratified 70% train / 15% validation / 15% test split.
It copies files into the project dataset folder and writes `dataset_summary.json`.

**Research caution:** If the source folders do not provide participant IDs or recording/session IDs, this script cannot guarantee participant-independent splitting. If multiple images of the same person/session occur in different splits, test performance may be optimistic. For a paper, use participant/group-based splitting whenever IDs are available and document the split method.

## 5. Smoke test first

Start with the small CNN and one epoch:

```powershell
python src\train.py --model cnn --epochs 1 --batch-size 16 --image-size 160
```

If that completes successfully, run a longer baseline:

```powershell
python src\train.py --model cnn --epochs 5 --batch-size 16 --image-size 160
```

Then train MobileNetV2 using frozen pretrained features:

```powershell
python src\train.py --model mobilenet --epochs 3 --batch-size 8 --image-size 160 --pretrained
```

`--pretrained` downloads ImageNet weights the first time and therefore requires internet access. If you are offline, omit `--pretrained`; the model will initialize randomly and may need more training.

CPU training time depends on your processor, image size and dataset size. Start with the smoke test. Do not assume an epoch will finish in a fixed time.

## 6. Evaluate

```powershell
python src\evaluate.py --model cnn
python src\evaluate.py --model mobilenet
```

Evaluation reports accuracy, balanced accuracy, precision, recall, F1 and (when calculable) ROC-AUC. It saves a confusion matrix and classification report in `results/`.

## 7. Predict one image

```powershell
python src\predict.py --model cnn --image "path\to\eye_image.png"
```

## 8. Launch the application

```powershell
streamlit run app\app.py
```

Choose a model that has already been trained. The app does not train models.

## 9. Research integrity

- Do not report example values as experimental results.
- Use the generated test-set metrics only after running evaluation.
- Report the exact dataset name, version, class counts, split strategy, image preprocessing, model settings and random seed.
- A closed-eye image is a visual indicator, not proof that a person is cognitively drowsy.
- Compare CNN and MobileNetV2 on the same test split.
- If using pretrained weights, state that clearly.
- Discuss class imbalance, subject leakage, lighting/device differences and generalization limitations.

## 10. Project structure

```text
Cognitive-Twin-CPU/
├── raw_dataset/                 # Place Open and Closed folders here
├── dataset/                     # Created by prepare_dataset.py
├── models/                      # Saved checkpoints
├── results/                     # Metrics and plots
├── src/
│   ├── data_utils.py
│   ├── model.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── app/
│   └── app.py
├── requirements.txt
└── README.md
```
