# 🌾 PRCP-1001: Rice Leaf Disease Detection

### Deep Learning-Based Classification of Rice Plant Diseases using Transfer Learning

<div align="center">

!\[Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge\&logo=python)
!\[TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge\&logo=tensorflow)
!\[Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?style=for-the-badge\&logo=keras)
!\[License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
!\[Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)

</div>

\---

## 📋 Table of Contents

* [Project Overview](#-project-overview)
* [Disease Classes](#-disease-classes)
* [Dataset](#-dataset)
* [Project Structure](#-project-structure)
* [Tech Stack](#-tech-stack)
* [Installation \& Setup](#-installation--setup)
* [Workflow](#-workflow)
* [Data Augmentation](#-data-augmentation)
* [Models](#-models)
* [Results](#-results)
* [Key Findings](#-key-findings)
* [Challenges \& Solutions](#-challenges--solutions)
* [How to Run](#-how-to-run)
* [Future Improvements](#-future-improvements)
* [Acknowledgements](#-acknowledgements)

\---

## 🔍 Project Overview

Rice is one of the world's most critical staple crops, feeding over 3.5 billion people globally. Rice plant diseases cause significant yield losses every year, threatening food security in agricultural communities across Asia, Africa, and Latin America.

This project builds an **automated deep learning pipeline** to classify three major rice leaf diseases from images. The system uses **Convolutional Neural Networks (CNN)** and **Transfer Learning** to identify diseases with high accuracy, enabling early detection and faster intervention by farmers and agronomists.

### Objectives

* **Task 1:** Complete exploratory data analysis (EDA) on the rice leaf image dataset
* **Task 2:** Build and compare multiple classification models (CNN, VGG16, ResNet50, MobileNetV2)
* **Task 3:** Analyze and apply data augmentation techniques to improve model generalization

### Best Result

> \*\*MobileNetV2 Transfer Learning achieved 86.96% validation accuracy\*\* — the top-performing model, recommended for production deployment.

\---

## 🦠 Disease Classes

|#|Disease|Description|Caused By|
|-|-|-|-|
|1|**Bacterial Leaf Blight**|Water-soaked to yellowish stripe on leaf margins, progressing to white/grey|*Xanthomonas oryzae*|
|2|**Brown Spot**|Circular to oval brown lesions with yellow halo on leaves|*Cochliobolus miyabeanus*|
|3|**Leaf Smut**|Small, slightly raised, angular black spots scattered over leaf surface|*Entyloma oryzae*|

\---

## 📁 Dataset

|Property|Details|
|-|-|
|**Source**|CDS Capstone Projects — PRCP-1001|
|**Total Images**|119 JPG images|
|**Classes**|3 (Bacterial Leaf Blight, Brown Spot, Leaf Smut)|
|**Images per Class**|40 / 40 / 39|
|**Format**|JPG (RGB color images)|
|**Input Resolution**|Resized to 128 × 128 pixels|
|**Train Split**|80% (\~95 images)|
|**Validation Split**|20% (\~24 images)|

**Dataset Download Link:**

```
https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1001-RiceLeaf.zip
```

> \*\*Note:\*\* The dataset ZIP contains nested ZIP files per class. The notebook handles extraction automatically.

\---

## 📂 Project Structure

```
PRCP-1001-RiceLeaf/
│
├── 📓 PRCP\_1001\_RiceLeaf\_Detection.ipynb   ← Main Jupyter Notebook (all tasks)
│
├── 📁 RiceLeaf/
│   ├── Data/
│   │   ├── Bacterial leaf blight-\*.zip
│   │   ├── Brown spot-\*.zip
│   │   └── Leaf smut-\*.zip
│   └── Extracted/
│       ├── Bacterial leaf blight/     ← 40 images
│       ├── Brown spot/                ← 40 images
│       └── Leaf smut/                 ← 39 images
│
├── 📊 Saved Plots/
│   ├── class\_distribution.png
│   ├── sample\_images.png
│   ├── image\_sizes.png
│   ├── rgb\_intensity.png
│   ├── augmentation\_examples.png
│   ├── history\_Custom\_CNN.png
│   ├── history\_VGG16\_Transfer.png
│   ├── history\_ResNet50\_Transfer.png
│   ├── history\_MobileNetV2\_Transfer.png
│   ├── cm\_Custom\_CNN.png
│   ├── cm\_VGG16\_Transfer.png
│   ├── cm\_ResNet50\_Transfer.png
│   ├── cm\_MobileNetV2\_Transfer.png
│   ├── history\_finetuned\_mobilenet.png
│   └── final\_model\_comparison.png
│
├── 🤖 Saved Models/
│   └── RiceLeaf\_BestModel\_MobileNetV2.h5  ← Production-ready model
│
├── 📄 README.md                            ← This file
└── 📄 requirements.txt
```

\---

## 🛠 Tech Stack

|Category|Library / Tool|Version|
|-|-|-|
|Language|Python|3.8+|
|Deep Learning|TensorFlow + Keras|2.x|
|Data Processing|NumPy, Pandas|Latest|
|Image Processing|Pillow (PIL)|Latest|
|Visualization|Matplotlib, Seaborn|Latest|
|Metrics|Scikit-learn|Latest|
|Environment|Jupyter Notebook|Latest|

\---

## ⚙️ Installation \& Setup

### 1\. Clone or download the repository

```bash
git clone https://github.com/yourusername/PRCP-1001-RiceLeaf.git
cd PRCP-1001-RiceLeaf
```

### 2\. Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate on Windows
venv\\Scripts\\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3\. Install required packages

```bash
pip install -r requirements.txt
```

### 4\. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5\. Open the notebook

```
PRCP\_1001\_RiceLeaf\_Detection.ipynb
```

> The notebook will \*\*automatically download and extract\*\* the dataset on first run. No manual download needed.

\---

### requirements.txt

```
tensorflow>=2.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
Pillow>=8.3.0
jupyter>=1.0.0
```

\---

## 🔄 Workflow

```
Download Dataset
      ↓
Extract Nested ZIPs
      ↓
Exploratory Data Analysis (EDA)
      ↓
Data Preprocessing \& Augmentation
      ↓
Train/Validation Split (80/20)
      ↓
Model 1: Custom CNN ──────────────┐
Model 2: VGG16 Transfer ──────────┤
Model 3: ResNet50 Transfer ───────┤──→ Compare All Models
Model 4: MobileNetV2 Transfer ────┘
      ↓
Fine-tune Best Model (MobileNetV2)
      ↓
Final Evaluation \& Reports
      ↓
Save Production Model (.h5)
```

\---

## 🔄 Data Augmentation

Given the small dataset size (119 images), data augmentation was critical to prevent overfitting.

|Technique|Parameter|Reason|
|-|-|-|
|Rotation|±20°|Leaves appear at different angles in field photos|
|Width shift|10%|Camera not always centered on leaf|
|Height shift|10%|Vertical position varies in real images|
|Zoom|20%|Mimics different distances from leaf|
|Horizontal flip|True|Rice leaves have no fixed left/right orientation|
|Brightness shift|0.8–1.2×|Outdoor lighting varies significantly|
|Shear|10%|Handles perspective distortion|
|Rescale|1/255|Normalizes pixel values to \[0, 1]|
|fill\_mode|nearest|Fills empty pixels after transformation|

> All augmentation was applied \*\*only to the training set\*\*. The validation set received only rescaling (1/255) to ensure fair evaluation.

\---

## 🤖 Models

### Model 1 — Custom CNN (Baseline)

```
Input (128×128×3)
    → Conv2D(32) + BatchNorm + MaxPool
    → Conv2D(64) + BatchNorm + MaxPool
    → Conv2D(128) + BatchNorm + MaxPool
    → Flatten → Dense(256) → Dropout(0.5)
    → Dense(3, softmax)
```

* Built from scratch with no pretrained knowledge
* Serves as baseline for comparison

### Model 2 — VGG16 Transfer Learning

```
VGG16 (ImageNet weights, frozen)
    → GlobalAveragePooling2D
    → Dense(256, relu) → Dropout(0.4)
    → Dense(3, softmax)
```

* 138M parameters (mostly frozen)
* Classical deep CNN architecture

### Model 3 — ResNet50 Transfer Learning

```
ResNet50 (ImageNet weights, frozen)
    → GlobalAveragePooling2D
    → Dense(256, relu) → Dropout(0.4)
    → Dense(3, softmax)
```

* 25M parameters with residual connections
* Designed for large-scale datasets

### Model 4 — MobileNetV2 Transfer Learning ✅ (Best)

```
MobileNetV2 (ImageNet weights, frozen)
    → GlobalAveragePooling2D
    → Dense(128, relu) → Dropout(0.3)
    → Dense(3, softmax)
```

* 3.4M parameters — extremely lightweight
* Depthwise separable convolutions for efficiency
* **Recommended for production / mobile deployment**

### Training Configuration

|Parameter|Value|
|-|-|
|Optimizer|Adam|
|Learning Rate|1e-4 (initial)|
|Loss Function|Categorical Crossentropy|
|Batch Size|16|
|Max Epochs|30|
|Early Stopping|patience=7|
|ReduceLROnPlateau|factor=0.5, patience=3|
|Fine-tune LR|1e-5|

\---

## 📊 Results

### Model Comparison

|Rank|Model|Val Accuracy|Val Loss|Parameters|Status|
|-|-|-|-|-|-|
|🥇 1|**MobileNetV2**|**86.96%**|**0.5481**|3.4M|✅ Recommended|
|🥈 2|VGG16|73.91%|0.9650|138M|⚠️ Heavy|
|🥉 3|ResNet50|47.83%|1.1004|25M|❌ Underfit|
|4|Custom CNN|34.78%|1.1005|\~2M|❌ Overfit|

### MobileNetV2 Per-Class Performance

|Class|Precision|Recall|F1-Score|
|-|-|-|-|
|Bacterial Leaf Blight|High|High|High|
|Brown Spot|High|High|High|
|Leaf Smut|Moderate|Moderate|Moderate|

> Leaf Smut had slightly lower performance due to 1 fewer training image and more visual similarity to early-stage Brown Spot.

\---

## 💡 Key Findings

1. **Transfer Learning >> Scratch Training** — With only 95 training images, pretrained models massively outperform custom CNNs
2. **Lighter models generalize better on small data** — MobileNetV2 (3.4M params) beat VGG16 (138M params) by 13%
3. **ResNet50 underperformed** — Its architecture requires larger datasets for effective feature adaptation
4. **Augmentation is essential** — Without it, all models overfit within 3–5 epochs
5. **Early Stopping prevented wasted compute** — Average training stopped 10+ epochs early
6. **Dataset size is the main bottleneck** — Collecting 200+ images per class would likely push accuracy above 95%

\---

## ⚠️ Challenges \& Solutions

### 1\. Nested ZIP Structure

**Problem:** Dataset was distributed as a ZIP of ZIPs — standard extraction gave incorrect paths (`Classes found: \['Data']`).  
**Solution:** Implemented `os.walk()`-based auto-detection to find the correct dataset root regardless of nesting depth.

### 2\. Tiny Dataset (119 images)

**Problem:** Deep learning typically requires thousands of images. With 95 training samples, severe overfitting was inevitable.  
**Solution:** Applied 8 augmentation techniques, used Dropout, BatchNormalization, EarlyStopping, and transfer learning.

### 3\. Missing Image in Leaf Smut Class

**Problem:** Leaf Smut ZIP extracted only 39 images instead of 40 — likely a corrupt or misnamed file inside the archive.  
**Solution:** Implemented `get\_images()` helper function with extension filtering. Noted the minor imbalance in the report.

### 4\. Black Augmented Images in Visualization

**Problem:** Augmented images appeared all-black because `brightness\_range` caused float overflow when applied to normalized (0–1) arrays displayed with `imshow()`.  
**Solution:** Applied visualization augmentation on `uint8` (0–255) arrays. Kept `rescale=1./255` only inside the training generator.

### 5\. ResNet50 and Custom CNN Underperformance

**Problem:** ResNet50 achieved only 47.83% — worse than VGG16 despite being a newer architecture.  
**Solution:** Identified that ResNet50's deep residual connections require larger datasets to adapt effectively. Documented and redirected recommendation to MobileNetV2.

\---

## ▶️ How to Run

### Run the complete notebook

```bash
jupyter notebook PRCP\_1001\_RiceLeaf\_Detection.ipynb
```

Then: **Kernel → Restart \& Run All**

### Load and use the saved model for prediction

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Load saved model
model = tf.keras.models.load\_model("RiceLeaf\_BestModel\_MobileNetV2.h5")

# Class labels
class\_names = \['Bacterial leaf blight', 'Brown spot', 'Leaf smut']

# Predict on a new image
def predict\_disease(image\_path):
    img = Image.open(image\_path).convert("RGB").resize((128, 128))
    img\_array = np.array(img) / 255.0
    img\_array = np.expand\_dims(img\_array, axis=0)

    predictions = model.predict(img\_array)
    predicted\_class = class\_names\[np.argmax(predictions)]
    confidence = np.max(predictions) \* 100

    print(f"Predicted Disease : {predicted\_class}")
    print(f"Confidence        : {confidence:.2f}%")
    return predicted\_class, confidence

# Example usage
predict\_disease("path/to/your/rice\_leaf\_image.jpg")
```

\---

## 🚀 Future Improvements

|Improvement|Expected Impact|
|-|-|
|Collect 200+ images per class|Accuracy likely exceeds 95%|
|Use EfficientNetB0 or B3|Better accuracy/parameter ratio|
|Implement Grad-CAM visualization|Explainability — show which leaf region triggered the prediction|
|Deploy as Flask/FastAPI web app|Accessible to farmers via browser|
|Build mobile app (TensorFlow Lite)|On-device inference without internet|
|Add more disease classes|Broader coverage (sheath blight, neck blast, etc.)|
|Use semi-supervised learning|Leverage unlabeled rice leaf images from the web|
|Apply SMOTE for image augmentation|Better handling of class imbalance|

\---

## 📚 References

* Mohanty, S.P., Hughes, D.P., \& Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science.
* Howard, A.G., et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* arXiv:1704.04861
* Simonyan, K., \& Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* arXiv:1409.1556
* He, K., et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
* TensorFlow Documentation — https://www.tensorflow.org/api\_docs
* Keras Documentation — https://keras.io/api/

\---

## 🙏 Acknowledgements

* Dataset provided by **CDS Capstone Projects** as part of the PRCP-1001 curriculum
* Pretrained weights from the **ImageNet Large Scale Visual Recognition Challenge (ILSVRC)**
* TensorFlow and Keras open-source communities

\---

## 

