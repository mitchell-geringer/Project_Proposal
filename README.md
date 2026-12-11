# 1. Research Question
Can a convolutional neural network trained from scratch on 2D brain MRI slices predict tumor subtype (glioma, meningioma, pituitary tumor, or no tumor) better than a multinomial logistic regression classifier trained on PCA-reduced pixel intensities, measured by macro-averaged F1 score?

# 2. Motivation
Identifying whether a brain scan shows no tumor or one of three common tumor types—each requiring vastly different medical care, from routine monitoring to urgent surgery—is a vital diagnostic step where speed and accuracy directly affect patient outcomes. Scientifically, testing a neural network against a simpler, compressed-pixel baseline reveals whether reliably spotting these tumors requires recognizing fine-grained shapes and local tissue patterns, or if broad brightness differences across the scan are enough. In practice, doctors, hospitals, and clinics with limited specialist access could use these findings to build automated screening tools that flag urgent scans faster and offer a reliable second opinion alongside human experts.

# 3. Data
* **Source & Link:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Version 2, CC BY 4.0) curated on Kaggle by Masoud Nickparvar, combining and deduplicating scans from the **Figshare**, **SARTAJ**, and **Br35H** archives.
* **Acquisition:** Downloaded programmatically (~156 MB) with no approval delay via `kagglehub` (`masoudnickparvar/brain-tumor-mri-dataset`) using `get_data.py`.
* **Size & Split:** **7,200** total 2D human brain MRI images pre-split into **5,600 training images** (77.8%) and **1,600 testing images** (22.2%) across four balanced classes:

| Class | Training Images | Testing Images | Total |
| :--- | :---: | :---: | :---: |
| `glioma` | 1,400 | 400 | 1,800 |
| `meningioma` | 1,400 | 400 | 1,800 |
| `pituitary` | 1,400 | 400 | 1,800 |
| `notumor` | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

* **Time Span:** Cross-sectional static snapshots (no patient scan dates recorded). Underlying source archives were collected between **2015 and 2020** and compiled on Kaggle in **2022** (updated to v2 afterward).
* **Input Features:** 2D brain MRI slices (JPEG format across axial, coronal, and sagittal views, predominantly T1-weighted contrast-enhanced) with varying native resolutions (e.g., `512 × 512` down to `224 × 224`).
  * *Baseline Model:* Grayscale images downsampled to `32 × 32` (`1,024` normalized pixel intensities) and projected onto the top $k$ principal components via PCA.
  * *CNN Model:* RGB tensors resized to `224 × 224 × 3` (`150,528` pixel values).
* **Target Variable:** Categorical tumor diagnosis with **4 mutually exclusive classes**: `glioma`, `meningioma`, `pituitary`, and `notumor`.

### Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download the dataset into `data/`:**
   ```bash
   python get_data.py
   ```
3. **Explore the dataset:**
   Open `data_check.ipynb` to inspect class counts, image resolutions, and sample scans.

### Project Structure
```text
Project_Proposal/
├── .gitignore
├── README.md
├── requirements.txt
├── environment.yml
├── get_data.py
├── data_check.ipynb
└── data/               # Created automatically by get_data.py (ignored by Git)
    ├── Training/
    └── Testing/
```

# 4. The ML Task
* **Task Type:** Supervised **multi-class classification** across 4 mutually exclusive diagnostic categories (`glioma`, `meningioma`, `pituitary`, `notumor`).
* **Unit of Observation (One Sample):** A single 2D human brain MRI scan slice (`H × W` grayscale or RGB image).
* **Model Input ($X$):**
  * *PCA + Logistic Regression Baseline:* A 1D vector of $k$ principal component scores (e.g., 50–100 numerical features) extracted from a `32 × 32` downsampled, normalized grayscale pixel grid (`1,024` raw pixel intensities).
  * *Convolutional Neural Network (CNN):* A standardized `224 × 224 × 3` normalized pixel tensor (`150,528` input values per scan).
* **Model Output ($\hat{y}$):** A predicted probability distribution over the 4 tumor classes $[P(\text{glioma}), P(\text{meningioma}), P(\text{pituitary}), P(\text{notumor})]$, mapped to a single predicted diagnostic label via $\arg\max$.

# 5. Approach

* **Baseline Model:**
  * **PCA + Multinomial Logistic Regression:** Convert images to grayscale, downsample to `32 × 32` (`1,024` normalized pixel intensities), standardize, and project onto the top $k$ principal components (e.g., 50–100 components capturing ~90% of variance) before fitting a linear multinomial logistic regression classifier. Because brain scans are roughly centered, these principal components capture coarse spatial templates—such as bright clusters near the center-bottom (typical of pituitary tumors), along the outer skull lining (typical of meningiomas), or asymmetric masses deep inside the brain (typical of gliomas)—testing how accurately a blurry, aligned template match can separate tumor types before introducing deep learning.

* **Candidate Model:**
  * **Convolutional Neural Network (CNN):** Train a multi-block convolutional neural network on `224 × 224` brain MRI scans with standard data augmentation (random horizontal flips and slight rotations) to learn localized 2D spatial filters (edges, textures, and irregular tumor boundaries) that remain effective even when tumor size, angle, or position varies across patients.

* **Data Splitting Strategy:**
  * **Train / Validation / Test Structure:** Preserve the dataset's official **1,600-image `Testing` set** (400 per class) strictly as a final held-out benchmark, and partition the **5,600-image `Training` set** using a **stratified 80/20 split** (4,480 train / 1,120 validation, maintaining exact 25% class proportions across all 4 labels) for hyperparameter tuning and model selection.

* **Evaluation Metrics:**
  * **Primary Metric — Macro-Averaged F1 Score:** Compute the unweighted mean of per-class F1 scores across `glioma`, `meningioma`, `pituitary`, and `notumor`, ensuring strong performance requires balanced precision and recall across every subtype rather than excelling on easy classes alone.
  * **Secondary Diagnostics:** Per-class **recall (sensitivity)**—especially for malignant `glioma`, where false negatives carry the highest clinical risk—alongside a **4 × 4 confusion matrix** to identify which tumor subtypes are most frequently confused.

# 6. Data Check
* **See notebook**

# 7. Risks

### Key Risks & Mitigations
* **Data Leakage from Multi-Slice or Near-Duplicate Scans:** Because this dataset merges three public MRI archives without patient IDs, multiple adjacent 2D slices from the same patient—or slightly cropped copies—could appear across both `Training` and `Testing` splits, inflating test F1 scores.
  * *Mitigation:* Run perceptual hashing (`imagehash`) during exploratory analysis to flag and remove exact or near-duplicate scans across splits before model evaluation.
* **Domain & Scanner Artifacts (Shortcut Learning):** Because `notumor` scans come largely from the Br35H archive while tumor scans draw heavily from Figshare and SARTAJ, a model could learn scanner background intensity, framing borders, or image resolution differences rather than actual tumor tissue.
  * *Mitigation:* Standardize all images to a uniform resolution and intensity scale, inspect misclassified scans and saliency/feature maps, and report performance across both raw and intensity-normalized inputs.
* **CNN Overfitting or Compute Bottlenecks:** Training a deep convolutional neural network from scratch on 4,480 training images (`224 × 224`) risks overfitting to training noise or running slowly on local CPU/Mac hardware.
  * *Mitigation:* Use a compact 3- to 4-block CNN architecture with dropout, weight decay, data augmentation (random horizontal flips and minor rotations), and early stopping on the validation split.

### Fallback Plan (Minimum Viable Scope)
If training a full-resolution (`224 × 224`) CNN proves too slow on local hardware or overfits despite regularization, the fallback scope is to:
1. Downsample inputs to `64 × 64` grayscale images to cut memory and training time by more than 10×.
2. Compare a compact **2- to 3-block CNN** directly against **regularized Multinomial Logistic Regression (with and without PCA)** across a clean, deduplicated stratified split.
3. Focus the final analysis on an error breakdown (confusion matrix and per-class recall) showing specifically which tumor subtypes benefit from local spatial convolutions over global PCA features.

# 8. Timeline

## 10-Week Project Timeline
* **Week 1:** Complete exploratory data analysis in `data_check.ipynb` to verify class balance, image resolutions, missing values, and near-duplicate scans across splits.
* **Week 2:** Build the preprocessing pipeline and create a stratified 80/20 train/validation split from the 5,600-image `Training` set while keeping the 1,600-image `Testing` set untouched.
* **Week 3:** Train and evaluate the `32 × 32` grayscale PCA + Multinomial Logistic Regression baseline model on the validation split to establish a benchmark macro-averaged F1 score.
* **Week 4:** Implement and train an initial custom 3-block Convolutional Neural Network (CNN) on `224 × 224` standardized scans.
* **Week 5:** Tune CNN architecture depth, learning rate, dropout, and data augmentation (random flips and slight rotations) using validation macro-F1.
* **Week 6:** Perform error analysis on the validation set using confusion matrices, per-class glioma recall, and misclassified scan inspections across raw and intensity-normalized inputs.
* **Week 7:** Conduct targeted model refinements and ablation checks (varying PCA component counts and CNN regularization) driven by validation error analysis before locking all final hyperparameters.
* **Week 8:** Run the final, single evaluation of both the locked PCA baseline and tuned CNN on the held-out `Testing` set to measure generalization on unseen data.
* **Week 9:** Polish notebooks, refactor reusable preprocessing and training scripts, and ensure full end-to-end reproducibility.
* **Week 10:** Write the final technical report and presentation summarizing results.