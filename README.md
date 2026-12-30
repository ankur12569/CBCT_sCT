# CBCT-to-Synthetic CT Generation Using Deep Learning

## 1. Project Overview

This project aims to develop a deep learning-based framework for generating **Synthetic Computed Tomography (sCT)** images from Cone-Beam Computed Tomography (CBCT) images.

The primary objective is to improve CBCT image quality and CT-number accuracy for applications in image-guided radiotherapy (IGRT) and adaptive radiotherapy.

A 3D deep learning model, initially based on a **3D Residual U-Net**, will be developed using paired Planning CT and CBCT datasets. The generated synthetic CT images will be evaluated against Planning CT images using quantitative image-quality metrics and dosimetric validation.

The project will initially focus on three treatment sites:

- Prostate
- Cervix
- Head and Neck

The framework will be developed using Python and PyTorch, with model training performed using GPU resources available through Kaggle Notebooks.

---

## 2. Research Objectives

The main objectives are:

1. Develop a deep learning model to generate synthetic CT images from CBCT.
2. Improve CBCT intensity accuracy and reduce imaging artefacts.
3. Preserve anatomical structures and spatial information.
4. Evaluate synthetic CT image quality against Planning CT.
5. Investigate the feasibility of using synthetic CT for dose calculation.
6. Perform dosimetric validation using treatment plans, dose distributions and structure sets.
7. Develop a reusable framework that can accommodate multiple treatment sites.

---

## 3. Proposed Methodology

The project follows the workflow below:

```text
Original DICOM Dataset
        |
        v
DICOM Audit and Identification
        |
        v
DICOM Reading and 3D Volume Construction
        |
        v
Image Preprocessing
        |
        +---- HU / Intensity Analysis
        |
        +---- Orientation Standardization
        |
        +---- Resampling
        |
        +---- Image Registration
        |
        +---- Normalization
        |
        v
Paired Dataset Generation
        |
        v
Patient-wise Dataset Splitting
        |
        v
3D Residual U-Net Training
        |
        v
Synthetic CT Generation
        |
        v
Image Quality Evaluation
        |
        v
DICOM Export
        |
        v
Dosimetric Validation
        |
        v
Statistical Analysis and Reporting
```

### 3.1 Dataset Preparation

The dataset will contain paired Planning CT and CBCT acquisitions.

Each patient may have multiple CBCT acquisitions. All acquisitions belonging to the same patient must remain in the same dataset split to prevent data leakage.

The dataset will be divided into:

- Training dataset
- Validation dataset
- Independent test dataset

### 3.2 Image Preprocessing

Preprocessing will include:

- DICOM metadata extraction.
- DICOM series identification.
- 3D volume construction.
- CT intensity and HU conversion where calibration permits.
- Image orientation standardization.
- Voxel-spacing standardization.
- Rigid and deformable image registration.
- Intensity normalization.
- Body-region extraction.
- 3D patch extraction.

Registration-derived Planning CT images will be assessed for anatomical accuracy before being used as training targets. Original DICOM data will remain unchanged.

### 3.3 Deep Learning Model

The initial model architecture will be a **3D Residual U-Net**.

The model will learn a mapping between CBCT input volumes and corresponding Planning CT intensity distributions.

Proposed implementation:

- Framework: PyTorch
- Medical imaging framework: MONAI
- Architecture: 3D Residual U-Net
- Initial loss function: Mean Absolute Error (MAE)
- Training approach: 3D patch-based training
- Hardware: GPU through Kaggle Notebooks

A standard 3D U-Net may also be implemented for comparative evaluation.

### 3.4 Synthetic CT Generation

After training, the model will process previously unseen CBCT volumes.

Sliding-window inference will be used when complete 3D volumes exceed available GPU memory.

Predicted patches will be reconstructed into complete 3D synthetic CT volumes.

### 3.5 Image Quality Evaluation

Synthetic CT images will be compared against the corresponding reference Planning CT images.

Proposed evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Regional HU analysis
- Bland–Altman analysis

### 3.6 Dosimetric Validation

Dosimetric evaluation will investigate whether synthetic CT can support accurate radiotherapy dose calculation.

The same RTPLAN and relevant structures will be used for dose recalculation on the synthetic CT, with consistent calculation settings wherever possible.

Evaluation parameters may include:

**Target volumes (PTV):**
- D95%
- D98%
- D2%
- Mean dose
- V95%

**Organs at Risk (OAR):**
- Mean dose
- Maximum dose
- Relevant volume-dose parameters

Additional analysis:

- Dose difference maps
- Dose-volume histogram (DVH) comparison
- Gamma analysis
- Statistical comparison of dosimetric parameters

---

## 4. Project Directory Structure

```text
CBCT_to_Synthetic_CT/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── checkpoints/
│
├── configs/
│   ├── data_config.json
│   ├── model_config.json
│   ├── training_config.json
│   └── evaluation_config.json
│
├── data/
│   ├── raw/
│   │   ├── Prostate/
│   │   ├── Cervix/
│   │   └── Head_Neck/
│   │
│   ├── intermediate/
│   │   ├── converted_volumes/
│   │   ├── registered_volumes/
│   │   ├── resampled_volumes/
│   │   └── training_patches/
│   │
│   ├── processed/
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   │
│   └── metadata/
│       ├── dataset_inventory.csv
│       ├── dataset_split.csv
│       ├── image_pairs.csv
│       ├── patient_metadata.csv
│       └── registration_metadata.csv
│
├── notebooks/
│   ├── 01_DICOM_Audit.ipynb
│   ├── 02_DICOM_Visualization.ipynb
│   ├── 03_HU_Conversion.ipynb
│   ├── 04_Image_Registration.ipynb
│   ├── 05_Image_Preprocessing.ipynb
│   ├── 06_Dataset_Generation.ipynb
│   ├── 07_3D_UNet_Training.ipynb
│   ├── 08_Model_Validation.ipynb
│   ├── 09_Synthetic_CT_Generation.ipynb
│   ├── 10_DICOM_Export.ipynb
│   └── 11_Dosimetric_Evaluation.ipynb
│
├── outputs/
│   ├── dicom/
│   ├── dose/
│   ├── figures/
│   ├── reports/
│   ├── synthetic_ct/
│   └── tables/
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   ├── dicom_export/
│   └── visualization/
│
└── tests/
    ├── test_dicom_reader.py
    ├── test_hu_conversion.py
    ├── test_model.py
    └── test_registration.py
```

---

## 5. Directory Description

### `checkpoints/`

Stores trained model weights and training checkpoints.

Examples:
- Best validation model.
- Latest training checkpoint.
- Model weights for different treatment sites.

### `configs/`

Contains JSON configuration files controlling the project.

| File | Purpose |
|---|---|
| `data_config.json` | Dataset paths and preprocessing settings |
| `model_config.json` | Model architecture and parameters |
| `training_config.json` | Training settings and hyperparameters |
| `evaluation_config.json` | Evaluation metrics and parameters |

### `data/`

Contains all research datasets.

| Directory | Purpose |
|---|---|
| `raw/` | Original DICOM data |
| `intermediate/` | Temporary converted and processed volumes |
| `processed/` | Model-ready datasets |
| `metadata/` | Dataset inventory, patient mapping and registration records |

**Important:** Original DICOM files in `data/raw/` must never be overwritten.

### `notebooks/`

Contains Jupyter Notebooks for interactive experimentation, visualization and analysis.

### `outputs/`

Stores all generated results, including synthetic CT images, DICOM exports, dose calculations, figures and reports.

### `src/`

Contains the reusable Python implementation.

| Module | Responsibility |
|---|---|
| `data/` | DICOM reading, auditing and dataset loading |
| `preprocessing/` | Image preprocessing and registration |
| `models/` | Deep learning architectures |
| `training/` | Model training and validation |
| `inference/` | Synthetic CT generation |
| `evaluation/` | Image and dosimetric evaluation |
| `dicom_export/` | Synthetic CT DICOM generation and validation |
| `visualization/` | Image, dose and DVH visualization |

### `tests/`

Contains automated tests to verify individual modules and prevent implementation errors.

---

## 6. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Medical imaging framework | MONAI |
| DICOM processing | pydicom |
| Image processing | SimpleITK |
| Numerical computation | NumPy, SciPy |
| Data management | pandas |
| Visualization | Matplotlib |
| Statistical analysis | SciPy, statsmodels |
| Development environment | Jupyter Notebook |
| GPU training | Kaggle Notebooks |
| Version control | Git |

Additional libraries may be introduced as the project develops.

---

## 7. Development Roadmap

The project will be implemented in the following stages.

| Stage | Task | Status |
|---|---|---|
| 1 | Project structure and configuration | Prepared |
| 2 | DICOM dataset audit | Pending |
| 3 | DICOM reading and volume construction | Pending |
| 4 | Image visualization and verification | Pending |
| 5 | HU/intensity analysis | Pending |
| 6 | Image registration | Pending |
| 7 | Image preprocessing | Pending |
| 8 | Dataset generation and splitting | Pending |
| 9 | 3D Residual U-Net implementation | Pending |
| 10 | Model training | Pending |
| 11 | Synthetic CT generation | Pending |
| 12 | Image quality evaluation | Pending |
| 13 | DICOM export | Pending |
| 14 | Dosimetric validation | Pending |
| 15 | Statistical analysis and reporting | Pending |

---

## 8. Important Research Considerations

### Data Integrity

- Preserve original Planning CT and CBCT DICOM files.
- Maintain patient and study identifiers consistently within the secured research environment.
- Record all image transformations and preprocessing operations.
- Validate image geometry after each processing stage.

### Registration

Planning CT and CBCT may represent different anatomical states because of patient positioning, organ filling, weight changes and treatment-related anatomical changes.

Registration does not guarantee that Planning CT represents the actual anatomy at CBCT acquisition.

Registration quality must therefore be evaluated before using registered Planning CT as a training reference.

### CBCT Intensity Calibration

CBCT intensity values are not automatically equivalent to calibrated CT Hounsfield Units.

The intensity conversion and calibration process must be investigated before performing quantitative HU analysis or dose calculation.

### Data Splitting

All CBCT acquisitions from one patient must remain in a single training, validation or test group.

The independent test dataset must not be used for model selection or hyperparameter tuning.

### Patient Data Privacy

Clinical DICOM data must be appropriately de-identified before external processing.

Before uploading data to Kaggle, verify institutional authorization, data protection requirements and the platform's applicable privacy and security arrangements.

### Dosimetric Validation

Dose comparison must use consistent treatment plans, structures, dose calculation algorithms, calculation settings and dose grids wherever possible.

Dosimetric accuracy must be independently established; good image similarity alone does not establish clinical suitability.

---

## 9. Current Development Priority

The first implementation task is:

**DICOM Dataset Audit**

Python module:

```text
src/data/dicom_audit.py
```

Expected output:

```text
data/metadata/dataset_inventory.csv
```

The audit will identify and record:

- Patient and study information.
- Series descriptions.
- Modality and image type.
- Planning CT and CBCT candidates.
- Image dimensions and voxel spacing.
- Frame of Reference UID.
- Acquisition information.
- DICOM series identifiers.
- RTPLAN, RTDOSE and RTSTRUCT instances.

This inventory will form the basis for all subsequent dataset preparation and processing.

---

## 10. Project Goal

The final goal is to develop and evaluate a reproducible deep learning pipeline capable of generating synthetic CT images from CBCT acquisitions across multiple radiotherapy treatment sites.

The framework will investigate both image-quality improvement and dosimetric accuracy, with the ultimate research objective of assessing the feasibility of synthetic CT for adaptive radiotherapy applications.

**Note:** This is a research and development project. Generated synthetic CT images and associated dose calculations must undergo appropriate technical and clinical validation before any clinical use.