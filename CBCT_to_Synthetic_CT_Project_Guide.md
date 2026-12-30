# CBCT-to-Synthetic CT Project

## Project Architecture, Folder Structure, and Workflow Guide

**Project root:** `D:\Projects\CBCT_to_sCT\CBCT_to_Synthetic_CT`

This document explains the purpose of each folder and Python file, how
data moves through the project, and the recommended development order.
Keep it in the project root so it can be used as a reference throughout
development.

------------------------------------------------------------------------

## 1. Project overview

The goal is to develop and evaluate a deep-learning system that
generates a synthetic CT (sCT) from cone-beam CT (CBCT), then validates
the generated images and their dosimetric impact.

The initial treatment sites are:

-   Prostate
-   Cervix
-   Head and Neck

The dataset is expected to contain paired Planning CT and CBCT
examinations. Each patient may have multiple CBCT acquisitions.

### High-level workflow

``` text
Original DICOM data
       |
       v
DICOM audit and series identification
       |
       v
DICOM reading and 3D volume construction
       |
       v
Preprocessing
  - Intensity/HU assessment
  - Orientation standardization
  - Resampling
  - Registration
  - Normalization
       |
       v
Patient-wise dataset split and patch generation
       |
       v
3D deep-learning model training
       |
       v
CBCT-only model inference
       |
       v
Synthetic CT generation and DICOM export
       |
       v
Image-quality evaluation
       |
       v
Independent dose recalculation and dosimetric evaluation
       |
       v
Figures, tables, and research reports
```

**Important:** Registration-assisted Planning CT may be used as a
training target when registration quality is acceptable. However,
registration does not guarantee that the Planning CT represents the
patient's anatomy at the later CBCT acquisition. The final model should
be evaluated for preservation of the anatomy visible on the CBCT.

------------------------------------------------------------------------

## 2. Root directory

``` text
CBCT_to_Synthetic_CT/
│
├── .gitignore
├── README.md
├── requirements.txt
├── checkpoints/
├── configs/
├── data/
├── notebooks/
├── outputs/
├── src/
└── tests/
```

  -----------------------------------------------------------------------
  Item                                Purpose
  ----------------------------------- -----------------------------------
  `.gitignore`                        Prevents selected files, patient
                                      data, temporary files, and large
                                      model weights from being committed
                                      to Git.

  `README.md`                         Main project introduction, setup
                                      instructions, workflow, and usage
                                      documentation.

  `requirements.txt`                  List of Python packages required by
                                      the project.

  `checkpoints/`                      Saved model weights and training
                                      checkpoints.

  `configs/`                          JSON configuration files
                                      controlling the experiments.

  `data/`                             Original, intermediate, processed,
                                      and metadata files.

  `notebooks/`                        Interactive notebooks for
                                      exploration, experiments, and
                                      visualization.

  `outputs/`                          Final generated images, DICOM
                                      files, figures, tables, and
                                      reports.

  `src/`                              Reusable Python source code
                                      implementing the project.

  `tests/`                            Automated tests for important
                                      modules.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 3. Configuration files --- `configs/`

All configuration files use **JSON**, not YAML. Their purpose is to keep
experiment settings separate from the Python implementation.

``` text
configs/
├── data_config.json
├── evaluation_config.json
├── model_config.json
└── training_config.json
```

  --------------------------------------------------------------------------
  File                       Purpose                 Examples of settings
  -------------------------- ----------------------- -----------------------
  `data_config.json`         Defines dataset         Data paths, treatment
                             locations and           sites, target spacing,
                             preprocessing settings. intensity range, patch
                                                     size, split file.

  `model_config.json`        Defines the             Model name,
                             neural-network          input/output channels,
                             architecture.           feature sizes, number
                                                     of levels, residual
                                                     blocks.

  `training_config.json`     Defines training        Epochs, batch size,
                             settings.               learning rate,
                                                     optimizer, loss
                                                     function, mixed
                                                     precision, checkpoint
                                                     frequency.

  `evaluation_config.json`   Defines image and       Metrics, evaluation
                             dosimetric evaluation   regions, dose
                             settings.               comparison criteria,
                                                     gamma settings.
  --------------------------------------------------------------------------

Change experiment parameters in these JSON files whenever possible
instead of hard-coding them in Python files.

------------------------------------------------------------------------

## 4. Dataset organization --- `data/`

``` text
data/
├── raw/
│   ├── Prostate/
│   ├── Cervix/
│   └── Head_Neck/
│
├── intermediate/
│   ├── converted_volumes/
│   ├── registered_volumes/
│   ├── resampled_volumes/
│   └── training_patches/
│
├── processed/
│   ├── train/
│   ├── validation/
│   └── test/
│
└── metadata/
    ├── dataset_inventory.csv
    ├── dataset_split.csv
    ├── image_pairs.csv
    ├── patient_metadata.csv
    └── registration_metadata.csv
```

### 4.1 `data/raw/` --- original DICOM data

This folder contains the original clinical/research DICOM files. Treat
it as read-only. Do not overwrite original DICOM files during
preprocessing.

Example patient organization:

``` text
data/raw/Prostate/Patient_001/
│
├── Planning_CT/
│   └── Original Planning CT DICOM files
│
├── CBCT/
│   ├── CBCT_001/
│   │   └── DICOM files for acquisition 1
│   ├── CBCT_002/
│   │   └── DICOM files for acquisition 2
│   └── CBCT_003/
│       └── DICOM files for acquisition 3
│
├── Registration/
│   ├── Rigid/
│   └── Deformable/
│
├── RTPLAN/
├── RTDOSE/
└── RTSTRUCT/
```

  -----------------------------------------------------------------------
  Folder                              Contents and purpose
  ----------------------------------- -----------------------------------
  `Planning_CT/`                      Original planning CT series.

  `CBCT/`                             CBCT acquisitions for the patient.
                                      Create one subfolder per
                                      acquisition, such as `CBCT_001`.

  `Registration/Rigid/`               Rigid registration results and
                                      transformation information, where
                                      exported and supported.

  `Registration/Deformable/`          Deformable registration results and
                                      deformation information, where
                                      exported and supported.

  `RTPLAN/`                           Radiotherapy plan DICOM objects.

  `RTDOSE/`                           Dose DICOM objects associated with
                                      the plan.

  `RTSTRUCT/`                         Structure sets containing target
                                      and organ-at-risk contours.
  -----------------------------------------------------------------------

The same patient-folder convention should be used for Prostate, Cervix,
and Head & Neck.

**Registration note:** Do not assume that every Eclipse version or
export workflow can provide a reusable rigid or deformable registration
object. Verify the available export options and preserve transformation
provenance. A registered image alone may not contain enough information
to reconstruct the transformation.

### 4.2 `data/intermediate/` --- temporary processing data

  -----------------------------------------------------------------------
  Folder                              Purpose
  ----------------------------------- -----------------------------------
  `converted_volumes/`                3D volumes constructed from DICOM
                                      image series.

  `registered_volumes/`               Images after registration. Keep the
                                      original images separately.

  `resampled_volumes/`                Volumes resampled to a chosen voxel
                                      spacing and geometry.

  `training_patches/`                 Smaller 3D patches extracted from
                                      the prepared volumes.
  -----------------------------------------------------------------------

These files are intermediate products. They can generally be regenerated
from the original data and recorded configuration.

### 4.3 `data/processed/` --- model-ready dataset

``` text
data/processed/
├── train/
├── validation/
└── test/
```

  -----------------------------------------------------------------------
  Folder                              Purpose
  ----------------------------------- -----------------------------------
  `train/`                            Data used to update model weights.

  `validation/`                       Data used to monitor training and
                                      tune model settings.

  `test/`                             Held-out data used for final
                                      evaluation.
  -----------------------------------------------------------------------

**Prevent data leakage:** assign patients to splits, not individual CBCT
scans. All CBCT acquisitions belonging to one patient must remain in the
same split. Otherwise, scans from the same patient could appear in both
training and testing and make performance appear better than it really
is.

With an initial cohort of about 20 patients, a patient-wise split such
as 14 training, 3 validation, and 3 test patients may be considered as
an initial feasibility arrangement. The final split should be decided
based on the dataset and documented in `dataset_split.csv`. Multiple
scans from one patient do not count as independent patients.

### 4.4 `data/metadata/` --- dataset records

  -----------------------------------------------------------------------
  File                                Information to record
  ----------------------------------- -----------------------------------
  `dataset_inventory.csv`             DICOM file/series inventory,
                                      modality, descriptions, dimensions,
                                      spacing, Frame of Reference, and
                                      relevant metadata.

  `dataset_split.csv`                 Patient ID, treatment site, and
                                      assigned train/validation/test
                                      split.

  `image_pairs.csv`                   Relationship between each CBCT
                                      acquisition and its corresponding
                                      Planning CT/training target.

  `patient_metadata.csv`              Non-identifying study metadata
                                      needed for research organization.

  `registration_metadata.csv`         Registration method, source and
                                      target images, parameters,
                                      software, quality review, and
                                      transformation references.
  -----------------------------------------------------------------------

Use coded research IDs rather than patient names or hospital identifiers
in these CSV files.

------------------------------------------------------------------------

## 5. Python source code --- `src/`

The `src/` directory contains the reusable implementation. Notebooks
should call these modules rather than duplicate large amounts of code.

``` text
src/
├── data/
├── preprocessing/
├── models/
├── training/
├── inference/
├── evaluation/
├── dicom_export/
└── visualization/
```

### 5.1 `src/data/` --- DICOM reading and dataset organization

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `dicom_audit.py`                    Scans the raw dataset, reads DICOM
                                      metadata, identifies candidate
                                      image series and writes
                                      `dataset_inventory.csv`. It should
                                      not need to load pixel data for the
                                      initial audit.

  `dicom_reader.py`                   Reads DICOM image files and pixel
                                      arrays.

  `series_identifier.py`              Helps distinguish Planning CT,
                                      CBCT, RT objects, and other series
                                      using multiple metadata fields.

  `volume_builder.py`                 Sorts slices using physical image
                                      geometry and constructs 3D volumes.

  `dataset_loader.py`                 Loads prepared image pairs and
                                      labels for model training and
                                      validation.
  -----------------------------------------------------------------------

DICOM classification should not rely on a single tag. Planning CT and
CBCT may both use the CT modality. Use a combination of fields such as
Series Description, Protocol Name, Image Type, acquisition metadata,
manufacturer, and other available tags. Ambiguous series should be
flagged for manual review.

### 5.2 `src/preprocessing/` --- image preparation

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `hu_conversion.py`                  Applies DICOM rescale information
                                      where appropriate and assesses
                                      whether values represent calibrated
                                      HU.

  `orientation.py`                    Standardizes image orientation
                                      while preserving
                                      physical-coordinate information.

  `resampling.py`                     Resamples images to a common voxel
                                      spacing and chosen reference
                                      geometry.

  `registration.py`                   Performs or manages
                                      rigid/deformable registration and
                                      records transformation information.

  `normalization.py`                  Normalizes image intensities for
                                      model input and target data.

  `body_extraction.py`                Extracts the patient body region
                                      and may reduce irrelevant
                                      background.

  `patch_extraction.py`               Extracts 3D patches for model
                                      training.
  -----------------------------------------------------------------------

**CBCT intensity caution:** CBCT pixel values are not automatically
calibrated HU. Check the acquisition, calibration, and DICOM metadata
before treating CBCT values as HU. Do not blindly apply CT assumptions
to CBCT data.

### 5.3 `src/models/` --- neural-network architectures

  File                    Responsibility
  ----------------------- ----------------------------------------------------
  `residual_block.py`     Defines reusable residual convolution blocks.
  `residual_unet_3d.py`   Implements the main 3D Residual U-Net model.
  `unet_3d.py`            Implements a conventional 3D U-Net for comparison.
  `model_factory.py`      Creates a model based on `model_config.json`.

The initial main model is a 3D Residual U-Net. A standard 3D U-Net can
be retained as a baseline for comparison.

### 5.4 `src/training/` --- model training

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `losses.py`                         Defines training loss functions
                                      such as MAE and optional combined
                                      losses.

  `metrics.py`                        Calculates training and validation
                                      metrics.

  `checkpoint.py`                     Saves and restores model weights
                                      and training state.

  `validation.py`                     Runs validation without updating
                                      model weights.

  `trainer.py`                        Manages epochs, batches,
                                      optimization, logging, and
                                      validation.

  `train.py`                          Main entry point for starting a
                                      training run.
  -----------------------------------------------------------------------

### 5.5 `src/inference/` --- synthetic CT generation

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `predict.py`                        Runs the trained model on an input
                                      volume.

  `sliding_window.py`                 Predicts large 3D volumes using
                                      smaller overlapping patches.

  `postprocessing.py`                 Reconstructs the output volume and
                                      applies documented postprocessing.

  `generate_sct.py`                   Main pipeline for generating an sCT
                                      from CBCT.
  -----------------------------------------------------------------------

The intended deployment-style input is CBCT alone. Planning CT can
provide supervised training targets, but it should not be required as an
input during ordinary sCT inference unless the research question
explicitly defines a different method.

### 5.6 `src/evaluation/` --- image and dosimetric evaluation

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `image_metrics.py`                  Calculates image metrics such as
                                      MAE, RMSE, PSNR, and SSIM.

  `hu_analysis.py`                    Compares intensity/HU distributions
                                      where HU calibration is valid.

  `regional_analysis.py`              Performs region-specific image or
                                      HU comparisons.

  `bland_altman.py`                   Performs agreement analysis and
                                      creates Bland--Altman plots.

  `dose_metrics.py`                   Calculates and compares dose
                                      metrics for targets and OARs.

  `gamma_analysis.py`                 Performs gamma-index analysis using
                                      documented criteria.

  `statistical_analysis.py`           Performs statistical tests,
                                      confidence intervals, and summary
                                      analysis.
  -----------------------------------------------------------------------

### 5.7 `src/dicom_export/` --- DICOM output

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `export_sct.py`                     Exports the generated synthetic CT
                                      as a DICOM CT series with
                                      appropriate geometry and metadata.

  `dicom_validation.py`               Checks DICOM consistency,
                                      identifiers, geometry, and export
                                      validity.
  -----------------------------------------------------------------------

DICOM export must preserve correct spatial geometry and use appropriate
identifiers and references. Do not simply copy all Planning CT
identifiers onto a generated sCT. The exported series must be clearly
identified as derived synthetic CT, with its source and processing
provenance documented.

### 5.8 `src/visualization/` --- visual outputs

  -----------------------------------------------------------------------
  File                                Responsibility
  ----------------------------------- -----------------------------------
  `image_comparison.py`               Displays Planning CT, CBCT, and sCT
                                      side by side.

  `difference_maps.py`                Displays image difference maps.

  `dvh_comparison.py`                 Plots dose-volume histograms.

  `dose_comparison.py`                Displays dose distributions and
                                      dose-difference maps.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 6. Jupyter notebooks --- `notebooks/`

Notebooks are numbered to follow the research workflow.

  ------------------------------------------------------------------------
  Notebook                             Main purpose
  ------------------------------------ -----------------------------------
  `01_DICOM_Audit.ipynb`               Run and inspect the DICOM audit.

  `02_DICOM_Visualization.ipynb`       Display image slices and verify
                                       volume construction.

  `03_HU_Conversion.ipynb`             Examine CT and CBCT intensity
                                       values and calibration.

  `04_Image_Registration.ipynb`        Experiment with rigid and
                                       deformable registration.

  `05_Image_Preprocessing.ipynb`       Test orientation, resampling,
                                       normalization, and body extraction.

  `06_Dataset_Generation.ipynb`        Create patient-wise splits and
                                       training patches.

  `07_3D_UNet_Training.ipynb`          Train and monitor the model.

  `08_Model_Validation.ipynb`          Evaluate model performance on
                                       held-out data.

  `09_Synthetic_CT_Generation.ipynb`   Generate sCT volumes using the
                                       trained model.

  `10_DICOM_Export.ipynb`              Test and inspect DICOM export.

  `11_Dosimetric_Evaluation.ipynb`     Perform dose and DVH evaluation.
  ------------------------------------------------------------------------

**Recommended practice:** use notebooks to run experiments, inspect
outputs, and create figures. Put reusable functions in `src/` so that
experiments remain reproducible and code is not duplicated.

------------------------------------------------------------------------

## 7. Outputs --- `outputs/`

``` text
outputs/
├── dicom/
├── dose/
├── figures/
├── reports/
├── synthetic_ct/
└── tables/
```

  -----------------------------------------------------------------------
  Folder                              Expected contents
  ----------------------------------- -----------------------------------
  `dicom/`                            Exported synthetic CT DICOM series
                                      and related derived DICOM outputs.

  `dose/`                             Recalculated dose files and
                                      dose-comparison outputs.

  `figures/`                          Image comparisons, difference maps,
                                      DVH plots, boxplots, and other
                                      figures.

  `reports/`                          Evaluation summaries and final
                                      research reports.

  `synthetic_ct/`                     Generated sCT volumes in research
                                      image formats before or alongside
                                      DICOM export.

  `tables/`                           CSV files containing image metrics,
                                      dose metrics, statistical results,
                                      and summary tables.
  -----------------------------------------------------------------------

Keep outputs linked to the model checkpoint, configuration, patient
research ID, and input acquisition so that every result can be traced to
the experiment that produced it.

------------------------------------------------------------------------

## 8. Tests --- `tests/`

  -----------------------------------------------------------------------
  File                                What it checks
  ----------------------------------- -----------------------------------
  `test_dicom_reader.py`              DICOM reading, slice ordering, and
                                      volume dimensions.

  `test_hu_conversion.py`             Rescale handling and intensity
                                      conversion.

  `test_model.py`                     Model initialization, input
                                      dimensions, forward pass, and
                                      output dimensions.

  `test_registration.py`              Registration geometry and
                                      transformation consistency.
  -----------------------------------------------------------------------

Run tests as modules are developed. A test should verify one defined
behavior and should use de-identified or synthetic test data where
possible.

------------------------------------------------------------------------

## 9. Recommended development order

Build and test one stage at a time. Do not implement the entire pipeline
before checking the data.

1.  **DICOM audit** --- implement `src/data/dicom_audit.py` and create
    `data/metadata/dataset_inventory.csv`.
2.  **DICOM reading** --- implement `dicom_reader.py` and
    `volume_builder.py`.
3.  **Visualization** --- use `02_DICOM_Visualization.ipynb` to verify
    slice ordering, orientation, dimensions, and spacing.
4.  **Intensity assessment** --- investigate CT and CBCT pixel values
    and calibration before HU conversion or normalization.
5.  **Registration** --- test alignment and document registration
    quality and provenance.
6.  **Preprocessing** --- implement resampling, orientation handling,
    normalization, and body extraction.
7.  **Dataset generation** --- create patient-wise splits and paired 3D
    patches.
8.  **Model implementation** --- implement and test the 3D Residual
    U-Net.
9.  **Training** --- train on the available GPU and save checkpoints and
    experiment settings.
10. **Inference** --- generate sCT from CBCT and inspect the
    reconstructed volumes.
11. **DICOM export** --- export and validate derived sCT DICOM series.
12. **Image evaluation** --- calculate image metrics and regional
    comparisons.
13. **Dosimetric evaluation** --- recalculate dose on sCT and compare
    dose metrics, DVHs, and gamma results.
14. **Reporting** --- prepare figures, tables, statistical analysis, and
    research reports.

### Initial dataset split consideration

For approximately 20 patients, a possible starting split is 14 training,
3 validation, and 3 test patients. This is only an example. Choose and
record the actual patient-level split after auditing the dataset.
Multiple CBCT scans from one patient must stay together. With this
cohort size, results should be described as an initial feasibility study
rather than proof of broad clinical generalizability.

------------------------------------------------------------------------

## 10. Important research and data-handling precautions

### Preserve original data

-   Keep `data/raw/` unchanged.
-   Store derived and processed images in separate folders.
-   Record the source series and transformation history for each derived
    volume.
-   Preserve physical geometry: image origin, orientation, spacing, and
    Frame of Reference information.

### Registration and ground truth

-   A Planning CT may differ from the anatomy at the time of a later
    CBCT.
-   Registration can improve correspondence but does not make the
    Planning CT a perfect ground truth.
-   Review registration quality, especially around targets and organs at
    risk.
-   Document the registration method, software, parameters, and any
    manual review.
-   Evaluate whether the generated sCT preserves current CBCT anatomy,
    not just whether it resembles the Planning CT.

### Image intensity and HU

-   CT pixel values may require per-instance rescale slope and
    intercept.
-   Do not assume rescale values are identical across every slice.
-   CBCT values may not be calibrated HU.
-   Record how intensities were converted and normalized so the process
    can be reproduced.

### Patient privacy and data security

-   Use coded research IDs in project metadata.
-   Check for identifiers in DICOM tags and burned-in image annotations.
-   Only use data in Kaggle or other cloud environments if institutional
    authorization and data-protection requirements permit it.
-   Do not upload identifiable clinical DICOM data to public datasets or
    public notebooks.

### Dosimetric validation

-   Recalculate dose on the sCT rather than assuming the original RTDOSE
    represents dose on the sCT.
-   Use the same RTPLAN, structures, dose algorithm, calculation
    settings, and dose grid where feasible.
-   Record any differences in calculation setup.
-   Compare relevant PTV and OAR dose metrics, DVHs, dose distributions,
    and gamma results.
-   Confirm that structures and dose are geometrically aligned with the
    sCT before interpreting results.

------------------------------------------------------------------------

## 11. Quick reference: where should a task be performed?

  -----------------------------------------------------------------------------
  If you want to...                   Work in...
  ----------------------------------- -----------------------------------------
  Inspect all DICOM files             `src/data/dicom_audit.py` and
                                      `01_DICOM_Audit.ipynb`

  Read a DICOM series                 `src/data/dicom_reader.py`

  Build a 3D volume                   `src/data/volume_builder.py`

  View CT/CBCT images                 `02_DICOM_Visualization.ipynb` and
                                      `src/visualization/`

  Convert or assess HU                `src/preprocessing/hu_conversion.py`

  Align Planning CT and CBCT          `src/preprocessing/registration.py`

  Resample images                     `src/preprocessing/resampling.py`

  Normalize image intensities         `src/preprocessing/normalization.py`

  Extract training patches            `src/preprocessing/patch_extraction.py`

  Change model architecture           `src/models/` and
                                      `configs/model_config.json`

  Change training parameters          `configs/training_config.json`

  Train the model                     `src/training/train.py`

  Save/load model weights             `src/training/checkpoint.py` and
                                      `checkpoints/`

  Generate synthetic CT               `src/inference/generate_sct.py`

  Export sCT DICOM                    `src/dicom_export/export_sct.py`

  Calculate image metrics             `src/evaluation/image_metrics.py`

  Compare HU by region                `src/evaluation/hu_analysis.py` and
                                      `regional_analysis.py`

  Compare DVHs                        `src/evaluation/dose_metrics.py` and
                                      `src/visualization/dvh_comparison.py`

  Perform gamma analysis              `src/evaluation/gamma_analysis.py`

  Save figures and tables             `outputs/figures/` and `outputs/tables/`
  -----------------------------------------------------------------------------

------------------------------------------------------------------------

## 12. Immediate next step

The first implementation task should be:

**`src/data/dicom_audit.py`**

Its first version should:

1.  Scan the treatment-site folders under `data/raw/`.
2.  Identify DICOM files and group image series using Study Instance UID
    and Series Instance UID.
3.  Record relevant metadata without loading pixel arrays.
4.  Identify CT, RTSTRUCT, RTPLAN, and RTDOSE objects.
5.  Suggest whether an image series may be Planning CT or CBCT, while
    flagging ambiguous series for manual review.
6.  Record dimensions, spacing, orientation, Frame of Reference UID,
    series description, protocol, image type, manufacturer, acquisition
    details, and rescale information where available.
7.  Write the results to `data/metadata/dataset_inventory.csv`.
8.  Leave all original DICOM files unchanged.

Once the inventory has been checked for one patient, test it on the
remaining patients and treatment sites before proceeding to DICOM volume
construction.

------------------------------------------------------------------------

**Document purpose:** This is the architecture and workflow reference
for the CBCT-to-Synthetic CT project. Update it when the folder
structure, model design, preprocessing method, or evaluation methodology
changes.
