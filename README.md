# When Do Clinical Trust Mechanisms Act?

**A Pre-Specified Multi-Axis Intervention Audit of Uncertainty Gating, Reliability-Aware Fusion, and Explanations in Cardiovascular Deep Learning**

*Odeh Victor Adeyi\*, Zhang Xiaoling*  
School of Information and Communication Engineering, University of Electronic Science and Technology of China (UESTC), Chengdu, Sichuan, China  
*Correspondence:* Eddyvick59@gmail.com

---

## Overview

This repository contains the complete clean-room PyTorch implementations, SHA-256 patient-disjoint splitting scripts, frozen-weight counterfactual intervention operators, paired patient-level bootstrap Two One-Sided Tests (TOST) evaluation code, 15-fold leave-one-subject-out (LOSO) scripts, frozen aggregate five-seed result logs, and publication figure-generation notebooks accompanying our *Information Fusion* submission.

We audit four representative cardiovascular deep learning regimes:

| Audit Regime | Datasets | Cohort Size (Unique Patients) | Audited Trust Mechanism |
| :--- | :--- | :--- | :--- |
| **Audit 1 (CUAA)** | MIMIC-CXR-JPG v2.0.0 + CheXmask | 5,970 frontal CXRs (5,093 patients) | Heteroscedastic uncertainty-weighted attention + Grad-CAM |
| **Audit 2 (CardioNet+)** | MIMIC-IV v2.2 + MIMIC-IV-ECG v1.0 + MIMIC-CXR-JPG | 46,865 matched adults | Trimodal reliability-aware Cross-Modal Transformer |
| **Audit 3 (Wearable Stress)** | WESAD (chest ECG, wrist PPG, ACC) | 5,465 windows (15 subjects) + 15-fold LOSO | Dual-signal reliability gate + symmetric InfoNCE ($\mathcal{L}_{\text{CMC}}$) |
| **Audit 4 (Structural Absence)** | MIMIC-IV v2.2 + MIMIC-IV-ECG v1.0 + natural CXR mask | 130,621 ECG-linked adults (223,452 screened) | Availability-masked reliability gating + availability decomposition |

## Repository Structure

```text
clinical-trust-audit/
├── src/
│   ├── splits.py                      # Deterministic SHA-256 patient-disjoint 70/15/15 splits
│   ├── metrics_tost.py                # AUROC, AUPRC, Brier, equal-mass ECE, NLL, paired bootstrap TOST
│   ├── interventions.py               # Clamping, 100-draw permutation, slopes, AUDC/AUIC
│   └── models/
│       ├── cuaa.py                    # Audit 1 ResNet-50 CUAA & exact parameter-matched control (27,330,102 params)
│       ├── cardionet_audit.py         # Audits 2 & 4 CardioNet+ & parameter-matched control
│       └── ef_proxy_audit.py          # Audit 3 wearable 1D-CNN reliability fusion & symmetric InfoNCE
├── notebooks/
│   ├── 00_PaperB_Setup_and_Data_Prep.ipynb
│   ├── 01_Audit1_CUAA_Colab.ipynb
│   ├── 01b_Audit1_CUAA_Faithfulness_and_CheXmask.ipynb
│   ├── 02_Audits2_and_4_CardioNet_and_StructuralAbsence_Colab.ipynb
│   ├── 03_Audit3_EFProxy_Colab.ipynb
│   ├── 04_Generate_PaperB_Figures.ipynb
│   ├── 04b_Replot_Figs_1_3_7.ipynb
│   └── 05_PaperB_Revision_Supplement.ipynb
├── results/                           # Frozen aggregate 5-seed & 15-fold LOSO CSV logs (zero patient-level PHI)
├── figures/                           # Final publication figures (Fig. 1 – Fig. 7)
├── requirements.txt
└── LICENSE
```

## Data Access & Compliance

**No restricted patient-level data are distributed in this repository.** All clinical datasets are publicly accessible to credentialed researchers under their respective data use agreements:

1. **MIMIC-IV v2.2:** https://physionet.org/content/mimiciv/2.2/
2. **MIMIC-IV-ECG v1.0:** https://physionet.org/content/mimic-iv-ecg/1.0/
3. **MIMIC-CXR-JPG v2.0.0:** https://physionet.org/content/mimic-cxr-jpg/2.0.0/
4. **CheXmask:** https://physionet.org/content/chexmask-cxr-segmentation-data/0.4/
5. **WESAD:** https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/

## Reproduction Instructions

1. Install dependencies in a Python 3.10+ environment (GPU recommended for Audit 1 and Audit 3):
   ```bash
   pip install -r requirements.txt
   ```
2. Obtain credentialed access to PhysioNet (MIMIC-IV, MIMIC-IV-ECG, MIMIC-CXR-JPG, CheXmask) and download WESAD using `notebooks/00_PaperB_Setup_and_Data_Prep.ipynb`.
3. Run the five-seed pre-specified audit notebooks in order:
   - `01_Audit1_CUAA_Colab.ipynb` and `01b_Audit1_CUAA_Faithfulness_and_CheXmask.ipynb`
   - `02_Audits2_and_4_CardioNet_and_StructuralAbsence_Colab.ipynb`
   - `03_Audit3_EFProxy_Colab.ipynb`
   - `05_PaperB_Revision_Supplement.ipynb` (exact parameter counts, Audit 4 availability decomposition, 15-fold WESAD LOSO, and Audit 1 localized cardiac occlusion & heterogeneous quadrant noise)
4. Regenerate publication figures from the frozen CSV logs in `results/` via `04_Generate_PaperB_Figures.ipynb` and `04b_Replot_Figs_1_3_7.ipynb`.

## Citation

```bibtex
@article{adeyi2026clinicaltrustaudit,
  title   = {When Do Clinical Trust Mechanisms Act? A Pre-Specified Multi-Axis Intervention Audit of Uncertainty Gating, Reliability-Aware Fusion, and Explanations in Cardiovascular Deep Learning},
  author  = {Adeyi, Odeh Victor and Zhang, Xiaoling},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the MIT License (see `LICENSE`).
