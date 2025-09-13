# Glioma_Project_Demo

This is a **demo version** of a multi-omics glioma analysis pipeline.  
It includes scripts, processed data, results, and figures, but **raw data is not included**. Users can download raw data from public sources to reproduce the analysis.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Installation](#installation)
- [Data Sources](#data-sources)
- [Usage](#usage)
- [Results](#results)
- [Notes](#notes)

---

## Project Overview

This project performs the following:

1. **Data preprocessing**: Clinical, RNA-seq, CNV, and mutation datasets.  
2. **Multi-omics integration**: Align patients across datasets and merge matrices.  
3. **Dimensionality reduction & clustering**: PCA + UMAP + KMeans.  
4. **Survival analysis**: Kaplan-Meier curves by gender, cluster, histology, and GBM vs Non-GBM.  
5. **Results visualization**: UMAP plots, survival plots, and log-rank test summaries.  

> ⚠ This is a demo version. Full raw datasets are not included.

---

## Installation

1. Clone this repository:

```bash
git clone https://github.com/AmirTaghizadeh03/Glioma_Project_Demo.git
cd Glioma_Project_Demo

    Create a virtual environment (recommended):

conda create -n glioma_demo python=3.10
conda activate glioma_demo

    Install required packages:

pip install -r requirements.txt

    The requirements.txt includes: pandas, numpy, scikit-learn, umap-learn, matplotlib, seaborn, lifelines

Data Sources

This demo pipeline uses publicly available glioma multi-omics datasets:

    RNA-seq data

        Source: TCGA GBMLGG project

        Link: https://portal.gdc.cancer.gov/projects/TCGA-GBMLGG

Copy Number Variation (CNV) data

    Source: TCGA GBMLGG project

    Link: https://portal.gdc.cancer.gov/projects/TCGA-GBMLGG

Mutation data

    Source: TCGA GBMLGG project

    Link: https://portal.gdc.cancer.gov/projects/TCGA-GBMLGG

Clinical data

    Source: TCGA GBMLGG project (anonymized)

    Link: https://portal.gdc.cancer.gov/projects/TCGA-GBMLGG

    Users must download raw data from official sources to reproduce the analysis.

Usage

    Place downloaded raw data in:

data/raw/

    Run the main demo script:

python scripts/glioma_project_demo.py

    Output will be saved in:

    data/processed/ → processed matrices and survival data

    results/ → log-rank tests and summary CSVs

    figures/ → UMAP and Kaplan-Meier plots

Results

    multiomics_final.csv → combined multi-omics dataset

    multiomics_clustered.csv → clustering results

    survival_processed.csv → processed survival data

    logrank_histology.csv → log-rank test results by histology

    logrank_gbm_vs_non_gbm.csv → log-rank test results GBM vs Non-GBM

    Figures: UMAP projection, Kaplan-Meier curves by gender, cluster, histology, and GBM group

Notes

    Raw data is not included due to size and privacy.

    Make sure the raw datasets match the version used in this demo for reproducibility.

    For full-scale analysis, refer to the TCGA data portal.
