# ML-Based Landslide Susceptibility Mapping: Ratnapura District, Sri Lanka

This repository contains the source code, data processing pipelines, and trained model evaluation scripts accompanying the research article:

**"Machine Learning-Based Landslide Susceptibility Mapping Using Multi-Source Remote Sensing Data: A Case Study in Ratnapura District, Sri Lanka"**

Published in: *Geohazards & Remediation* (Springer)

## Overview

This study evaluates seven machine learning algorithms for landslide susceptibility mapping in Ratnapura District, integrating multi-source remote sensing data (Sentinel-1, Sentinel-2, SRTM DEM, ERA5-Land). A comprehensive inventory of 552 landslide locations (2010-2024) was used to train and validate models against 14 conditioning factors.

## Key Results

| Model | AUC-ROC | Accuracy | Precision | Recall | F1-Score |
|-------|---------|----------|-----------|--------|----------|
| **Random Forest** | **0.835** | 0.735 | 0.688 | **0.861** | **0.765** |
| Gradient Boosting | 0.824 | 0.711 | 0.682 | 0.789 | 0.732 |
| ANN (MLP) | 0.804 | **0.738** | **0.711** | 0.801 | 0.754 |
| XGBoost | 0.802 | 0.711 | 0.686 | 0.777 | 0.729 |
| Logistic Regression | 0.787 | 0.729 | 0.711 | 0.771 | 0.740 |
| Decision Tree | 0.747 | 0.672 | 0.689 | 0.627 | 0.656 |
| SVM (RBF) | 0.746 | 0.669 | 0.667 | 0.675 | 0.671 |

**Top 3 conditioning factors:** Slope angle, land use, elevation

## Repository Structure

```
.
├── src/
│   ├── data_processing/
│   │   ├── extract_conditioning_factors.py
│   │   └── prepare_inventory.py
│   ├── models/
│   │   └── train_evaluate.py
│   ├── analysis/
│   │   └── feature_importance.py
│   └── visualization/
│       └── generate_figures.py
├── data/
│   ├── raw/          (DEM, satellite imagery - not tracked, see Data Sources)
│   └── processed/
│       └── feature_matrix.csv
├── figures/           (manuscript figures)
├── results/
│   ├── model_results.json
│   └── feature_importance.csv
├── requirements.txt
├── LICENSE
└── README.md
```

## Data Sources

| Source | Data | Resolution | Access |
|--------|------|-----------|--------|
| ESA Copernicus | Sentinel-1 SAR | 10 m | [Copernicus Open Access Hub](https://scihub.copernicus.eu/) |
| ESA Copernicus | Sentinel-2 MSI | 10-20 m | [Copernicus Open Access Hub](https://scihub.copernicus.eu/) |
| NASA/USGS | SRTM DEM | 30 m | [USGS EarthExplorer](https://earthexplorer.usgs.gov/) |
| ECMWF | ERA5-Land | 9 km | [Climate Data Store](https://cds.climate.copernicus.eu/) |
| NBRO | Landslide Inventory | Point data | [NBRO Sri Lanka](http://www.nbro.gov.lk/) |

## Requirements

- Python 3.11+
- scikit-learn 1.4+
- XGBoost 2.0+
- TensorFlow 2.15+ (for ANN)
- NumPy, Pandas, Matplotlib, Seaborn
- Rasterio, GeoPandas, xarray (for spatial processing)

Install dependencies:
```bash
pip install -r requirements.txt
```

## Reproduction Steps

1. **Data acquisition:** Download Sentinel-1/2 imagery from Copernicus Open Access Hub, SRTM DEM from USGS EarthExplorer, and ERA5-Land data from the Climate Data Store. Place raw files in `data/raw/`.
2. **Feature extraction:** Run `extract_conditioning_factors.py` to derive 14 conditioning factors from multi-source data.
3. **Inventory preparation:** Run `prepare_inventory.py` to compile the landslide inventory (552 points) and generate balanced non-landslide samples with 500 m buffer distance.
4. **Model training:** Run `train_evaluate.py` to train all 7 models with hyperparameters optimized via grid search with 5-fold stratified cross-validation.
5. **Analysis:** Run `feature_importance.py` for built-in and permutation-based feature ranking.
6. **Visualization:** Run `generate_figures.py` to reproduce all manuscript figures.

## Citation

If you use this code, please cite:

```
Ukwatta Hewage PNM, Midhunchakkaravarthy, Abeysekara R (2026) Machine learning-based
landslide susceptibility mapping using multi-source remote sensing data: a case
study in Ratnapura District, Sri Lanka. Geohazards & Remediation.
```

## Contact

Prasad Nimantha Madusanka Ukwatta Hewage
Email: pnmadusanka@lincoln.edu.my
ORCID: [0009-0007-6280-0010](https://orcid.org/0009-0007-6280-0010)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
