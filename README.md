# Ensemble Machine Learning for Speech Emotion Prediction

This project is a high-performance machine learning pipeline designed to predict human emotions from raw audio speech files (like the Toronto emotional speech set - TESS). 

It optimizes traditional Speech Emotion Recognition (SER) by dropping slow, complex computational loops in favor of fast tree-based feature selection and a highly tuned Soft Voting Ensemble.

## Features
- **Fast Feature Extraction:** Extracts 93 powerful acoustic features (Pitch, Jitter, Shimmer, MFCCs, etc.) from raw `.wav` files using `librosa` and `parselmouth`.
- **Intelligent Feature Selection:** Uses `ExtraTreesClassifier` native feature importance to instantly filter out the bottom 50% of noisy features, dropping them from 93 down to the 47 most potent factors.
- **Zero Data Leakage:** Strict separation of Train and Test sets before any data scaling is applied.
- **High-Accuracy Ensemble Model:** Combines the predictions of heavily tuned `ExtraTrees` and `RandomForest` models using a Soft Voting Classifier.
- **Results:** Achieves **>99.1% accuracy** on the TESS dataset, cleanly beating traditional un-ensembled baseline models.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Extract Features
Point the extraction script to your raw audio dataset folder to extract all acoustic features into a combined CSV file.
```bash
python extract_tess.py
```

### 3. Run the ML Pipeline
Run the optimized ensemble model to train, tune, and evaluate the predictions automatically.
```bash
python fast_ml_pipeline.py
```

## Architecture Overview
1. **Feature Extraction**: `parselmouth` (Praat) & `librosa`
2. **Feature Selection**: `SelectFromModel` (ExtraTrees)
3. **Scaling**: `StandardScaler`
4. **Modeling**: `ExtraTreesClassifier` + `RandomForestClassifier` -> `VotingClassifier` (Soft Voting)
