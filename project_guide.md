# 📘 Project Guide & Technical Description

## 1. Project Overview
This project is an end-to-end data science and machine learning pipeline designed to clean, analyze, visualize, and predict student exam performance (Pass/Fail) based on historical student records.

The pipeline ingests raw student data, handles preprocessing anomalies, engineers advanced interaction and polynomial features, applies PCA dimensionality reduction, and compares the classification performance of three distinct machine learning algorithms (Random Forest, Logistic Regression, and Decision Trees). Additionally, the system generates high-fidelity analytical visualizations and ranks the importance of individual features.

---

## 2. Directory Architecture
Once executed, the project establishes a clean, structured workspace:

```
project/
├── data/
│   ├── student_exam_data_Clean.csv      # Processed dataset with engineered features
│   └── student_exam_data_Extracted.csv  # Standardized data reduced to 2 PCA components
├── plots/
│   ├── data_visualizations.png          # Distributions and feature relationship scatter plots
│   └── feature_importances.png          # Ranking of features by Random Forest importance
├── project (1).py                       # Main pipeline execution script
└── student_exam_data.csv                # Raw student input dataset
```

---

### Stage 1: Data Loading
Loads the raw dataset `student_exam_data.csv` using pandas and outputs the dataset dimensions (shape) to the console.

### Stage 2: Initial Overview
Generates structural summaries using `df.info()`, detailing the non-null count and data type of each column.

### Stage 3: Missing Values Analysis
Identifies the presence of missing values (`NaN`) per feature to diagnose data quality.

### Stage 4: Missing Value Handling
Cleans the dataset by dropping rows that contain null values in crucial columns (`Study Hours`, `Previous Exam Score`, `Pass/Fail`).

### Stage 5: Duplicate Removal
Detects and removes duplicate entries to prevent data leakage during train/test splits.

### Stage 6: Data Integrity Check
Validates that values fall within acceptable ranges (e.g. study hours and scores limits) and inspects the unique target values of `Pass/Fail`.

### Stage 7: Outlier Handling
Uses the **Interquartile Range (IQR)** method to cap extreme values in numerical columns (`Study Hours` and `Previous Exam Score`) using a $1.5 \times \text{IQR}$ threshold:
$$\text{Lower Bound} = Q_1 - 1.5 \times \text{IQR}$$
$$\text{Upper Bound} = Q_3 + 1.5 \times \text{IQR}$$
Values outside this range are clipped to the nearest boundary.

### Stage 8: Label Correction
Preserves the integrity of original `Pass/Fail` outcomes, ensuring that student success predictions reflect realistic, multivariate conditions rather than a single artificial threshold.

### Stage 9: Feature Engineering
Creates new representations to capture non-linear relationships:
1. **`Efficiency`**: Calculates prior score per study hour ($\text{Previous Score} / \text{Study Hours}$), replacing division-by-zero results or `NaNs` with `0`.
2. **`Hours_Score_Interaction`**: Calculates $\text{Study Hours} \times \text{Previous Exam Score}$ to model the joint impact of effort and prior score.
3. **`Study_Hours_Sq`**: Computes $\text{Study Hours}^2$ to model diminishing or compounding returns of study time.

### Stage 10: Feature Selection (Correlation & ANOVA)
- **Correlation**: Computes a correlation matrix to analyze the linear association between features and target labels.
- **ANOVA F-Value (`f_classif`)**: Uses `SelectKBest` to score each feature's predictive relationship with the target.

### Stage 11: Feature Extraction (PCA)
Applies `StandardScaler` to scale features to unit variance, then fits Principal Component Analysis (PCA) to project the features into two principal components (`PC1` and `PC2`) representing the highest variance directions.

### Stage 12: Train/Test Split & Classifier Comparison
Splits both the raw/engineered feature set and the PCA feature set into **80% training** and **20% testing** subsets. The system trains and compares:
1. **Random Forest Classifier**: High-capacity ensemble model.
2. **Logistic Regression**: Baseline linear model.
3. **Decision Tree Classifier**: Interpretable single-tree baseline.

For each classifier, it reports overall accuracy, precision, recall, F1-scores, and confusion matrices.

### Stage 13: Visualization & Storage
Saves figures to the `plots/` directory and clean datasets to the `data/` directory, then opens the interactive visualization window.

---

## 4. Analytical Deliverables (Plots & CSVs)

### 📊 1. Data Visualizations (`plots/data_visualizations.png`)
A 2x3 grid displaying:
- Histograms showing distributions of Study Hours, Previous Exam Scores, and Efficiency.
- Scatter plots showing pairwise relationships between variables, colored by target class (Pass/Fail).

### 📈 2. Feature Importances (`plots/feature_importances.png`)
A bar chart depicting the relative importance weight of each engineered and raw feature based on Gini impurity reduction from the Random Forest model.

### 💾 3. Cleaned Data (`data/student_exam_data_Clean.csv`)
The finalized dataset containing all preprocessed rows and engineered features, ready for training other custom models.

### 💾 4. Extracted PCA Data (`data/student_exam_data_Extracted.csv`)
A CSV containing only `PC1`, `PC2`, and the target labels, useful for low-dimensional modeling or 2D scatter plotting.

---

## 🚀 5. How to Run the Project
1. Open a terminal or shell in the project directory.
2. Run the command:
   ```bash
   python "project (1).py"
   ```
3. Look at the terminal output to compare the performance metrics (accuracies, recall, precision) of the different models on both the original and PCA feature sets.
4. Review the saved images in the `plots/` directory to analyze feature importance and distributions.
