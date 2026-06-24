📊 Heart Disease Prediction — EDA & Machine Learning
This repository contains the complete data science pipeline for predicting heart disease using clinical patient attributes. This project was developed as part of the CodeAlpha Data Science Internship.

🎯 Project Objective
The goal is to build a binary classification system that can accurately predict whether a patient has heart disease (target = 1) or not (target = 0) based on continuous and categorical clinical features[cite: 1].

🛠️ Project Workflow
Data Loading & Inspection: Analyzing structural dimensions and feature data types[cite: 1].

Data Cleaning: Handling missing attributes and removing duplicate rows to prevent data leakage[cite: 1].

Exploratory Data Analysis (EDA): Visualizing numerical distributions and target class balances[cite: 1].

Feature Engineering & Encoding: Transforming text categories into numeric strings suitable for machine learning algorithms[cite: 1].

Model Building: Initializing and training multiple statistical/machine learning models[cite: 1].

Model Evaluation & Comparison: Scoring models using comprehensive classification metrics (Accuracy, Precision, Recall, F1-Score, and ROC-AUC)[cite: 1].

📋 Dataset Specifications
The model uses the Heart Disease Train-Test Dataset (derived from the well-known UCI Heart Disease framework)[cite: 1].

Initial Shape: 1,025 rows × 14 columns[cite: 1]

Cleaned Shape: 302 unique rows[cite: 1] (Duplicates were dropped to optimize validation safety and maintain strict mathematical consistency)[cite: 1].

Feature Breakdown
Numerical Features: age, resting_blood_pressure, cholestoral, Max_heart_rate, oldpeak[cite: 1]

Categorical Features: sex, chest_pain_type, fasting_blood_sugar, rest_ecg, exercise_induced_angina, slope, vessels_colored_by_flourosopy, thalassemia[cite: 1]

Target Feature: target (0 = No Disease, 1 = Disease)[cite: 1]

💻 Tech Stack & Frameworks
Language: Python

Data Manipulation: pandas, numpy[cite: 1]

Data Visualization: matplotlib, seaborn[cite: 1]

Machine Learning Environment: scikit-learn[cite: 1]

Preprocessing: StandardScaler, LabelEncoder[cite: 1]

Algorithms Evaluated: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN, Support Vector Machine (SVC), Naive Bayes[cite: 1]

🚀 Getting Started
Prerequisites
Make sure you have python installed along with the required analytical dependencies:

Bash
pip install numpy pandas matplotlib seaborn scikit-learn
Installation & Execution
Clone the repository to your local system:

git clone https://github.com/YOUR_GITHUB_USERNAME/heart-disease-prediction.git

2. Navigate into the project folder:
   ```bash
cd heart-disease-prediction
Ensure your dataset is saved as HeartDiseaseTrain-Test.csv in the root directory[cite: 1].

Run your preferred Jupyter interface or notebook runtime environment to view the code execution:

jupyter notebook


---

## 📈 Model Performance Summary
The dataset presents a balanced distribution of targets (**54.3% positive / 45.7% negative**), making traditional accuracy a robust baseline assessment tool[cite: 1]. Model performance is verified via cross-validated grids to maximize diagnostic precision.

---

## 🤝 Acknowledgments
* **CodeAlpha** for organizing this internship program and providing foundational project milestones[cite: 1].
* UCI Machine Learning Repository for archiving the diagnostic data profiles.
