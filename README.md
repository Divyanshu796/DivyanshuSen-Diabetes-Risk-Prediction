# Diabetes Prediction Software

**Author:** Er Divyanshu Sen  
**Type:** Academic Data Analytics & AI/ML Project  
**Internship:** IBM SkillsBuild  

---

## Overview

The **Diabetes Prediction Software** is a complete, end-to-end Data Analytics and Machine Learning project that:

- Performs comprehensive **Exploratory Data Analysis (EDA)** on the PIMA Indians Diabetes Dataset
- Trains and compares **three machine learning classifiers** with full validation
- Provides an interactive **Streamlit web application** with a premium healthcare-themed UI
- Offers **two assessment modes**: a Quick Risk Check (no lab tests required) and a Lab-Based Analysis (using clinical values)
- Includes an educational **Health & Lifestyle** section with general guidance sourced from CDC, ADA, and WHO

> ⚠️ **Medical Disclaimer:** This software is an educational and risk-assessment project created for academic purposes. It does not provide a medical diagnosis. Model predictions are estimates and should not replace professional medical advice or diagnostic testing. Always consult a qualified healthcare professional for any health concerns.

---

## Problem Statement

Diabetes mellitus is one of the fastest-growing global health challenges, with over 537 million adults affected worldwide (IDF, 2021). Type 2 diabetes is largely preventable through early identification of risk and appropriate lifestyle intervention. This project develops an ML-based diabetes risk prediction system to support early risk awareness.

---

## Objectives

1. Perform comprehensive EDA on the PIMA Indians Diabetes Dataset
2. Identify key features associated with diabetes risk
3. Build, compare and evaluate multiple ML classification models
4. Select the best model based on validated metrics
5. Deploy an interactive, user-friendly web application
6. Provide evidence-based general health education

---

## Features

### ⚡ Quick Risk Assessment (Mode 1)
- No blood tests required
- Scoring-based risk assessment using ADA/CDC non-laboratory risk factors
- Factors: Age, family history, weight status, physical activity, smoking, blood pressure history, previous blood sugar results, diet, sleep
- Visual risk gauge with contributing factor breakdown
- Risk categories: Low / Moderate / High

### 🧪 Lab-Based Analysis (Mode 2)
- Inputs: Glucose Level (mg/dL), HbA1c (%), Height (cm), Weight (kg), Blood Pressure (mmHg)
- **BMI is automatically calculated** from Height and Weight — not entered manually
- Powered by a trained Random Forest classifier
- Visual gauge, probability score, clinical reference banners (ADA thresholds)
- Feature importance and confusion matrix

### 📈 Analytics Dashboard
- Feature distributions by outcome (histograms, boxplots)
- Correlation heatmap
- Model comparison chart (5 metrics across 3 models)
- Confusion matrix and feature importance
- Dataset statistics

### 🌿 Health & Lifestyle
- Evidence-based general food guidance (CDC, ADA, WHO)
- Physical activity recommendations
- Sleep and stress management
- Weight management information
- Screening recommendations

### ℹ️ About Project
- Dataset, technologies, methodology, limitations, author

---

## Dataset

| Property | Details |
|---|---|
| **Name** | PIMA Indians Diabetes Database |
| **Source** | UCI Machine Learning Repository / Kaggle |
| **URL** | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |
| **Samples** | 768 |
| **Features** | 8 clinical/physiological features |
| **Target** | Binary: Outcome (0 = No Diabetes, 1 = Diabetes) |
| **Population** | Female patients of Pima Indian heritage, age ≥ 21 |

---

## Technologies Used

| Category | Technology |
|---|---|
| Language | Python 3.x |
| Web Framework | Streamlit |
| ML Library | scikit-learn |
| Data Processing | pandas, numpy |
| Visualization | Plotly, matplotlib, seaborn |
| Notebook | Jupyter Notebook |
| Report | python-docx |
| Version Control | Git / GitHub |

---

## Project Structure

```
Diabetes Prediction Software/
│
├── app.py                                          # Streamlit application
├── DivyanshuSen_DiabetesRiskPrediction.ipynb       # Jupyter Notebook (CODE FILE)
├── requirements.txt                                # Python dependencies
├── README.md                                       # Project documentation
├── DivyanshuSen_DiabetesRiskPredictionProjectReport.docx  # Project Report (DOCX)
│
├── data/
│   ├── diabetes_raw.csv                            # Original PIMA dataset (no headers)
│   └── diabetes_cleaned.csv                        # Cleaned & imputed dataset
│
├── models/
│   ├── best_model.pkl                              # Trained Random Forest model
│   ├── scaler.pkl                                  # Fitted StandardScaler
│   ├── feature_cols.pkl                            # Feature column list
│   ├── results.json                                # All model evaluation metrics
│   ├── feature_importance.json                     # Feature importances
│   └── best_model_name.txt                         # Best model identifier
│
└── assets/
    └── (generated charts from notebook)
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Steps

**1. Clone the repository:**
```bash
git clone https://github.com/Divyanshu796/DivyanshuSen-Diabetes-Risk-Prediction.git
```

**2. (Optional) Create a virtual environment:**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## How to Run

### Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

**What you'll see:**
- A premium deep navy/teal themed UI
- Sidebar navigation with 6 sections
- Hero section: "Diabetes Prediction Software by Er Divyanshu Sen"
- Quick Risk Check and Lab-Based Analysis forms
- Analytics Dashboard with charts
- Health & Lifestyle education section

### Run the Jupyter Notebook

```bash
jupyter notebook DivyanshuSen_DiabetesRiskPrediction.ipynb
```

Or with JupyterLab:
```bash
jupyter lab DivyanshuSen_DiabetesRiskPrediction.ipynb
```

**The notebook covers:**
- Data loading and cleaning
- Missing value analysis and imputation
- Descriptive statistics
- Univariate and bivariate EDA
- Correlation analysis
- Model training (Logistic Regression, Decision Tree, Random Forest)
- Model comparison and evaluation
- ROC curves and confusion matrices
- Feature importance analysis
- Key insights and conclusions

---

## Machine Learning

### Models Evaluated

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7078 | 0.5882 | 0.5556 | 0.5714 | 0.8263 |
| Decision Tree | 0.8247 | 0.7547 | 0.7407 | 0.7477 | 0.9121 |
| **Random Forest** | **0.8636** | **0.8113** | **0.7963** | **0.8037** | **0.9447** |

### Final Model: Random Forest
- 100 estimators, random_state=42
- Train/Test Split: 80% / 20% (stratified)
- 5-fold cross-validation
- Preprocessing: Median imputation + StandardScaler

### Key Feature Importances (Random Forest)
| Feature | Importance |
|---|---|
| Insulin | 0.358 |
| Glucose | 0.174 |
| SkinThickness | 0.139 |
| BMI | 0.090 |
| Age | 0.073 |
| DiabetesPedigreeFunction | 0.072 |
| BloodPressure | 0.048 |
| Pregnancies | 0.046 |

---

## Key Insights

1. **Glucose** is the single most important clinical predictor of diabetes risk
2. **Insulin** captures insulin resistance patterns and ranks highest in Random Forest feature importance
3. **BMI** confirms the obesity-diabetes link — higher BMI significantly increases risk
4. Even a 5–7% weight loss can reduce diabetes risk by up to 58% in high-risk individuals (DPP Study, NEJM 2002)
5. The dataset shows a mild class imbalance (65% no diabetes / 35% diabetes) — addressed by stratified splits

---

## Screenshots

> Screenshots will be added here once the application is running.

| Section | Description |
|---|---|
| Home | Hero section with animated title, stats cards, dataset overview |
| Quick Risk Check | Lifestyle-based assessment with visual gauge and factor breakdown |
| Lab-Based Analysis | Clinical input form with auto BMI, prediction gauge, clinical banners |
| Analytics Dashboard | EDA charts, model comparison, confusion matrix |
| Health & Lifestyle | Tabbed education section with food, exercise, sleep guidance |
| About Project | Dataset, methodology, limitations, author |

---

## Limitations

- Dataset limited to Pima Indian heritage females aged ≥ 21 — may not generalise to all populations
- Only 768 samples — a larger, more diverse dataset would improve robustness
- Quick Risk Check is scoring-based, not a trained ML model
- Lab-Based Analysis uses median imputation for unavailable PIMA features (Insulin, SkinThickness, etc.)
- Not validated for clinical use — for educational and academic purposes only

---

## Future Scope

- Integrate a larger, more diverse diabetes dataset
- Add Type 1 / gestational diabetes differentiation
- Include additional risk biomarkers (HbA1c, lipid profile) in the trained model
- Build REST API for integration with healthcare portals
- Add multilingual support
- Conduct clinical validation study

---

## Medical Disclaimer

> This software is an educational and risk-assessment project created for academic purposes. It does not provide a medical diagnosis, clinical assessment or treatment recommendation. Model predictions and risk scores are statistical estimates based on population-level data and should not replace professional medical advice, clinical examination or diagnostic testing. If you have health concerns, please consult a qualified healthcare professional.

---

## Submission Files (Google Form)

| Requirement | File |
|---|---|
| Code File (.ipynb) | `DivyanshuSen_DiabetesRiskPrediction.ipynb` |
| Requirements File | `requirements.txt` |
| Project Report (.docx) | `DivyanshuSen_DiabetesRiskPredictionProjectReport.docx` |
| README | `README.md` |

---

## Author

**Er Divyanshu Sen**  
Data Analytics & AI/ML Academic Project  
IBM SkillsBuild / Internship Submission

---

*Built with Python, scikit-learn, Streamlit and Plotly*
