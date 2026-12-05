# student_performance_prediction
# Student Performance Prediction (End-to-End Machine Learning & Streamlit App)

An end-to-end supervised machine learning project that predicts whether a student will **Pass** or **Fail** a course based on demographic background, study habits, attendance, prior academic history, and coursework scores. The project covers exploratory data analysis, leakage-free preprocessing, feature engineering, class-imbalanced logistic regression modeling, and interactive web deployment using **Streamlit**.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Machine Learning Pipeline & Methodology](#machine-learning-pipeline--methodology)
- [Model Evaluation & Results](#model-evaluation--results)
- [Project Structure](#project-structure)
- [How to Run Locally](#how-to-run-locally)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)

---

## Project Overview

Identifying students at risk of failing allows educators and academic advisors to intervene early with targeted support. Using a dataset of **50,000 student records**, this project builds a binary classification pipeline with **Logistic Regression** to distinguish passing students (`overall_percentage >= 40%`) from failing students (`overall_percentage < 40%`).

Key highlights of the implementation:
- **Strict Data Leakage Prevention:** Removed post-outcome variables (`overall_percentage`, `grade`) and computed all imputation and scaling parameters strictly on the training split.
- **Distribution-Aware Imputation:** Imputed symmetric numerical features using the training **mean** and right-skewed/ordinal features using the training **median**.
- **Feature Engineering:** Consolidated continuous assessment scores (`assignment_score`, `quiz_score`, `midterm_score`) into a single `pre_final_score` feature to eliminate multicollinearity.
- **Imbalanced Class Handling:** Configured `class_weight='balanced'` in Logistic Regression to achieve **99% recall** on the minority `Fail` class (`7.9%` of the dataset).
- **Interactive Deployment:** Packaged the `ColumnTransformer` and `LogisticRegression` model into a single `.joblib` artifact powering a live **Streamlit** web application.

---

## Dataset Description

The dataset (`student_performance.csv`) contains **50,000 rows** and **18 columns**:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `student_id` | Identifier | Unique student ID (`STU00001` – `STU50000`) — dropped before modeling |
| `age` | Numerical | Student age in years (`17` – `25`) |
| `gender` | Categorical | Student gender (`Male`, `Female`, `Other`) |
| `parent_education` | Ordinal | Highest parental education (`High School`, `Diploma`, `Bachelor's`, `Master's`, `Doctorate`) |
| `internet_access` | Binary | Home internet availability (`Yes` / `No`) |
| `study_hours_per_day` | Numerical | Average daily self-study hours (`0.5` – `10.0`) |
| `attendance_percentage` | Numerical | Percentage of scheduled classes attended (`50.0%` – `100.0%`) |
| `sleep_hours_per_day` | Numerical | Average daily sleep duration in hours (`4.0` – `10.0`) |
| `extracurricular_hours` | Numerical | Hours spent on extracurricular activities (`0.0` – `20.0`) |
| `previous_gpa` | Numerical | Prior academic GPA on a 10-point scale (`2.00` – `9.95`) |
| `previous_backlogs` | Numerical | Number of unpassed courses carried over from previous terms (`0` – `5`) |
| `assignment_score` | Numerical | Coursework assignment score (`0` – `100`, weight: `15%`) |
| `quiz_score` | Numerical | Class quiz score (`0` – `100`, weight: `10%`) |
| `midterm_score` | Numerical | Mid-semester exam score (`0` – `100`, weight: `25%`) |
| `final_exam_score` | Numerical | End-of-semester final exam score (`0` – `100`, weight: `50%`) |
| `overall_percentage` | Numerical | Weighted final score — dropped to prevent target leakage |
| `grade` | Categorical | Letter grade (`A+` to `F`) — dropped to prevent target leakage |
| `pass_fail` | Target | Binary outcome: `Pass` (`46,036` / `92.1%`) vs. `Fail` (`3,964` / `7.9%`) |

---

## Machine Learning Pipeline & Methodology

1. **Target & Leakage Removal:**
   - Encoded `pass_fail` as `Pass = 1` and `Fail = 0`.
   - Dropped `student_id`, `overall_percentage`, and `grade` prior to splitting.

2. **Ordinal & Binary Mapping:**
   - Mapped `parent_education` according to academic progression (`High School: 0`, `Diploma: 1`, `Bachelor's: 2`, `Master's: 3`, `Doctorate: 4`).
   - Mapped `internet_access` (`No: 0`, `Yes: 1`).

3. **Stratified Train-Test Split:**
   - Split the dataset **80/20** (`40,000` training samples, `10,000` test samples) using `stratify=y` to preserve the `92.1% / 7.9%` class ratio across both sets.

4. **Missing Value Imputation (Fit on `X_train` Only):**
   - **Mean Imputation:** Applied to `attendance_percentage` and `sleep_hours_per_day`, whose distributions are symmetric (`mean ≈ median`).
   - **Median Imputation:** Applied to `study_hours_per_day`, `extracurricular_hours`, `previous_gpa`, `internet_access`, and `parent_education` to guard against skewness and preserve integer category codes.

5. **Feature Engineering:**
   - Created `pre_final_score` by averaging `assignment_score`, `quiz_score`, and `midterm_score`, then dropped the three individual raw score columns to prevent multicollinearity.

6. **Scikit-Learn Preprocessing & Model Pipeline:**
   - **`ColumnTransformer`:** Applied `StandardScaler` to all numerical/ordinal features and `OneHotEncoder(drop='first', handle_unknown='ignore')` to `gender`.
   - **`LogisticRegression`:** Trained with `class_weight='balanced'` and `random_state=42` inside a unified `Pipeline`.

---

## Model Evaluation & Results

Evaluated on the unseen **10,000-student test set**, the model generalized with virtually zero train–test gap (`98.59%` train accuracy vs. `98.45%` test accuracy; `0.9993` ROC-AUC).

### Classification Report (Test Set)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`0` (`Fail`)** | `0.84` | `0.99` | `0.91` | `793` |
| **`1` (`Pass`)** | `1.00` | `0.98` | `0.99` | `9,207` |
| **Accuracy** | — | — | **`0.98`** | **`10,000`** |
| **Macro Avg** | `0.92` | `0.99` | `0.95` | `10,000` |
| **Weighted Avg** | `0.99` | `0.98` | `0.99` | `10,000` |

### Confusion Matrix Breakdown
- **True Negatives (`789`):** Failing students accurately identified as `Fail` (**99% sensitivity** on at-risk students).
- **False Positives (`4`):** Failing students misclassified as `Pass`.
- **False Negatives (`151`):** Borderline passing students flagged for caution due to balanced class weighting.
- **True Positives (`9,056`):** Passing students accurately classified as `Pass`.

---

## Project Structure

```text
├── student_performance.csv             # Raw dataset (50,000 student records)
├── student_performance_notebook.ipynb  # EDA, preprocessing, training & evaluation notebook
├── student_performance_model.joblib    # Serialized scikit-learn Pipeline (scaler, encoder, classifier)
├── app.py                              # Streamlit web application for real-time predictions
├── requirements.txt                    # Python dependencies for local & cloud deployment
└── README.md                           # Project documentation
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)dannyg2244/student_performance_prediction.git
   cd <your-repo-name>
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL shown in your terminal (typically `http://localhost:8501`), enter a student's academic and behavioral details, and click **Predict Outcome**.

---

## Technologies Used

- **Language:** Python
- **Data Manipulation & Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `LogisticRegression`)
- **Model Serialization:** Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web Deployment:** Streamlit

---

## Future Improvements

- **Early-Intervention Variant:** Train a companion model excluding `final_exam_score` so advisors can flag at-risk students at mid-semester before final exams take place.
- **Probability Threshold Tuning:** Adjust the decision threshold on `predict_proba()` to customize the precision–recall trade-off based on institutional advising capacity.
- **Batch CSV Upload:** Extend the Streamlit app to accept bulk `.csv` uploads for scoring entire cohorts at once.
