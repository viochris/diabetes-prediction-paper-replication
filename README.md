# 🩺 Diabetes Prediction: Academic Replication with Random Forest, SMOTE & Streamlit

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Random Forest](https://img.shields.io/badge/Model-Random%20Forest-yellowgreen?style=flat)
![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE-4051B5?style=flat)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Academic%20Replication-purple?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

## 📌 Overview

This repository replicates the methodology of a study on diabetes prediction and turns the result into a working web app. It has two parts: a research notebook (`ml-prediction-diabetic-code.ipynb`) that compares five classifiers, and a Streamlit app that serves the trained Random Forest model.

**Reference:** This project follows the workflow of a published study, prepared for academic learning.

The notebook covers exploratory data analysis, invalid-zero cleaning, MinMax scaling, SMOTE oversampling, a 5-model comparison across 8 train and test split ratios, 10-fold cross-validation, and a final Random Forest model.

> **⚠️ Note:** This is the replication version. It intentionally applies preprocessing to the whole dataset to follow the paper, which causes **data leakage** and inflates the metrics. For a version that splits before scaling and SMOTE and is tuned for recall, see the [Diabetes Prediction Fine-Tuned Project](https://github.com/viochris/Diabetes-prediction-fine-tuned-project). This project is not a medical device.

The data is the Pima Indians Diabetes Database, originally from the National Institute of Diabetes and Digestive and Kidney Diseases and shared through the UCI Machine Learning Repository. This project uses the [Kaggle copy by mragpavank](https://www.kaggle.com/datasets/mragpavank/diabetes). The notebook is also published on Kaggle: **[Open the notebook](https://www.kaggle.com/code/viochristian/ml-prediction-diabetic-code)**

### ✨ Key Features
* 📊 **Exploratory data analysis.** Summary statistics, an invalid-zero audit, a correlation heatmap, class distribution plots, and feature importance.
* 🥊 **5-model comparison.** K-Nearest Neighbors, Gaussian Naive Bayes, Random Forest, Logistic Regression, and XGBoost.
* 🔁 **8 split scenarios.** Every model is tested with training sizes from 80% down to 10%.
* 🖥️ **Interactive web app.** Eight health inputs, a color-coded result, and the probability of the predicted class.
* 💾 **Reusable artifacts.** The scaler and model are saved with `joblib`.

---

## 🎯 Context & Problem Statement

Published results are easier to trust and to build on when they can be reproduced. Replicating a study also shows how much its preprocessing choices affect the reported numbers.

### 🏥 The Problem
1. **Missing values are disguised as zeros.** `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` contain physiologically implausible zeros.
2. **The classes are imbalanced.** The data has 500 non-diabetic and 268 diabetic records.
3. **A result in a paper is not a usable tool.** Someone who does not write code cannot try the model from a notebook.

### 💡 The Solution
1. 🧼 **Cleaning invalid zeros.** The zeros are replaced with the column mean.
2. ⚖️ **Balancing the classes.** SMOTE produces 500 records per class.
3. 🧪 **Following the reference workflow.** Scaling and SMOTE are applied globally before splitting.
4. 🖥️ **Serving through an app.** A Streamlit form returns a prediction from the saved model.

---

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Data source** | [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/mragpavank/diabetes) | 768 records with 8 features and 1 binary target |
| **Data processing** | Pandas, NumPy | Loading, cleaning, and imputation |
| **Visualization** | Matplotlib, Seaborn | EDA plots, confusion matrices, and comparison charts |
| **Preprocessing** | `MinMaxScaler` | Scales all features |
| **Imbalanced data** | imbalanced-learn (`SMOTE`) | Oversamples the minority class |
| **Modeling** | scikit-learn, XGBoost | 5-model comparison |
| **Final model** | `RandomForestClassifier` | The deployed prediction model |
| **Interface** | Streamlit | Web app |
| **Serialization** | joblib | Persists the scaler and model |

---

## 📊 Quantitative Metrics

### 🥊 Average Across 8 Split Scenarios

| Model | Accuracy | Recall | Precision | 10-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **80.24%** | **80.13%** | **80.88%** | **81.8%** |
| XGBoost | 77.38% | 77.38% | 77.75% | 80.1% |
| K-Nearest Neighbors | 76.08% | 76.13% | 77.00% | 79.2% |
| Logistic Regression | 74.51% | 74.50% | 74.50% | 74.2% |
| Naive Bayes | 70.47% | 70.38% | 70.63% | 72.3% |

### 🔁 Random Forest per Split

| Training | Accuracy | Recall | Precision |
| :---: | :---: | :---: | :---: |
| 80% | 82.50% | 82% | 83% |
| **70%** | **83.67%** | **84%** | **84%** |
| 60% | 81.00% | 81% | 82% |
| 50% | 80.40% | 80% | 81% |
| 40% | 80.17% | 80% | 81% |
| 30% | 78.71% | 79% | 79% |
| 20% | 78.00% | 78% | 79% |
| 10% | 77.44% | 77% | 78% |

### 🏁 Final Model (70/30 Split, n=300)

| | Predicted non-diabetic | Predicted diabetic |
| :--- | :---: | :---: |
| **Actual non-diabetic** | 123 | 27 |
| **Actual diabetic** | 22 | 128 |

Accuracy is 83.67%, recall for the diabetic class is 85.33%, precision is 82.58%, and ROC-AUC is 0.925. This is the best of the 8 scenarios, and the test set contains synthetic records.

---

## 🔍 Interpretability Highlights

| Feature | Importance |
| :--- | :---: |
| **Glucose** | **0.259** |
| BMI | 0.168 |
| Age | 0.129 |
| DiabetesPedigreeFunction | 0.121 |
| BloodPressure | 0.087 |
| Pregnancies | 0.084 |
| Insulin | 0.083 |
| SkinThickness | 0.070 |

These values come from a Random Forest fitted on the full dataset during analysis. They show what the model relies on, not what causes diabetes.

---

## 📷 Screenshots

### Web Application Interface
![Diabetes App UI](assets/diabetes_app_ui.png)
*Streamlit form for entering patient data and getting an instant prediction.*

---

## 📦 Output Artifacts

| File | Format | What it is |
| :--- | :--- | :--- |
| `scaler.joblib` | joblib | `MinMaxScaler` fitted on the whole dataset |
| `model_rf.joblib` | joblib | Random Forest classifier with 100 trees |

---

## 🏗️ Architecture & Data Flow

### 🔄 End to End Flowchart

```mermaid
flowchart TD
    A["diabetes.csv (Kaggle dataset)"] --> B["Cleaning (zeros to mean)"]
    B --> C["EDA"]
    C --> D["Global MinMax Scaling"]
    D --> E["Global SMOTE"]
    E --> F["5 Models x 8 Splits, 10-Fold CV"]
    F --> G["Final Random Forest (70/30)"]
    G --> H["Serialization (joblib)"]
    H --> I["Streamlit App"]
```

### 📂 Project Structure

```text
├── app/
│   ├── app.py                             # Streamlit interface
│   ├── model.py                           # Artifact loading and inference
│   └── preprocess.py                      # Input ordering
├── assets/
│   └── diabetes_app_ui.png                # App screenshot
├── models/
│   ├── scaler.joblib                      # Saved MinMaxScaler
│   └── model_rf.joblib                    # Saved Random Forest model
├── notebooks/
│   └── ml-prediction-diabetic-code.ipynb  # Replication study
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python** 3.10 to 3.12
* **Package Manager** pip

### 🅰️ Run It on Kaggle (No Local Setup Needed)
Open the published notebook, where the dataset is read from `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv`.

**[Open the notebook on Kaggle](https://www.kaggle.com/code/viochristian/ml-prediction-diabetic-code)**

### 🅱️ Run It Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/Diabetes-prediction-paper-replication.git
cd Diabetes-prediction-paper-replication
```

#### 2. Create and Activate a Virtual Environment
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Run the App
Run this from the repository root, because the model paths are relative.
```bash
streamlit run app/app.py
```
Then open `http://localhost:8501`.

#### 5. Run the Notebook (Optional)
Download the dataset from Kaggle and change the path `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv` in the notebook to your local file.
```bash
jupyter notebook notebooks/ml-prediction-diabetic-code.ipynb
```

---

## ✅ Conclusion

Under the replicated workflow, Random Forest is the strongest of the five models, with 80.24% average accuracy and 83.67% at its best split. These numbers describe the replication setup and should not be read as performance on new patients.

---

## 💪 Strengths
* **Transparent about leakage.** The limitation is stated in both the notebook and this README.
* **Broad comparison.** Five models are tested across eight split ratios.
* **Ready to run.** The trained artifacts and app are included.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Hardcoded dataset path.** The notebook points to a Kaggle input path.
* **No missing-value handling in the app.** An entered 0 is used as a real value.
* **No automated tests or deployment.** The app has to be run locally.

### 🔬 Model & Domain Limitations
* **Data leakage.** Mean imputation, scaling, and SMOTE are all applied before splitting.
* **Synthetic test records.** The test sets and cross-validation folds include SMOTE samples.
* **Best-case reporting.** The final model uses the split with the highest accuracy.
* **Small and narrow dataset.** All records are from female patients of Pima Indian heritage aged 21 and above.
* **Uncalibrated probability.** The "Confidence" in the app is not a measured medical risk.

---

## 🚀 Future Work
* **Compare with a leakage-free run.** Report both results side by side to show the effect of leakage.
* **Use a pipeline.** Fit imputation, scaling, and SMOTE inside each training fold.
* **Add explanations.** Use SHAP or LIME for individual predictions.
* **Validate the inputs.** Handle impossible values in the form.
* **Deploy and test.** Publish the app and add automated tests.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
**Authors:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe) and Stefanus Loveniko P.S.

*"Bridging the gap between academic research and practical deployment."*
