# 🏦 Loan Status Predictor API

A production-ready machine learning backend that predicts whether a loan application will be **Approved** or **Not Approved**. This project uses a **Support Vector Classifier (SVC)** served through a high-performance **FastAPI** interface.

## 🚀 Key Features

* **Automated Pipeline**: Handles numerical scaling and categorical one-hot encoding in a single `joblib` artifact.
* **Robust Preprocessing**: Uses `SimpleImputer` to handle missing values (median for numbers, most frequent for categories).
* **FastAPI Backend**: Utilizes modern Python `lifespan` events to load the model into memory once at startup.
* **Strict Validation**: Uses Pydantic schemas (`schemas.py`) to ensure incoming application data is correctly formatted.

## 📁 Project Structure

```text
loan-status-predictor/
├── data/               # Contains Loan_prediction.csv
├── models/             # Saved pipeline (loan_status_model.joblib)
├── src/                # Source code
│   ├── main.py         # API entry point
│   ├── train.py        # ML Training & Pipeline logic
│   └── schemas.py      # Pydantic data validation
├── requirements.txt    # Project dependencies
└── .gitignore          # Git exclusion rules

```

## 🛠️ Installation & Setup

1. **Clone the repository**:
```bash
git clone https://github.com/shounakk05/Diabetes-predictor.git
cd Diabetes-predictor

```


2. **Set up the virtual environment**:
```bash
python -m venv venv
source venv/Scripts/activate  # On Git Bash

```


3. **Install dependencies**:
```bash
pip install -r requirements.txt

```



## 📈 Usage

### 1. Training the Model

Before starting the server, you must train the model to generate the `.joblib` file in the `models/` folder:

```bash
python src/train.py

```

### 2. Launching the API

Start the FastAPI development server:

```bash
fastapi dev src/main.py

```

The server will start at `http://127.0.0.1:8000`.

## 📡 API Endpoints

### **POST /predict**

Submit applicant details to check loan eligibility.

**Sample Request Body (JSON):**

```json
{
  "Loan_ID": "LP001002",
  "Gender": "Male",
  "Married": "No",
  "Dependents": 0,
  "Education": "Graduate",
  "Self_Employed": "No",
  "ApplicantIncome": 5849,
  "CoapplicantIncome": 0,
  "LoanAmount": 128,
  "Loan_Amount_Term": 360,
  "Credit_History": 1,
  "Property_Area": "Urban"
}

```

**Interactive Docs:**
Test the API directly by visiting `http://127.0.0.1:8000/docs`.

## 🧪 Technical Implementation

* **Data Transformation**: Uses `ColumnTransformer` to apply `StandardScaler` to numerical data and `OneHotEncoder` to categorical data.
* **Model**: `SVC` (Support Vector Classifier) with an RBF kernel.
* **Deployment**: The model is bundled into a `Pipeline` object to ensure that preprocessing in the API is identical to the training phase, preventing "Training-Serving Skew."

---

*Note: This project is part of a modular MLOps learning path.*

---

