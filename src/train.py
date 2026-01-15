import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
import joblib

# Load dataset
data = pd.read_csv('data/Loan_prediction.csv')

# Mapping labels
data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

# Splitting features and label
X = data.drop('Loan_Status', axis = 1)
y = data['Loan_Status']

# Column types distribution
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

# Preprocessing num and cat columns
num_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('imputer', SimpleImputer(strategy='median'))
])
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# preprocessing both columns
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', SVC(C = 0.01, kernel = 'rbf'))
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the training data
full_pipeline.fit(X_train, y_train)

# Save the trained model
joblib.dump(full_pipeline, 'models/loan_status_model.joblib')
print("Model Saved")