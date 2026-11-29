import numpy as np
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import RFE
from kPCATools import regression_assessment
from datetime import datetime
import sys


# 获取当前时间
current_time = datetime.now()
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
train_variables = np.load("poly_terms_train.npy", allow_pickle=True)
test_variables = np.load("poly_terms_test.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

output_file = "Baseline2 Outputs for regression.txt"
sys.stdout = open(output_file, 'w')
# 打印时间戳
print(f"Current timestamp: {current_time}")

# Lasso -------------------------
print("Lasso:\n")
# Initial LASSO to select variables
lasso = Lasso(alpha=0.01).fit(poly_terms_train, train_labels)
selected_poly_indices = np.where(lasso.coef_ != 0)[0]

selected_poly_indices = list(selected_poly_indices)

# Extract the selected polynomial terms
train_selected_poly_vars = poly_terms_train[:, selected_poly_indices]
test_selected_poly_vars = poly_terms_test[:, selected_poly_indices]

regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels, "lasso")

# SPORE-lasso ------------------------
print("SPORE-lasso:\n")
# Step 1: Initial LASSO to select variables
lasso = Lasso(alpha=0.01).fit(train_variables, train_labels)
selected_vars = np.where(lasso.coef_ != 0)[0]

# Step 2: Index of selected variables
S = selected_vars

# Step 3: Create polynomial features from selected variables
poly = PolynomialFeatures(degree=2, include_bias=True)
train_poly_vars = poly.fit_transform(train_variables[:, S])
test_poly_vars = poly.transform(test_variables[:, S])

# Step 4: Calculate weights for adaptive LASSO
X_new = train_poly_vars
XT_X_new = X_new.T.dot(X_new)
w = np.linalg.inv(XT_X_new + 0.001 * np.eye(XT_X_new.shape[0])).dot(X_new.T).dot(train_labels)

# Step 5: Adaptive LASSO to select polynomial terms
lasso_adaptive = Lasso(alpha=0.001)
weights = np.abs(w)
weights[weights == 0] = 1e-5  # To avoid division by zero

# Adjust train_poly_vars using weights
adjusted_train_poly_vars = train_poly_vars / weights

# Fit the adaptive LASSO model
lasso_adaptive.fit(adjusted_train_poly_vars, train_labels)

# Identify selected polynomial terms
selected_poly_indices = np.where(lasso_adaptive.coef_ != 0)[0]
selected_poly_indices = list(selected_poly_indices)

# Extract the selected polynomial terms
train_selected_poly_vars = train_poly_vars[:, selected_poly_indices]
test_selected_poly_vars = test_poly_vars[:, selected_poly_indices]

regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels, "SPORE-lasso")

# RFE-poly ---------------------------
print("RFE-poly:\n")
estimator = LinearRegression()
selector = RFE(estimator)
selector = selector.fit(poly_terms_train, train_labels)
selected_features = selector.support_

# Create polynomial features for train and test set using selected features
train_selected_poly_vars = poly_terms_train[:, selected_features]
test_selected_poly_vars = poly_terms_test[:, selected_features]

# regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels, "RFE-poly")
regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels,"RFE-poly")

# RFE-var ---------------------------
print("RFE-var:\n")
estimator = LinearRegression()
selector = RFE(estimator)
selector = selector.fit(train_variables, train_labels)
selected_features = selector.support_

# Create polynomial features for train and test set using selected features
train_selected_poly_vars = train_variables[:, selected_features]
test_selected_poly_vars = test_variables[:, selected_features]

# regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels, "RFE-var")
regression_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels,"RFE-var")


sys.stdout.close()
