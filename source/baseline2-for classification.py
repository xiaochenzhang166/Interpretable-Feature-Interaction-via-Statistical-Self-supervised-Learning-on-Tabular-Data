import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from kPCATools import classification_assessment
from datetime import datetime
import sys
# 获取当前时间
current_time = datetime.now()

output_file = "Baseline Outputs for classification.txt"
sys.stdout = open(output_file, 'w')
# 打印时间戳
print(f"Current timestamp: {current_time}")

train_variables = np.load("selected_variables_train.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_variables = np.load("selected_variables_test.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

# Function to calculate RSS
def calculate_rss(model, X, y):
    y_pred = model.predict(X)
    rss = 1 - accuracy_score(y, y_pred)
    return rss

# Forward-Backward Selection
def spore_foba(train_X, train_labels, epsilon=0.01, max_iter=100):
    n_samples, n_features = train_X.shape
    poly = PolynomialFeatures(2, include_bias=False)
    train_poly_vars = poly.fit_transform(train_X)

    # Initial active set T
    active_set = set()
    all_indices = set(range(train_poly_vars.shape[1]))

    # Initial model
    model = SVC()
    model.fit(np.ones((n_samples, 1)), train_labels)
    current_rss = calculate_rss(model, np.ones((n_samples, 1)), train_labels)

    # Iteratively add or remove features
    for _ in range(max_iter):
        best_rss_drop = 0
        best_feature = None
        best_action = None

        # Forward step: try adding each feature
        for feature in all_indices - active_set:
            trial_set = list(active_set) + [feature]
            model.fit(train_poly_vars[:, trial_set], train_labels)
            new_rss = calculate_rss(model, train_poly_vars[:, trial_set], train_labels)
            rss_drop = current_rss - new_rss

            if rss_drop > best_rss_drop:
                best_rss_drop = rss_drop
                best_feature = feature
                best_action = 'add'

        # Backward step: try removing each feature
        for feature in active_set:
            trial_set = list(active_set - {feature})
            if not trial_set:  # Avoid removing the last feature
                continue
            model.fit(train_poly_vars[:, trial_set], train_labels)
            new_rss = calculate_rss(model, train_poly_vars[:, trial_set], train_labels)
            rss_increase = new_rss - current_rss

            if rss_increase < best_rss_drop:
                best_rss_drop = rss_increase
                best_feature = feature
                best_action = 'remove'

        # Update active set and RSS
        if best_action == 'add' and best_rss_drop > epsilon:
            active_set.add(best_feature)
            current_rss -= best_rss_drop
        elif best_action == 'remove' and best_rss_drop < epsilon:
            active_set.remove(best_feature)
            current_rss += best_rss_drop
        else:
            break

    return list(active_set), poly

selected_features, poly = spore_foba(train_variables, train_labels)

# Create polynomial features for train and test set using selected features
train_selected_poly_vars = poly.transform(train_variables)[:, selected_features]
test_selected_poly_vars = poly.transform(test_variables)[:, selected_features]

classification_assessment.assessment(train_selected_poly_vars, train_labels, test_selected_poly_vars, test_labels, "SPORE-FOBA")
sys.stdout.close()
