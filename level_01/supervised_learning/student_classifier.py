# ==========================================
# STUDENT PASS/FAIL CLASSIFICATION PROJECT
# ==========================================

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ------------------------------------------
# STEP 1: CREATE THE DATASET
# ------------------------------------------

# Each row contains:
# [study_hours, attendance_percentage]

X = np.array([
    [1, 50],
    [2, 55],
    [1, 60],
    [3, 60],
    [2, 65],
    [4, 65],
    [3, 70],
    [5, 70],
    [4, 75],
    [6, 75],
    [5, 80],
    [7, 80],
    [6, 85],
    [8, 85],
    [7, 90],
    [9, 90],
    [8, 95],
    [10, 95],
    [6, 60],
    [2, 40]
])

# 0 = FAIL
# 1 = PASS

y = np.array([
    0, 0, 0, 0, 0,
    0, 0, 1, 0, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 0, 0
])


# ------------------------------------------
# STEP 2: SPLIT THE DATASET
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# ------------------------------------------
# STEP 3: CREATE AND TRAIN THE MODEL
# ------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model training completed!")


# ------------------------------------------
# STEP 4: MAKE PREDICTIONS
# ------------------------------------------

y_pred = model.predict(X_test)

print("\nActual answers:", y_test)
print("Model predictions:", y_pred)