import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# each row contains:
# [study_hours,
# attendance_percentage]

X = np.array([
    [1, 45],
    [2, 50],
    [1, 60],
    [2, 65],
    [3, 55],
    [3, 75],
    [4, 70],
    [4, 80],
    [5, 65],
    [5, 75],
    [6, 80],
    [6, 90],
    [7, 85],
    [7, 95],
    [8, 90],
    [2, 80],
    [3, 90],
    [4, 95],
    [5, 90],
    [6, 60]
])
# labels:
# 0 = NOT PASS
# 1 = PASS

y = np.array([
    0, 0, 0, 0, 0,
    0, 0, 1, 0, 1,
    1, 1, 1, 1, 1,
    0, 1, 1, 1, 0,
])

print("Dataset loaded successfully!")
print("Number of examples:", len(X))
print("Number of labels:", len(y))



# divide the dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))


# create the model

model = LogisticRegression()
print("Model created successfully!")

# train the model
model.fit(X_train, y_train)
print("model training completed")


# make prediction
prediction = model.predict(X_test)

# calculating accuracy
accuracy = accuracy_score(y_test, prediction)

print ("model accuracy:", accuracy)

# New student information
new_student = np.array([[5, 60]])
# predict examination result
prediction = model.predict(new_student)
# get estimated class probability
probability = model.predict_proba(new_student)

if prediction[0] == 1:
    print("prodiction: pass")
else:
    print("prediction: NOT PASS")
print(
    "Estimated probability of PASS:",
    round(probability[0][1] * 100,1),
    "%"
)
    