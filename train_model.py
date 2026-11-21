import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


# Step 1 - Load and explore the dataset
iris = load_iris()

X = iris.data
y = iris.target

print("=== Step 1: Dataset ===")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names.tolist())
print()


# Step 2 - Split the data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

print("=== Step 2: Train/Test split ===")
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print()


# Step 3 - Create and train the classifier
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("=== Step 3: Training ===")
print("Model trained")
print()


# Step 4 - Make predictions on the test set
y_pred = model.predict(X_test)

print("=== Step 4: Predictions ===")
print("Actual:   ", y_test[:10])
print("Predicted:", y_pred[:10])
print()


# Step 5 - Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

correct = cm[0][0] + cm[1][1] + cm[2][2]
incorrect = len(y_test) - correct

print("=== Step 5: Evaluation ===")
print("Test Accuracy:", accuracy)
print("Correct predictions:", correct)
print("Incorrect predictions:", incorrect)
print()
print("Confusion Matrix (rows = actual, columns = predicted):")
print(cm)
print()


# Step 6 - Save the trained model
joblib.dump(model, "model.joblib")

print("=== Step 6: Save model ===")
print("model.joblib created:", os.path.exists("model.joblib"))
print()


# Step 7 - Load the saved model and use it again
loaded_model = joblib.load("model.joblib")

y_pred_loaded = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

print("=== Step 7: Load and reuse model ===")
print("Original model accuracy:", accuracy)
print("Loaded model accuracy:", loaded_accuracy)
