from src.train import train_svm
from src.evaluate import evaluate_model, plot_confusion_matrix


# Example training data
X_train = [
    [0.12, 0.08, 1500],
    [0.15, 0.07, 1700],
    [0.25, 0.05, 2500],
    [0.22, 0.04, 2300]
]

y_train = [
    "car",
    "car",
    "tram",
    "tram"
]


# Example test data
X_test = [
    [0.13, 0.07, 1600],
    [0.23, 0.05, 2400]
]

y_test = [
    "car",
    "tram"
]


# Train the model
model = train_svm(X_train, y_train)


# Evaluate the model
evaluate_model(model, X_test, y_test)


# Plot confusion matrix
plot_confusion_matrix(model, X_test, y_test)