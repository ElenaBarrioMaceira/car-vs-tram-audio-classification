from src.train import load_features, split_data, select_best_svm


# --------------------------------------------------
# 1. LOAD FEATURES
# --------------------------------------------------

X, y, groups = load_features(
    "data/processed/test_features.csv"
)


# --------------------------------------------------
# 2. SPLIT DATASET
# --------------------------------------------------

X_train, X_val, X_test, y_train, y_val, y_test = split_data(
    X, y, groups
)


# --------------------------------------------------
# 3. CHECK CLASS DISTRIBUTION
# --------------------------------------------------

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())

print("\nTest class distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 4. CHECK RECORDING USERS
# --------------------------------------------------

train_users = set(groups.loc[X_train.index])
val_users = set(groups.loc[X_val.index])
test_users = set(groups.loc[X_test.index])

print("\nRecording user checks:")

print(
    "Train / Validation overlap:",
    train_users.intersection(val_users)
)

print(
    "Train / Test overlap:",
    train_users.intersection(test_users)
)

print(
    "Validation / Test overlap:",
    val_users.intersection(test_users)
)

# --------------------------------------------------
# 5. COMPARE SVM CONFIGURATIONS
# --------------------------------------------------

best_model = select_best_svm(
    X_train,
    y_train,
    X_val,
    y_val
)