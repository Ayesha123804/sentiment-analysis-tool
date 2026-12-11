
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report, f1_score


# =====================================
# STEP 1: CREATE DATASET
# =====================================

data = {
    "text": [

        # Positive reviews
        "I love this product",
        "This food is delicious",
        "The service was excellent",
        "I am very happy with this purchase",
        "This product is amazing",
        "The restaurant is wonderful",
        "I really enjoyed the meal",
        "The quality is fantastic",
        "The experience was great",
        "This is the best product",
        "The food tastes awesome",
        "Very good service",

        # Negative reviews
        "The product is very bad",
        "This food is terrible",
        "The service was poor",
        "I am disappointed with this product",
        "This product is awful",
        "The restaurant is horrible",
        "I hate this product",
        "The food tastes disgusting",
        "The experience was worst",
        "This is the worst product",
        "The quality is bad",
        "Very poor service",

        # Neutral reviews
        "The product arrived today",
        "The restaurant is near my home",
        "The food was served at 2 PM",
        "The package contains two items",
        "The product is available in blue",
        "The restaurant opens at 9 AM",
        "The order contains three products",
        "The delivery arrived on Monday",
        "The table is near the window",
        "The product weighs two kilograms",
        "The restaurant has ten tables",
        "The package was delivered today"
    ],

    "sentiment": (
        ["positive"] * 12 +
        ["negative"] * 12 +
        ["neutral"] * 12
    )
}


df = pd.DataFrame(data)


# =====================================
# STEP 2: SEPARATE INPUT AND OUTPUT
# =====================================

X = df["text"]
y = df["sentiment"]


# =====================================
# STEP 3: SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# =====================================
# STEP 4: LOGISTIC REGRESSION MODEL
# =====================================

lr_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# Train Logistic Regression
lr_model.fit(X_train, y_train)

# Predict
lr_predictions = lr_model.predict(X_test)

# Calculate accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

# Calculate F1-score
lr_f1 = f1_score(
    y_test,
    lr_predictions,
    average="macro",
    zero_division=0
)


# =====================================
# STEP 5: SVM MODEL
# =====================================

svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LinearSVC())
])


# Train SVM
svm_model.fit(X_train, y_train)
# Save trained model
joblib.dump(svm_model, "sentiment_model.pkl")

print("Model saved successfully!")

# Predict
svm_predictions = svm_model.predict(X_test)

# Calculate accuracy
svm_accuracy = accuracy_score(y_test, svm_predictions)

# Calculate F1-score
svm_f1 = f1_score(
    y_test,
    svm_predictions,
    average="macro",
    zero_division=0
)


# =====================================
# STEP 6: MODEL COMPARISON
# =====================================

print("\n========== MODEL COMPARISON ==========")

print("\nLogistic Regression")
print("Accuracy:", lr_accuracy)
print("Macro F1-score:", lr_f1)

print("\nSVM")
print("Accuracy:", svm_accuracy)
print("Macro F1-score:", svm_f1)


# Compare models
if svm_f1 > lr_f1:
    print("\nSVM performed better based on Macro F1-score")

elif lr_f1 > svm_f1:
    print("\nLogistic Regression performed better based on Macro F1-score")

else:
    print("\nBoth models have the same Macro F1-score")


# =====================================
# STEP 7: CLASSIFICATION REPORT
# =====================================

print("\n========== SVM CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))


# =====================================
# STEP 8: TEST NEW REVIEWS
# =====================================

reviews = [
    "This product is amazing",
    "I hate this food",
    "The restaurant opens at 10 AM",
    "The food is wonderful",
    "The product is terrible"
]


predictions = svm_model.predict(reviews)


print("\n========== SENTIMENT PREDICTIONS ==========")

for review, prediction in zip(reviews, predictions):

    print("Review:", review)

    print("Predicted Sentiment:", prediction)

    print("--------------------------------")
