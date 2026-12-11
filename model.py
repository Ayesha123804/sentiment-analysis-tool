
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Create dataset
data = {
    "text": [
        "I love this product",
        "This food is delicious",
        "The service was excellent",
        "I am very happy with this purchase",
        "The product is very bad",
        "This food is terrible",
        "The service was poor",
        "I am disappointed with this product",
        "The product arrived today",
        "The restaurant is near my home",
        "The food was served at 2 PM",
        "The package contains two items"
    ],

    "sentiment": [
        "positive", "positive", "positive", "positive",
        "negative", "negative", "negative", "negative",
        "neutral", "neutral", "neutral", "neutral"
    ]
}

df = pd.DataFrame(data)

# Step 2: Separate input and output
X = df["text"]
y = df["sentiment"]

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 4: Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 5: Train the model
model.fit(X_train, y_train)

print("Model training completed!")

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Test with new text
new_text = ["This product is amazing"]

prediction = model.predict(new_text)

print("\nNew Review:", new_text[0])
print("Predicted Sentiment:", prediction[0])
