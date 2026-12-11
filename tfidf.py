
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Create sample text data
texts = [
    "love product",
    "food delicious",
    "service excellent",
    "happy purchase",
    "product bad",
    "food terrible",
    "service poor",
    "disappointed product",
    "product arrived today",
    "restaurant near home",
    "food served afternoon",
    "package contains items"
]

# Initialize TF-IDF
vectorizer = TfidfVectorizer()

# Convert text into numerical features
tfidf_matrix = vectorizer.fit_transform(texts)

# Get feature names (words)
feature_names = vectorizer.get_feature_names_out()

# Convert matrix into DataFrame
df_tfidf = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=feature_names
)

print("TF-IDF Feature Names:")
print(feature_names)

print("\nTF-IDF Matrix:")
print(df_tfidf.round(2))
