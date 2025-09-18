import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
import string

# Download stopwords (only once)
nltk.download('stopwords')
stop_words = set(nltk.corpus.stopwords.words('english'))

# ======================
# 1. Load dataset
# ======================
df = pd.read_csv("D:\project\IMDB Dataset.csv")  # Correct path
print(df.info())
print(df.head())

# ======================
# 2. Clean text function
# ======================
def clean_text(text):
    # lowercase
    text = text.lower()
    # remove punctuation
    text = ''.join([char for char in text if char not in string.punctuation])
    # remove stopwords
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

# Apply cleaning
df['cleaned_review'] = df['review'].apply(clean_text)

print(df[['review', 'cleaned_review']].head())

# ======================
# 3. Prepare Data
# ======================
X = df['cleaned_review']
y = df['sentiment']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ======================
# 4. Train Model
# ======================
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# ======================
# 5. Evaluate Model
# ======================
y_pred = model.predict(X_test_tfidf)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", 
    xticklabels=model.classes_, yticklabels=model.classes_
)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# ======================
# 6. Predict on New Review
# ======================
new_review = input("Enter your review: ")
new_review_cleaned = clean_text(new_review)
new_review_tfidf = vectorizer.transform([new_review_cleaned])
predicted_sentiment = model.predict(new_review_tfidf)

print(f"🎯 Predicted Sentiment: {predicted_sentiment[0]}")
