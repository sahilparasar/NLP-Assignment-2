pip install scikit-learn pandas matplotlib genism

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# 1. Create a small dataset (Corpus)
corpus = [
    "The movie was excellent and the acting was great.",
    "I did not like the movie it was boring.",
    "The plot was boring but the acting was okay.",
    "Excellent movie with great plot."
]

print("--- Original Corpus ---")
for i, doc in enumerate(corpus):
    print(f"Doc {i}: {doc}")
print("-" * 30)

# --- A. Count Vectorization (Bag of Words) ---
print("\n1. Count Vectorization (Bag of Words)")
# Counts how many times a word appears
count_vec = CountVectorizer()
bow_matrix = count_vec.fit_transform(corpus)

# Convert to DataFrame for better visualization
df_bow = pd.DataFrame(bow_matrix.toarray(), columns=count_vec.get_feature_names_out())
print(f"Shape: {df_bow.shape}")
print(df_bow)

# --- B. TF-IDF Representation ---
print("\n2. TF-IDF Representation")
# Weighs words: High weight = unique/important, Low weight = common words (like 'the')
tfidf_vec = TfidfVectorizer()
tfidf_matrix = tfidf_vec.fit_transform(corpus)

df_tfidf = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_vec.get_feature_names_out())
print(f"Shape: {df_tfidf.shape}")
print(df_tfidf.round(2)) # Rounding for readability

# --- C. N-Grams (Bigrams) ---
print("\n3. N-Grams (Bi-grams)")
# Looks at pairs of words (e.g., "movie was", "was excellent")
ngram_vec = CountVectorizer(ngram_range=(2, 2))
ngram_matrix = ngram_vec.fit_transform(corpus)

df_ngram = pd.DataFrame(ngram_matrix.toarray(), columns=ngram_vec.get_feature_names_out())
print(f"Shape: {df_ngram.shape}")
print(df_ngram.iloc[:, :5]) # Printing first 5 columns only to save space