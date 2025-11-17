pip install scikit-learn pandas matplotlib genism

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import gensim.downloader as api

# 1. Load a pre-trained model
# We use 'glove-wiki-gigaword-50' (50 dimensions) because it's smaller and faster for labs
# compared to the Google News 300 dataset.
print("Loading word vectors... (this might take a minute)")
model = api.load("glove-wiki-gigaword-50")

# 2. Find semantic similarities
print("\n--- Semantic Similarities ---")
words_to_check = ['king', 'queen', 'man', 'woman', 'apple', 'banana', 'orange']

# Example: What is the most similar word to 'king'?
print(f"Most similar to 'king': {model.most_similar('king', topn=1)}")

# Example: King - Man + Woman = ? (Should be Queen)
result = model.most_similar(positive=['woman', 'king'], negative=['man'], topn=1)
print(f"King - Man + Woman = {result[0][0]}")

# 3. Visualize with PCA
def plot_embeddings(model, words):
    # Extract vectors for the chosen words
    word_vectors = np.array([model[w] for w in words])
    
    # Reduce dimensions from 50 to 2 using PCA
    pca = PCA(n_components=2)
    result = pca.fit_transform(word_vectors)
    
    # Plotting
    plt.figure(figsize=(8, 6))
    plt.scatter(result[:, 0], result[:, 1], color='blue')
    
    for i, word in enumerate(words):
        plt.annotate(word, xy=(result[i, 0], result[i, 1]), fontsize=12)
        
    plt.title("Word Embeddings Visualized (PCA)")
    plt.grid(True)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.show()

# Run visualization
plot_embeddings(model, words_to_check)