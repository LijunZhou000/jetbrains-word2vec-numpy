import numpy as np
import pandas as pd
import gensim.downloader as api
import ast
import re
from collections import Counter

def extract_text8_from_dataset(dataset):
    """Extracts text content from the text8 dataset"""
    text_content = ""
    for chunk in dataset:
        text_content += str(chunk)
    return text_content

def build_vocabulary(sample_list):
    """Builds a vocabulary from a list of words and creates mappings between words and indices."""
    
    word_counts = Counter(sample_list)
    vocab = [word for word, count in word_counts.items() if count >= 1]
    vocab_size = len(vocab)
    
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    return vocab, word_to_idx, idx_to_word, vocab_size

def one_hot_encode(word_to_idx, vocab_size):
    """One-hot encoding of every word in the vocabulary"""
    sorted_vocab = sorted(word_to_idx.items(), key=lambda x: x[1])
    words = [w for w, _ in sorted_vocab]

    mat = np.zeros((len(words), vocab_size), dtype=np.float32)
    for row_idx, (_, idx) in enumerate(sorted_vocab):
        mat[row_idx, idx] = 1.0

    df = pd.DataFrame(mat, index=words, columns=words)
    return df

def generate_cbow_pairs(sample_list, word_to_idx, window_size=2):
    """Generates (context, target) pairs for CBOW model using a sliding window approach."""
    pairs = []
    
    for i, target_word in enumerate(sample_list):
        if target_word not in word_to_idx:
            continue
            
        start = max(0, i - window_size)
        end = min(len(sample_list), i + window_size + 1)
        context_words = sample_list[start:end]
        context_words = [w for w in context_words if w != target_word and w in word_to_idx]
        
        if context_words:
            pairs.append((context_words, target_word))
    
    return pairs

def softmax(x):
    x = x - np.max(x)
    return np.exp(x) / np.sum(np.exp(x))

def cbow_forward(context_words, target_word, W1, W2, word_to_idx):
    # 1. Convert context to one-hot
    vocab_size = W1.shape[0]
    one_hots = np.zeros((len(context_words), vocab_size))

    for i, w in enumerate(context_words):
        one_hots[i, word_to_idx[w]] = 1

    # 2. Project each one-hot to embedding
    #    (equivalent to selecting rows of W1)
    embeddings = one_hots @ W1   # shape: (context_size, embedding_dim)

    # 3. Average embeddings
    h = embeddings.mean(axis=0)  # shape: (embedding_dim,)

    # 4. Linear layer + softmax
    u = h @ W2                   # shape: (vocab_size,)
    y_pred = softmax(u)

    # 5. One-hot of the target
    y_true = np.zeros(vocab_size)
    y_true[word_to_idx[target_word]] = 1

    # 6. Cross-entropy loss
    loss = -np.log(y_pred[word_to_idx[target_word]] + 1e-9)

    cache = (one_hots, embeddings, h, u, y_pred, y_true)
    return loss, y_pred, cache

def init_weights(vocab_size, embedding_dim):
    W1 = np.random.randn(vocab_size, embedding_dim) * 0.01
    W2 = np.random.randn(embedding_dim, vocab_size) * 0.01
    return W1, W2

def cbow_backward(cache, W1, W2, learning_rate):
    one_hots, embeddings, h, u, y_pred, y_true = cache

    # Gradient of the output layer
    du = y_pred - y_true  # (vocab_size,)

    # Gradients for W2
    dW2 = np.outer(h, du)  # (embedding_dim, vocab_size)

    # Gradient w.r.t. h
    dh = W2 @ du  # (embedding_dim,)

    # Gradient w.r.t. context embeddings
    d_embeddings = dh / len(embeddings)

    # Gradient w.r.t. W1
    dW1 = one_hots.T @ np.tile(d_embeddings, (len(embeddings), 1))

    # Update
    W1 -= learning_rate * dW1
    W2 -= learning_rate * dW2

    return W1, W2

def train_cbow(sample, word_to_idx, idx_to_word, df_pairs, embedding_dim=50, window_size=2, lr=0.05, epochs=5):
    vocab_size = len(word_to_idx)

    W1, W2 = init_weights(vocab_size, embedding_dim)

    for epoch in range(epochs):
        total_loss = 0
        for context, target in df_pairs:
            loss, y_pred, cache = cbow_forward(context, target, W1, W2, word_to_idx)
            W1, W2 = cbow_backward(cache, W1, W2, lr)
            total_loss += loss

        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    return W1, W2