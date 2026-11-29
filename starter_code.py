"""
Starter Code: Scaled Dot-Product Attention in Pure NumPy
Topic: Attention Mechanism in Transformers Explained with Simple NumPy Code
"""

import numpy as np

def softmax(x, axis=-1):
    """Compute softmax values for each sets of scores in x along the specified axis."""
    # TODO: Implement numerically stable softmax (subtract max for stability)
    pass

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Computes scaled dot-product attention.
    
    Args:
        Q: Queries of shape (batch_size, seq_len, d_k)
        K: Keys of shape (batch_size, seq_len, d_k)
        V: Values of shape (batch_size, seq_len, d_v)
        mask: Optional mask tensor of shape (seq_len, seq_len)
        
    Returns:
        output: Context-enriched vectors of shape (batch_size, seq_len, d_v)
        attention_weights: Normalized attention scores of shape (batch_size, seq_len, seq_len)
    """
    d_k = Q.shape[-1]
    
    # TODO 1: Compute raw similarity scores using matrix multiplication of Q and transposed K
    # Hint: Use np.matmul or the @ operator. Transpose the last two dimensions of K.
    scores = None
    
    # TODO 2: Scale scores by the square root of d_k and apply mask if provided
    
    # TODO 3: Apply softmax to get attention weights, then compute weighted sum with V
    attention_weights = None
    output = None
    
    return output, attention_weights

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Dummy data: Batch size = 1, Sequence length = 4, Feature dimension = 8
    batch_size, seq_len, d_model = 1, 4, 8
    
    X = np.random.randn(batch_size, seq_len, d_model)
    print("Input shape:", X.shape)
    
    # Test your implementation
    # out, weights = scaled_dot_product_attention(X, X, X)
    # print("Output shape:", out.shape)
    # print("Attention weights sum per row:", np.sum(weights, axis=-1))

