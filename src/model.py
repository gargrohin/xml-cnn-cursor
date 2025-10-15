"""
XML-CNN Model Implementation

Based on the paper:
"Deep Learning for Extreme Multi-label Text Classification"
by Liu et al. (2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicMaxPooling(nn.Module):
    """
    Dynamic max pooling layer that divides feature maps into p chunks
    and performs max pooling on each chunk separately.
    """
    def __init__(self, num_chunks=3):
        super(DynamicMaxPooling, self).__init__()
        self.num_chunks = num_chunks
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, num_filters, seq_len)
        
        Returns:
            Tensor of shape (batch_size, num_filters * num_chunks)
        """
        batch_size, num_filters, seq_len = x.size()
        
        # Calculate chunk size
        chunk_size = seq_len // self.num_chunks
        
        # If seq_len is not divisible by num_chunks, handle remainder
        pooled_chunks = []
        for i in range(self.num_chunks):
            start_idx = i * chunk_size
            if i == self.num_chunks - 1:
                # Last chunk takes all remaining elements
                end_idx = seq_len
            else:
                end_idx = (i + 1) * chunk_size
            
            chunk = x[:, :, start_idx:end_idx]
            # Max pool over the chunk
            pooled = F.max_pool1d(chunk, kernel_size=chunk.size(2))
            pooled_chunks.append(pooled.squeeze(2))
        
        # Concatenate all chunks
        output = torch.cat(pooled_chunks, dim=1)
        return output


class XMLCNN(nn.Module):
    """
    XML-CNN: Deep Learning for Extreme Multi-label Text Classification
    
    Architecture:
    1. Embedding layer
    2. Multiple convolutional layers with different filter sizes
    3. Dynamic max pooling
    4. Hidden bottleneck layer
    5. Output layer with sigmoid activation
    """
    
    def __init__(
        self,
        vocab_size,
        num_labels,
        embedding_dim=300,
        filter_sizes=[2, 3, 4, 5],
        num_filters=128,
        num_pooling_chunks=3,
        hidden_dim=512,
        dropout=0.5,
        pretrained_embeddings=None
    ):
        """
        Args:
            vocab_size: Size of vocabulary
            num_labels: Number of labels
            embedding_dim: Dimension of word embeddings
            filter_sizes: List of filter window sizes
            num_filters: Number of filters per filter size
            num_pooling_chunks: Number of chunks for dynamic max pooling
            hidden_dim: Dimension of hidden bottleneck layer
            dropout: Dropout probability
            pretrained_embeddings: Optional pretrained embedding matrix
        """
        super(XMLCNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters
        self.num_pooling_chunks = num_pooling_chunks
        self.hidden_dim = hidden_dim
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        
        # Convolutional layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=fs,
                padding=0
            )
            for fs in filter_sizes
        ])
        
        # Dynamic max pooling
        self.pooling = DynamicMaxPooling(num_chunks=num_pooling_chunks)
        
        # Calculate the size after pooling
        # Each filter produces num_pooling_chunks features
        pooled_size = len(filter_sizes) * num_filters * num_pooling_chunks
        
        # Hidden bottleneck layer
        self.hidden = nn.Linear(pooled_size, hidden_dim)
        self.hidden_activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.output = nn.Linear(hidden_dim, num_labels)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len)
        
        Returns:
            Output tensor of shape (batch_size, num_labels)
        """
        # Embedding: (batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)
        
        # Transpose for conv1d: (batch_size, embedding_dim, seq_len)
        embedded = embedded.transpose(1, 2)
        
        # Apply convolutions and pooling
        conv_outputs = []
        for conv in self.convs:
            # Convolution: (batch_size, num_filters, seq_len - filter_size + 1)
            conv_out = conv(embedded)
            # ReLU activation
            conv_out = F.relu(conv_out)
            # Dynamic max pooling: (batch_size, num_filters * num_pooling_chunks)
            pooled = self.pooling(conv_out)
            conv_outputs.append(pooled)
        
        # Concatenate all filter outputs
        # (batch_size, len(filter_sizes) * num_filters * num_pooling_chunks)
        concatenated = torch.cat(conv_outputs, dim=1)
        
        # Hidden bottleneck layer
        hidden_out = self.hidden(concatenated)
        hidden_out = self.hidden_activation(hidden_out)
        hidden_out = self.dropout(hidden_out)
        
        # Output layer with sigmoid activation
        output = self.output(hidden_out)
        # Note: We don't apply sigmoid here for numerical stability
        # BCEWithLogitsLoss will apply it internally
        
        return output
    
    def predict(self, x, threshold=0.5):
        """
        Predict labels for input
        
        Args:
            x: Input tensor of shape (batch_size, seq_len)
            threshold: Threshold for binary classification
        
        Returns:
            Binary predictions of shape (batch_size, num_labels)
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        predictions = (probs > threshold).float()
        return predictions
    
    def predict_top_k(self, x, k=5):
        """
        Predict top-k labels for input
        
        Args:
            x: Input tensor of shape (batch_size, seq_len)
            k: Number of top labels to return
        
        Returns:
            Tuple of (top_k_indices, top_k_scores)
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        top_k_scores, top_k_indices = torch.topk(probs, k, dim=1)
        return top_k_indices, top_k_scores


def create_model(config):
    """
    Factory function to create XML-CNN model from config
    
    Args:
        config: Dictionary containing model configuration
    
    Returns:
        XMLCNN model instance
    """
    return XMLCNN(
        vocab_size=config['vocab_size'],
        num_labels=config['num_labels'],
        embedding_dim=config.get('embedding_dim', 300),
        filter_sizes=config.get('filter_sizes', [2, 3, 4, 5]),
        num_filters=config.get('num_filters', 128),
        num_pooling_chunks=config.get('num_pooling_chunks', 3),
        hidden_dim=config.get('hidden_dim', 512),
        dropout=config.get('dropout', 0.5),
        pretrained_embeddings=config.get('pretrained_embeddings', None)
    )


