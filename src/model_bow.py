"""
XML-CNN model adapted for bag-of-words (BOW) features
Since we have sparse BOW features instead of raw text, we adapt the model:
1. Use bag-of-words as input (sparse or dense)
2. Project BOW to embedding space
3. Apply CNN layers
4. Rest of architecture remains the same
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class XMLCNN_BOW(nn.Module):
    """
    XML-CNN adapted for bag-of-words input
    
    Architecture:
    1. BOW Projection Layer: projects sparse BOW to dense embedding
    2. Reshape to sequence-like representation
    3. Convolutional layers with multiple filter sizes
    4. Dynamic max pooling
    5. Hidden layer with bottleneck
    6. Output layer with sigmoid activation
    """
    
    def __init__(self, vocab_size, num_labels, embedding_dim=300,
                 num_filters=128, filter_sizes=[2, 4, 8], 
                 hidden_dim=512, dropout=0.5, pool_size=4):
        """
        Args:
            vocab_size: int - size of vocabulary (number of BOW features)
            num_labels: int - number of output labels
            embedding_dim: int - dimension of embedding space
            num_filters: int - number of filters per filter size
            filter_sizes: list of ints - convolutional filter sizes
            hidden_dim: int - hidden layer dimension
            dropout: float - dropout probability
            pool_size: int - dynamic max pooling size per filter
        """
        super(XMLCNN_BOW, self).__init__()
        
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.num_filters = num_filters
        self.filter_sizes = filter_sizes
        self.hidden_dim = hidden_dim
        self.pool_size = pool_size
        
        # Project BOW to embedding space
        # This acts similar to an embedding layer but for continuous BOW features
        self.bow_projection = nn.Linear(vocab_size, embedding_dim)
        
        # Batch normalization for BOW features
        self.bow_bn = nn.BatchNorm1d(embedding_dim)
        
        # Convolutional layers for different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embedding_dim,
                     out_channels=num_filters,
                     kernel_size=fs)
            for fs in filter_sizes
        ])
        
        # Batch normalization for conv outputs
        self.conv_bns = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        # Hidden layer (bottleneck)
        total_filters = num_filters * len(filter_sizes) * pool_size
        self.fc1 = nn.Linear(total_filters, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        # Output layer
        self.fc2 = nn.Linear(hidden_dim, num_labels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier/He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, bow_features):
        """
        Forward pass
        
        Args:
            bow_features: FloatTensor of shape (batch_size, vocab_size)
                         BOW representation (can be sparse or dense)
        
        Returns:
            logits: FloatTensor of shape (batch_size, num_labels)
        """
        batch_size = bow_features.size(0)
        
        # Project BOW to embedding space
        # (batch_size, vocab_size) -> (batch_size, embedding_dim)
        x = self.bow_projection(bow_features)
        x = self.bow_bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Reshape for conv1d: (batch_size, embedding_dim, seq_len)
        # We treat the embedding as a single-step sequence
        # To make it work with conv, we need to add a sequence dimension
        # We'll replicate the embedding across a small sequence length
        seq_len = max(self.filter_sizes) + 2  # Enough for largest filter
        x = x.unsqueeze(2).repeat(1, 1, seq_len)  # (batch_size, embedding_dim, seq_len)
        
        # Apply convolutional layers
        conv_outputs = []
        for conv, bn in zip(self.convs, self.conv_bns):
            # Convolution
            conv_out = conv(x)  # (batch_size, num_filters, seq_len')
            conv_out = bn(conv_out)
            conv_out = F.relu(conv_out)
            
            # Dynamic max pooling
            # Pool to fixed size chunks
            pooled = self._dynamic_max_pool(conv_out, self.pool_size)
            conv_outputs.append(pooled)
        
        # Concatenate all conv outputs
        x = torch.cat(conv_outputs, dim=1)  # (batch_size, total_filters)
        
        # Hidden layer
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Output layer
        logits = self.fc2(x)  # (batch_size, num_labels)
        
        return logits
    
    def _dynamic_max_pool(self, x, pool_size):
        """
        Perform dynamic max pooling
        Splits the sequence into pool_size chunks and max-pools each chunk
        
        Args:
            x: tensor of shape (batch_size, num_filters, seq_len)
            pool_size: number of pooled values to extract
        
        Returns:
            pooled: tensor of shape (batch_size, num_filters * pool_size)
        """
        batch_size, num_filters, seq_len = x.size()
        
        # Calculate chunk size
        chunk_size = seq_len // pool_size
        if chunk_size < 1:
            # If sequence too short, just do global max pooling and repeat
            pooled = F.adaptive_max_pool1d(x, 1).squeeze(2)  # (batch_size, num_filters)
            pooled = pooled.unsqueeze(2).repeat(1, 1, pool_size)  # (batch_size, num_filters, pool_size)
        else:
            # Split into chunks and max pool each
            pooled_chunks = []
            for i in range(pool_size):
                start_idx = i * chunk_size
                end_idx = (i + 1) * chunk_size if i < pool_size - 1 else seq_len
                chunk = x[:, :, start_idx:end_idx]
                # Max pool the chunk
                pooled_chunk = F.max_pool1d(chunk, kernel_size=chunk.size(2))
                pooled_chunks.append(pooled_chunk.squeeze(2))
            
            pooled = torch.stack(pooled_chunks, dim=2)  # (batch_size, num_filters, pool_size)
        
        # Flatten to (batch_size, num_filters * pool_size)
        pooled = pooled.view(batch_size, -1)
        
        return pooled


class XMLCNN_BOW_Simple(nn.Module):
    """
    Simplified XML-CNN for BOW input
    Uses global pooling instead of complex dynamic pooling
    This is more suitable for BOW representations
    """
    
    def __init__(self, vocab_size, num_labels, embedding_dim=300,
                 num_filters=128, filter_sizes=[3, 5, 7], 
                 hidden_dim=512, dropout=0.5):
        """
        Args:
            vocab_size: int - size of vocabulary (number of BOW features)
            num_labels: int - number of output labels
            embedding_dim: int - dimension of embedding space
            num_filters: int - number of filters per filter size
            filter_sizes: list of ints - convolutional filter sizes
            hidden_dim: int - hidden layer dimension
            dropout: float - dropout probability
        """
        super(XMLCNN_BOW_Simple, self).__init__()
        
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.num_filters = num_filters
        self.filter_sizes = filter_sizes
        self.hidden_dim = hidden_dim
        
        # BOW projection layer
        self.bow_projection = nn.Linear(vocab_size, embedding_dim)
        self.bow_bn = nn.BatchNorm1d(embedding_dim)
        
        # For BOW, we can also try a simpler dense approach
        # Multiple dense layers to capture feature interactions
        self.fc_layers = nn.ModuleList([
            nn.Linear(embedding_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
        ])
        
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim),
            nn.BatchNorm1d(hidden_dim // 2),
        ])
        
        # Output layer
        self.fc_out = nn.Linear(hidden_dim // 2, num_labels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, bow_features):
        """
        Forward pass
        
        Args:
            bow_features: FloatTensor of shape (batch_size, vocab_size)
        
        Returns:
            logits: FloatTensor of shape (batch_size, num_labels)
        """
        # Project BOW to embedding space
        x = self.bow_projection(bow_features)
        x = self.bow_bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Dense layers
        for fc, bn in zip(self.fc_layers, self.bns):
            x = fc(x)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Output
        logits = self.fc_out(x)
        
        return logits


def get_model(model_type='simple', **kwargs):
    """
    Factory function to get model
    
    Args:
        model_type: str - 'simple' or 'cnn'
        **kwargs: model parameters
    
    Returns:
        model: nn.Module
    """
    if model_type == 'simple':
        return XMLCNN_BOW_Simple(**kwargs)
    elif model_type == 'cnn':
        return XMLCNN_BOW(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == '__main__':
    # Test the models
    batch_size = 4
    vocab_size = 10000
    num_labels = 100
    
    print("Testing XMLCNN_BOW...")
    model1 = XMLCNN_BOW(vocab_size, num_labels)
    bow_input = torch.randn(batch_size, vocab_size)
    output1 = model1(bow_input)
    print(f"Input shape: {bow_input.shape}")
    print(f"Output shape: {output1.shape}")
    
    print("\nTesting XMLCNN_BOW_Simple...")
    model2 = XMLCNN_BOW_Simple(vocab_size, num_labels)
    output2 = model2(bow_input)
    print(f"Input shape: {bow_input.shape}")
    print(f"Output shape: {output2.shape}")
    
    print("\nModel tests passed!")

