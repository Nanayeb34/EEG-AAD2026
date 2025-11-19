"""
STANet (Spatio-Temporal Attention Network) - PyTorch Implementation
Converted from TensorFlow/Keras implementation

Architecture:
1. Spatial Attention: Channel-wise attention
2. CNN: Conv1D + MaxPool for feature extraction
3. Temporal Attention: Query-Key-Value attention over time
4. Fully Connected: Classification head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpatialAttention(nn.Module):
    """
    Spatial (channel-wise) attention module.
    Applies SE-style attention to highlight important spatial locations.
    """
    def __init__(self, n_channels, sample_len, sa_block_num, dropout=0.5):
        super(SpatialAttention, self).__init__()

        self.n_channels = n_channels
        self.sample_len = sample_len
        self.sa_block_num = sa_block_num
        self.block_len = sample_len // sa_block_num

        se_cnn_num = 10

        # SE network: Conv2D → MaxPool → Dense layers
        self.conv2d = nn.Conv2d(1, se_cnn_num, kernel_size=(1, 1), stride=(1, 1), padding='same')
        self.maxpool = nn.AdaptiveMaxPool2d((None, 1))  # Pool across se_cnn_num dimension
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(n_channels, 8)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(8, n_channels)

    def forward(self, x):
        # x: (batch, sample_len, channels)
        batch_size = x.size(0)

        # Reshape: (batch, block_len, sa_block_num, channels)
        x_reshaped = x.view(batch_size, self.block_len, self.sa_block_num, self.n_channels)

        # Transpose for conv: (batch, channels, sa_block_num, block_len)
        x_transposed = x_reshaped.permute(0, 3, 2, 1)

        # Add channel dimension for Conv2D: (batch, 1, channels, sa_block_num)
        # We'll work on (block_len, sa_block_num) plane
        x_for_attn = x_reshaped.permute(0, 1, 3, 2)  # (batch, block_len, channels, sa_block_num)
        x_for_attn = x_for_attn.unsqueeze(1)  # (batch, 1, block_len, channels*sa_block_num)

        # Compute attention weights
        # Simplify: process each block
        attn_weights = []
        for i in range(self.sa_block_num):
            block = x_reshaped[:, :, i, :]  # (batch, block_len, channels)
            # Average over time within block
            block_avg = block.mean(dim=1)  # (batch, channels)
            # Apply FC layers
            w = F.elu(self.fc1(self.dropout1(block_avg)))
            w = F.elu(self.fc2(self.dropout2(w)))  # (batch, channels)
            attn_weights.append(w)

        # Stack attention weights: (batch, sa_block_num, channels)
        attn_weights = torch.stack(attn_weights, dim=1)

        # Apply attention to reshaped input
        # Broadcast multiply: (batch, block_len, sa_block_num, channels) * (batch, 1, sa_block_num, channels)
        attn_weights_expanded = attn_weights.unsqueeze(1)  # (batch, 1, sa_block_num, channels)
        y = x_reshaped * attn_weights_expanded

        # Reshape back: (batch, sample_len, channels)
        y = y.view(batch_size, self.sample_len, self.n_channels)

        return y


class TemporalAttention(nn.Module):
    """
    Temporal attention module using Query-Key-Value mechanism.
    """
    def __init__(self, input_dim, sa_kq=50, output_dim=None, dropout=0.5):
        super(TemporalAttention, self).__init__()

        if output_dim is None:
            output_dim = input_dim

        self.sa_kq = sa_kq

        # Query, Key, Value projections
        self.fc_k = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, sa_kq),
            nn.ELU()
        )

        self.fc_q = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, sa_kq),
            nn.ELU()
        )

        self.fc_v = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim),
            nn.Tanh()
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        batch_size, seq_len, _ = x.size()

        # Compute Q, K, V
        k = self.fc_k(x)  # (batch, seq_len, sa_kq)
        q = self.fc_q(x)  # (batch, seq_len, sa_kq)
        v = self.fc_v(x)  # (batch, seq_len, output_dim)

        # Attention scores: Q * K^T / sqrt(d_k)
        # (batch, seq_len, sa_kq) @ (batch, sa_kq, seq_len)
        attn_scores = torch.bmm(k, q.transpose(1, 2)) / math.sqrt(seq_len)
        attn_weights = self.softmax(attn_scores)  # (batch, seq_len, seq_len)

        # Apply attention to values
        # (batch, seq_len, seq_len) @ (batch, seq_len, output_dim)
        y = torch.bmm(attn_weights, v)  # (batch, seq_len, output_dim)

        return y


class STANet(nn.Module):
    """
    Spatio-Temporal Attention Network for EEG classification.

    Args:
        n_channels: Number of EEG channels (default: 32)
        sample_len: Number of time samples (default: 128)
        n_classes: Number of output classes (default: 2)
        cnn_kernel_num: Number of CNN kernels (default: 5)
        cnn_block_len: MaxPool size (default: 4)
        sa_kq: Temporal attention dimension (default: 50)
        dropout: Dropout rate (default: 0.5)
        use_spatial_attn: Enable spatial attention (default: True)
        use_temporal_attn: Enable temporal attention (default: True)
        use_channel_features: Enable channel features input (PSD+Wavelet) (default: False)
        n_channel_features: Number of channel features per channel (default: 4)
    """
    def __init__(self, n_channels=32, sample_len=128, n_classes=2,
                 cnn_kernel_num=5, cnn_block_len=4, sa_kq=50,
                 dropout=0.5, use_spatial_attn=True, use_temporal_attn=True,
                 use_channel_features=False, n_channel_features=4):
        super(STANet, self).__init__()

        self.n_channels = n_channels
        self.sample_len = sample_len
        self.cnn_kernel_num = cnn_kernel_num
        self.use_channel_features = use_channel_features
        self.n_channel_features = n_channel_features
        self.cnn_block_len = cnn_block_len
        self.use_spatial_attn = use_spatial_attn
        self.use_temporal_attn = use_temporal_attn

        # Time length in seconds (1 second at 128 Hz = 128 samples)
        time_len = 1
        sa_block_num = math.ceil(time_len)
        sa_channel_dense_num = cnn_kernel_num * sa_block_num

        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(n_channels)

        # Spatial attention
        if use_spatial_attn:
            self.spatial_attn = SpatialAttention(n_channels, sample_len, sa_block_num, dropout)

        # CNN block
        self.conv1d = nn.Conv1d(n_channels, cnn_kernel_num, kernel_size=5,
                                stride=1, padding='same')
        self.maxpool = nn.MaxPool1d(cnn_block_len)

        # After maxpool: sample_len / cnn_block_len
        pooled_len = sample_len // cnn_block_len
        # After reshape: (pooled_len / sa_block_num, sa_block_num * cnn_kernel_num)
        self.reshaped_len = pooled_len // sa_block_num
        self.reshaped_dim = sa_block_num * cnn_kernel_num

        # Temporal attention
        if use_temporal_attn:
            self.temporal_attn = TemporalAttention(
                self.reshaped_dim,
                sa_kq=sa_kq,
                output_dim=sa_channel_dense_num,
                dropout=dropout
            )
            final_dim = sa_channel_dense_num
        else:
            final_dim = self.reshaped_dim

        # Channel features branch (if enabled)
        if use_channel_features:
            # MLP to process channel features: (batch, n_channels * n_channel_features) -> (batch, 64)
            self.channel_fc = nn.Sequential(
                nn.Linear(n_channels * n_channel_features, 64),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.ELU()
            )
            channel_feature_dim = 32
        else:
            channel_feature_dim = 0

        # Fully connected layers
        self.flatten_dim = self.reshaped_len * final_dim
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.flatten_dim + channel_feature_dim, n_classes)

    def forward(self, x, channel_features=None):
        """
        Forward pass.

        Args:
            x: EEG data (batch, channels, timepoints)
            channel_features: Optional channel features (batch, channels, n_features) - PSD+Wavelet
        """
        # x: (batch, channels, timepoints) -> convert to (batch, timepoints, channels)
        x = x.permute(0, 2, 1)  # (batch, sample_len, channels)

        # Batch normalization (apply on channels dimension)
        # Need to permute for BatchNorm1d: (batch, channels, sample_len)
        x_bn = x.permute(0, 2, 1)
        x_bn = self.batch_norm(x_bn)
        x = x_bn.permute(0, 2, 1)  # Back to (batch, sample_len, channels)

        # Spatial attention
        if self.use_spatial_attn:
            x = self.spatial_attn(x)  # (batch, sample_len, channels)

        # CNN block - needs (batch, channels, sample_len)
        x = x.permute(0, 2, 1)  # (batch, channels, sample_len)
        x = torch.tanh(self.conv1d(x))  # (batch, cnn_kernel_num, sample_len)
        x = self.maxpool(x)  # (batch, cnn_kernel_num, pooled_len)

        # Reshape for temporal attention
        # (batch, cnn_kernel_num, pooled_len) -> (batch, reshaped_len, reshaped_dim)
        batch_size = x.size(0)
        x = x.permute(0, 2, 1)  # (batch, pooled_len, cnn_kernel_num)
        x = x.contiguous().view(batch_size, self.reshaped_len, self.reshaped_dim)

        # Temporal attention
        if self.use_temporal_attn:
            x = self.temporal_attn(x)  # (batch, reshaped_len, sa_channel_dense_num)

        # Flatten
        x = x.contiguous().view(batch_size, -1)  # (batch, flatten_dim)

        # Process and concatenate channel features if enabled
        if self.use_channel_features and channel_features is not None:
            # channel_features: (batch, channels, n_features) -> (batch, channels * n_features)
            cf_flat = channel_features.view(batch_size, -1)
            cf_encoded = self.channel_fc(cf_flat)  # (batch, 32)
            x = torch.cat([x, cf_encoded], dim=1)  # (batch, flatten_dim + 32)

        x = self.dropout(x)
        x = self.fc(x)  # (batch, n_classes)

        return x


# Test the model
if __name__ == "__main__":
    # Test with dummy data
    batch_size = 16
    n_channels = 32
    sample_len = 128
    n_channel_features = 4  # PSD (2) + Wavelet (2)

    # Test basic model
    model = STANet(n_channels=n_channels, sample_len=sample_len, n_classes=2)

    # Input: (batch, channels, timepoints) - PyTorch convention
    x = torch.randn(batch_size, n_channels, sample_len)

    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")

    # Test with channel features enabled
    model_with_cf = STANet(
        n_channels=n_channels,
        sample_len=sample_len,
        n_classes=2,
        use_channel_features=True,
        n_channel_features=n_channel_features
    )

    channel_feat = torch.randn(batch_size, n_channels, n_channel_features)
    output_with_cf = model_with_cf(x, channel_feat)

    print(f"\nModel with channel features:")
    print(f"  EEG shape: {x.shape}")
    print(f"  Channel features shape: {channel_feat.shape}")
    print(f"  Output shape: {output_with_cf.shape}")
    print(f"  Number of parameters: {sum(p.numel() for p in model_with_cf.parameters())}")

    # Test with both attention mechanisms disabled
    model_no_attn = STANet(n_channels=n_channels, sample_len=sample_len,
                           use_spatial_attn=False, use_temporal_attn=False)
    output_no_attn = model_no_attn(x)
    print(f"\nModel without attention - Output shape: {output_no_attn.shape}")
