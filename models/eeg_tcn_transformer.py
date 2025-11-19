"""
EEG-TCNTransformer: Combines CNN, Transformer, and TCN for EEG classification
Based on TCFormer architecture from https://github.com/altaheri/TCFormer

Architecture:
1. Multi-Kernel CNN: Extracts local spatiotemporal features
2. Transformer Encoder: Models global dependencies with attention
3. Temporal Convolutional Network (TCN): Captures long-range temporal dynamics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiKernelCNN(nn.Module):
    """Multi-scale CNN front-end for local feature extraction."""

    def __init__(self, n_channels, n_features, temporal_kernels=[3, 5, 7]):
        super(MultiKernelCNN, self).__init__()

        self.temporal_kernels = temporal_kernels
        self.n_features = n_features

        # Spatial convolution (across channels)
        self.spatial_conv = nn.Conv2d(1, n_features, kernel_size=(n_channels, 1))
        self.bn_spatial = nn.BatchNorm2d(n_features)

        # Multiple temporal convolutions with different kernel sizes
        self.temporal_convs = nn.ModuleList([
            nn.Conv2d(n_features, n_features, kernel_size=(1, k), padding=(0, k // 2))
            for k in temporal_kernels
        ])

        self.bn_temporal = nn.ModuleList([
            nn.BatchNorm2d(n_features) for _ in temporal_kernels
        ])

        # Fusion layer
        self.fusion = nn.Conv2d(n_features * len(temporal_kernels), n_features, kernel_size=1)
        self.bn_fusion = nn.BatchNorm2d(n_features)

    def forward(self, x):
        # x: (batch, channels, timepoints)
        # Add channel dimension: (batch, 1, channels, timepoints)
        x = x.unsqueeze(1)

        # Spatial convolution
        x = self.spatial_conv(x)  # (batch, n_features, 1, timepoints)
        x = self.bn_spatial(x)
        x = F.elu(x)

        # Multi-scale temporal convolutions
        temporal_features = []
        for conv, bn in zip(self.temporal_convs, self.bn_temporal):
            feat = conv(x)
            feat = bn(feat)
            feat = F.elu(feat)
            temporal_features.append(feat)

        # Concatenate multi-scale features
        x = torch.cat(temporal_features, dim=1)  # (batch, n_features*len(kernels), 1, timepoints)

        # Fuse
        x = self.fusion(x)
        x = self.bn_fusion(x)
        x = F.elu(x)

        # Remove spatial dimension: (batch, n_features, timepoints)
        x = x.squeeze(2)

        return x


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) for transformers."""

    def __init__(self, d_model):
        super(RotaryPositionalEmbedding, self).__init__()
        self.d_model = d_model

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        batch_size, seq_len, d_model = x.size()

        # Generate position indices
        position = torch.arange(seq_len, device=x.device).unsqueeze(1)  # (seq_len, 1)

        # Generate frequency indices
        div_term = torch.exp(torch.arange(0, d_model, 2, device=x.device).float() *
                             -(math.log(10000.0) / d_model))

        # Compute rotary embeddings
        pe = torch.zeros(seq_len, d_model, device=x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Apply rotary embeddings
        x = x + pe.unsqueeze(0)

        return x


class TransformerEncoder(nn.Module):
    """Transformer encoder with RoPE."""

    def __init__(self, d_model, n_heads, n_layers, d_ff, dropout=0.1):
        super(TransformerEncoder, self).__init__()

        self.rope = RotaryPositionalEmbedding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        # x: (batch, seq_len, d_model)

        # Apply rotary position embeddings
        x = self.rope(x)

        # Transformer encoding
        x = self.transformer(x)

        return x


class TemporalBlock(nn.Module):
    """TCN Temporal Block with dilated causal convolutions."""

    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout=0.2):
        super(TemporalBlock, self).__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.dropout2 = nn.Dropout(dropout)

        # Residual connection
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

        self.relu = nn.ReLU()

    def forward(self, x):
        # x: (batch, channels, seq_len)
        residual = x

        out = self.conv1(x)
        # Remove future information (causal)
        out = out[:, :, :x.size(2)]
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = out[:, :, :x.size(2)]
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout2(out)

        if self.downsample is not None:
            residual = self.downsample(residual)

        return self.relu(out + residual)


class TCN(nn.Module):
    """Temporal Convolutional Network."""

    def __init__(self, n_inputs, n_channels, kernel_size=3, dropout=0.2):
        super(TCN, self).__init__()

        layers = []
        num_levels = len(n_channels)

        for i in range(num_levels):
            dilation = 2 ** i
            in_channels = n_inputs if i == 0 else n_channels[i - 1]
            out_channels = n_channels[i]

            layers.append(TemporalBlock(in_channels, out_channels, kernel_size,
                                        dilation, dropout))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, channels, seq_len)
        return self.network(x)


class EEGTCNTransformer(nn.Module):
    """
    EEG-TCNTransformer for auditory attention detection.

    Architecture: CNN → Transformer → TCN → Classifier
    """

    def __init__(self, n_channels=32, n_classes=2, n_features=64,
                 temporal_kernels=[3, 5, 7], n_transformer_layers=4,
                 n_heads=8, d_ff=256, tcn_channels=[64, 64, 32],
                 dropout=0.2):
        super(EEGTCNTransformer, self).__init__()

        # Multi-kernel CNN front-end
        self.cnn = MultiKernelCNN(n_channels, n_features, temporal_kernels)

        # Transformer encoder
        self.transformer = TransformerEncoder(
            d_model=n_features,
            n_heads=n_heads,
            n_layers=n_transformer_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        # TCN head
        self.tcn = TCN(n_features, tcn_channels, kernel_size=3, dropout=dropout)

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(tcn_channels[-1], 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x: (batch, channels, timepoints)

        # CNN feature extraction
        x = self.cnn(x)  # (batch, n_features, timepoints)

        # Reshape for transformer: (batch, seq_len, d_model)
        x = x.permute(0, 2, 1)  # (batch, timepoints, n_features)

        # Transformer encoding
        x = self.transformer(x)  # (batch, timepoints, n_features)

        # Reshape back for TCN: (batch, n_features, timepoints)
        x = x.permute(0, 2, 1)

        # TCN processing
        x = self.tcn(x)  # (batch, tcn_channels[-1], timepoints)

        # Global pooling
        x = self.global_pool(x)  # (batch, tcn_channels[-1], 1)
        x = x.squeeze(-1)  # (batch, tcn_channels[-1])

        # Classification
        out = self.classifier(x)  # (batch, n_classes)

        return out


# Test the model
if __name__ == "__main__":
    # Test with dummy data
    batch_size = 16
    n_channels = 32
    timepoints = 128

    model = EEGTCNTransformer(n_channels=n_channels, n_classes=2)

    x = torch.randn(batch_size, n_channels, timepoints)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
