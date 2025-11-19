"""
DBPNet wrapper for EEG-AAD tasks
Dual-Branch Parallel Network with Temporal-Frequency Fusion

Based on: https://github.com/fchest/DBPNet
"""

import torch
import torch.nn as nn
import sys
import os

# Add DBPNet directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'DBPNet'))

from model_module import TABNet, FRBNet


class DBPNet(nn.Module):
    """
    DBPNet for auditory attention detection.

    Takes two inputs:
    1. Temporal data: CSP-transformed EEG time series (for TABNet)
    2. Frequency data: Multi-band frequency images (for FRBNet)

    Args:
        in_channels: Number of CSP components (default: 32)
    """
    def __init__(self, in_channels=32):
        super(DBPNet, self).__init__()

        # Temporal Attentive Branch (processes time-series)
        self.tem = TABNet(in_channels)

        # Frequency Residual Branch (processes frequency images)
        self.fre = FRBNet()

        # Final fusion layer
        self.linear = nn.Linear(8, 2)

        self._initialize_weights()

    def forward(self, temporal_data, frequency_data):
        """
        Forward pass.

        Args:
            temporal_data: CSP-transformed EEG (batch, 1, channels, timepoints)
            frequency_data: Multi-band images (batch, 1, 5, H, W)
                           where 5 bands = [delta, theta, alpha, beta, gamma]

        Returns:
            logits: (batch, 2) class logits
        """
        # Process temporal branch
        seq = self.tem(temporal_data)  # (batch, 4)

        # Process frequency branch
        fre = self.fre(frequency_data)  # (batch, 4)

        # Concatenate and classify
        x = torch.cat((seq, fre), dim=1)  # (batch, 8)
        x = self.linear(x)  # (batch, 2)

        return x

    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


# Test the model
if __name__ == "__main__":
    # Test with dummy data
    batch_size = 16
    n_channels = 32
    timepoints = 128

    # Temporal data: (batch, 1, channels, timepoints)
    temporal_data = torch.randn(batch_size, 1, n_channels, timepoints)

    # Frequency data: (batch, 1, 5, 32, 32)
    # 5 frequency bands, 32x32 topographic images
    frequency_data = torch.randn(batch_size, 1, 5, 32, 32)

    model = DBPNet(in_channels=n_channels)

    output = model(temporal_data, frequency_data)

    print(f"Temporal input shape: {temporal_data.shape}")
    print(f"Frequency input shape: {frequency_data.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
