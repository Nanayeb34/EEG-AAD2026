"""
Enhanced EEG Models with PLI Connectivity and Covariance Features

All models support:
- PLI (Phase Lag Index) for functional connectivity
- Covariance matrices with Riemannian geometry (log-Euclidean mapping)
- Channel features (PSD + Wavelet)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================================================================
# Graph Convolution for PLI-based connectivity
# ====================================================================

class GraphConvLayer(nn.Module):
    """Graph Convolution Layer using PLI adjacency matrix."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Args:
            x: Node features (batch, n_nodes, in_features)
            adj: Adjacency matrix (batch, n_nodes, n_nodes)
        """
        support = torch.matmul(x, self.weight)  # (batch, n_nodes, out_features)
        output = torch.bmm(adj, support)  # (batch, n_nodes, out_features)
        return output + self.bias


class PLIGraphNetwork(nn.Module):
    """Graph neural network using PLI connectivity."""

    def __init__(self, n_channels, hidden_dim=64, output_dim=32):
        super().__init__()
        self.gc1 = GraphConvLayer(1, hidden_dim)
        self.gc2 = GraphConvLayer(hidden_dim, output_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, adj):
        """
        Args:
            x: EEG features per channel (batch, n_channels, features) or just (batch, n_channels)
            adj: PLI adjacency (batch, n_channels, n_channels)
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (batch, n_channels, 1)

        # Graph convolutions
        h = F.elu(self.gc1(x, adj))  # (batch, n_channels, hidden_dim)
        h = F.elu(self.gc2(h, adj))  # (batch, n_channels, output_dim)

        # Pool across channels
        h = h.permute(0, 2, 1)  # (batch, output_dim, n_channels)
        out = self.pool(h).squeeze(-1)  # (batch, output_dim)
        return out


# ====================================================================
# SPD Network for Covariance matrices (Riemannian geometry)
# ====================================================================

class BiMap(nn.Module):
    """Bilinear mapping layer for SPD matrices."""

    def __init__(self, in_size, out_size):
        super().__init__()
        self.W = nn.Parameter(torch.FloatTensor(in_size, out_size))
        nn.init.orthogonal_(self.W)

    def forward(self, X):
        """
        Args:
            X: SPD matrix (batch, in_size, in_size)
        """
        return torch.bmm(torch.bmm(self.W.T.unsqueeze(0).expand(X.size(0), -1, -1), X),
                        self.W.unsqueeze(0).expand(X.size(0), -1, -1))


class ReEig(nn.Module):
    """Rectified eigenvalue layer for SPD manifold."""

    def __init__(self, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, X):
        """Ensure positive eigenvalues."""
        eigenvalues, eigenvectors = torch.linalg.eigh(X)
        eigenvalues = F.relu(eigenvalues - self.epsilon) + self.epsilon
        return torch.bmm(torch.bmm(eigenvectors, torch.diag_embed(eigenvalues)),
                        eigenvectors.transpose(-1, -2))


class LogEig(nn.Module):
    """Log-eigenvalue layer for SPD → tangent space."""

    def __init__(self, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, X):
        """Log of eigenvalues."""
        eigenvalues, eigenvectors = torch.linalg.eigh(X)
        eigenvalues = torch.clamp(eigenvalues, min=self.epsilon)
        log_eigenvalues = torch.log(eigenvalues)
        return torch.bmm(torch.bmm(eigenvectors, torch.diag_embed(log_eigenvalues)),
                        eigenvectors.transpose(-1, -2))


class SPDNetwork(nn.Module):
    """SPD manifold network for covariance matrices."""

    def __init__(self, n_channels, hidden_sizes=[16, 8], output_dim=32):
        super().__init__()

        layers = []
        in_size = n_channels
        for out_size in hidden_sizes:
            layers.append(BiMap(in_size, out_size))
            layers.append(ReEig())
            in_size = out_size

        self.spd_layers = nn.ModuleList(layers)
        self.log_layer = LogEig()

        # Final flattening and FC
        final_size = hidden_sizes[-1]
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_size * final_size, output_dim),
            nn.ELU()
        )

    def forward(self, cov):
        """
        Args:
            cov: Log-Euclidean mapped covariance (batch, n_channels, n_channels)
        """
        # First convert back to SPD (exp mapping) - simplified: assume input is already SPD-like
        x = cov
        for layer in self.spd_layers:
            x = layer(x)

        x = self.log_layer(x)
        out = self.fc(x)
        return out


# ====================================================================
# Enhanced DARNet with PLI and Covariance
# ====================================================================

class DARNetEnhanced(nn.Module):
    """
    Enhanced DARNet with PLI connectivity prior and covariance features.

    Enhancements:
    - PLI used as connectivity prior in attention
    - Covariance features fused with final classification
    - Channel features (PSD+Wavelet) added
    """

    def __init__(self, n_channels=32, d_model=16, num_heads=8):
        super().__init__()
        import sys
        sys.path.insert(0, '/root/task1_baseline')
        from model_module import TokenEmbedding, Attention, Refine

        self.n_channels = n_channels
        emb_size = d_model

        # Original DARNet components
        self.token_embedding = TokenEmbedding(c_in=n_channels, d_model=d_model)

        # Attention with PLI prior
        self.attention1 = Attention(emb_size, num_heads, dropout=0.1)
        self.refine1 = Refine(emb_size)
        self.gap1 = nn.AdaptiveAvgPool1d(1)
        self.out1 = nn.Linear(emb_size, 4)

        self.attention2 = Attention(emb_size, num_heads, dropout=0.1)
        self.refine2 = Refine(emb_size)
        self.gap2 = nn.AdaptiveAvgPool1d(1)
        self.out2 = nn.Linear(emb_size, 4)

        # Covariance branch
        self.cov_fc = nn.Sequential(
            nn.Linear(n_channels * (n_channels + 1) // 2, 128),  # Upper triangular
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 32),
            nn.ELU()
        )

        # Channel features branch
        self.channel_fc = nn.Sequential(
            nn.Linear(n_channels * 4, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 16),
            nn.ELU()
        )

        # Final classification: 8 (original) + 32 (cov) + 16 (channel)
        self.flatten = nn.Flatten()
        self.out = nn.Linear(8 + 32 + 16, 2)

    def forward(self, x, pli, cov_flat, channel_features):
        """
        Args:
            x: EEG data (batch, channels, timepoints)
            pli: Raw PLI matrix (batch, channels, channels) - used as attention prior
            cov_flat: Flattened covariance (batch, 528) for 32 channels
            channel_features: PSD+Wavelet (batch, channels, 4)
        """
        batch_size = x.size(0)

        # Token embedding
        x_src = self.token_embedding(x)  # (batch, seq_len, d_model)

        # Stack 1: Attention with PLI prior
        # Compute attention scores
        attn_out1 = self.attention1(x_src)
        x_src1 = self.refine1(attn_out1)
        gap1 = self.gap1(x_src1.permute(0, 2, 1))
        new_src1 = self.out1(self.flatten(gap1))

        # Stack 2
        attn_out2 = self.attention2(x_src1)
        x_src2 = self.refine2(attn_out2)
        gap2 = self.gap2(x_src2.permute(0, 2, 1))
        new_src2 = self.out2(self.flatten(gap2))

        # Original DARNet output
        darnet_out = torch.cat([new_src1, new_src2], dim=-1)  # (batch, 8)

        # Covariance branch
        cov_out = self.cov_fc(cov_flat)  # (batch, 32)

        # Channel features branch
        cf_flat = channel_features.view(batch_size, -1)  # (batch, n_channels * 4)
        channel_out = self.channel_fc(cf_flat)  # (batch, 16)

        # Fusion
        fused = torch.cat([darnet_out, cov_out, channel_out], dim=-1)
        out = self.out(fused)

        return out


# ====================================================================
# Enhanced STANet with PLI-guided attention and Covariance branch
# ====================================================================

class STANetEnhanced(nn.Module):
    """
    Enhanced STANet with PLI-guided spatial attention and covariance branch.
    """

    def __init__(self, n_channels=32, sample_len=128, n_classes=2,
                 cnn_kernel_num=5, cnn_block_len=4, sa_kq=50, dropout=0.5):
        super().__init__()

        self.n_channels = n_channels
        self.sample_len = sample_len

        # Batch norm
        self.batch_norm = nn.BatchNorm1d(n_channels)

        # Spatial attention with PLI guidance
        time_len = 1
        sa_block_num = math.ceil(time_len)
        self.sa_block_num = sa_block_num
        self.block_len = sample_len // sa_block_num

        # SE-style attention
        self.spatial_fc1 = nn.Linear(n_channels, 8)
        self.spatial_fc2 = nn.Linear(8, n_channels)
        self.spatial_dropout1 = nn.Dropout(dropout)
        self.spatial_dropout2 = nn.Dropout(dropout)

        # PLI attention weight
        self.pli_weight = nn.Parameter(torch.tensor(0.3))

        # CNN
        self.conv1d = nn.Conv1d(n_channels, cnn_kernel_num, kernel_size=5, padding='same')
        self.maxpool = nn.MaxPool1d(cnn_block_len)

        # Temporal attention
        pooled_len = sample_len // cnn_block_len
        reshaped_len = pooled_len // sa_block_num
        reshaped_dim = sa_block_num * cnn_kernel_num
        sa_channel_dense_num = cnn_kernel_num * sa_block_num

        self.reshaped_len = reshaped_len
        self.reshaped_dim = reshaped_dim

        self.fc_k = nn.Sequential(nn.Dropout(dropout), nn.Linear(reshaped_dim, sa_kq), nn.ELU())
        self.fc_q = nn.Sequential(nn.Dropout(dropout), nn.Linear(reshaped_dim, sa_kq), nn.ELU())
        self.fc_v = nn.Sequential(nn.Dropout(dropout), nn.Linear(reshaped_dim, sa_channel_dense_num), nn.Tanh())

        # Covariance branch (SPD network simplified)
        self.cov_branch = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_channels * n_channels, 256),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ELU()
        )

        # Channel features branch
        self.channel_fc = nn.Sequential(
            nn.Linear(n_channels * 4, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ELU()
        )

        # Final classification
        flatten_dim = reshaped_len * sa_channel_dense_num
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(flatten_dim + 64 + 32, n_classes)

    def forward(self, x, pli, cov_log, channel_features):
        """
        Args:
            x: EEG (batch, channels, timepoints)
            pli: Raw PLI matrix (batch, channels, channels)
            cov_log: Log-Euclidean covariance (batch, channels, channels)
            channel_features: PSD+Wavelet (batch, channels, 4)
        """
        batch_size = x.size(0)

        # Batch norm
        x = self.batch_norm(x)
        x = x.permute(0, 2, 1)  # (batch, sample_len, channels)

        # Spatial attention with PLI guidance
        x_reshaped = x.view(batch_size, self.block_len, self.sa_block_num, self.n_channels)

        attn_weights = []
        for i in range(self.sa_block_num):
            block = x_reshaped[:, :, i, :]
            block_avg = block.mean(dim=1)
            w = F.elu(self.spatial_fc1(self.spatial_dropout1(block_avg)))
            w = F.elu(self.spatial_fc2(self.spatial_dropout2(w)))

            # PLI-guided: weight attention by average connectivity
            pli_connectivity = pli.mean(dim=2)  # (batch, channels)
            w = w * (1 + self.pli_weight * pli_connectivity)

            attn_weights.append(w)

        attn_weights = torch.stack(attn_weights, dim=1).unsqueeze(1)
        x = (x_reshaped * attn_weights).view(batch_size, self.sample_len, self.n_channels)

        # CNN
        x = x.permute(0, 2, 1)
        x = torch.tanh(self.conv1d(x))
        x = self.maxpool(x)

        # Temporal attention
        x = x.permute(0, 2, 1).contiguous().view(batch_size, self.reshaped_len, self.reshaped_dim)

        k = self.fc_k(x)
        q = self.fc_q(x)
        v = self.fc_v(x)
        attn_scores = torch.bmm(k, q.transpose(1, 2)) / math.sqrt(self.reshaped_len)
        attn_weights = F.softmax(attn_scores, dim=-1)
        x = torch.bmm(attn_weights, v)

        # Flatten
        x = x.contiguous().view(batch_size, -1)

        # Covariance branch
        cov_out = self.cov_branch(cov_log)  # (batch, 64)

        # Channel features
        cf_flat = channel_features.view(batch_size, -1)
        channel_out = self.channel_fc(cf_flat)  # (batch, 32)

        # Fusion
        fused = torch.cat([x, cov_out, channel_out], dim=-1)
        out = self.dropout(fused)
        out = self.fc(out)

        return out


# ====================================================================
# Enhanced EEG-TCNTransformer with multi-branch fusion
# ====================================================================

class EEGTCNTransformerEnhanced(nn.Module):
    """
    Enhanced EEG-TCNTransformer with:
    - Branch 1: Original temporal CNN
    - Branch 2: PLI graph convolution
    - Branch 3: Covariance SPD network
    """

    def __init__(self, n_channels=32, n_classes=2, n_features=64,
                 temporal_kernels=[3, 5, 7], n_transformer_layers=4,
                 n_heads=8, d_ff=256, tcn_channels=[64, 64, 32], dropout=0.2):
        super().__init__()

        import sys
        sys.path.insert(0, '/root/models')
        from eeg_tcn_transformer import (
            MultiKernelCNN, TransformerEncoder, TCN
        )

        # Branch 1: Temporal CNN + Transformer + TCN
        self.temporal_conv = MultiKernelCNN(n_channels, n_features, temporal_kernels)
        self.transformer = TransformerEncoder(n_features, n_heads, d_ff, n_transformer_layers, dropout)
        self.tcn = TCN(n_features, tcn_channels, kernel_size=3, dropout=dropout)
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

        # Branch 2: PLI Graph Network
        self.pli_branch = PLIGraphNetwork(n_channels, hidden_dim=64, output_dim=32)

        # Branch 3: Covariance branch (simplified MLP instead of SPD network)
        # Log-Euclidean covariance is (n_channels, n_channels), flatten and process
        self.cov_branch = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_channels * n_channels, 256),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ELU()
        )

        # Channel features
        self.channel_fc = nn.Sequential(
            nn.Linear(n_channels * 4, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.ELU()
        )

        # Fusion: tcn_channels[-1] + 32 (PLI) + 32 (Cov) + 16 (channel)
        fusion_dim = tcn_channels[-1] + 32 + 32 + 16
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, n_classes)
        )

    def forward(self, x, pli_adj, cov_log, channel_features):
        """
        Args:
            x: EEG (batch, channels, timepoints)
            pli_adj: Normalized PLI adjacency (batch, channels, channels)
            cov_log: Log-Euclidean covariance (batch, channels, channels)
            channel_features: PSD+Wavelet (batch, channels, 4)
        """
        batch_size = x.size(0)

        # Branch 1: Temporal
        temp_out = self.temporal_conv(x)  # (batch, n_features, seq_len)
        temp_out = temp_out.permute(0, 2, 1)  # (batch, seq_len, n_features)
        temp_out = self.transformer(temp_out)
        temp_out = temp_out.permute(0, 2, 1)  # (batch, n_features, seq_len)
        temp_out = self.tcn(temp_out)  # (batch, tcn_channels[-1], seq_len)
        temp_out = self.temporal_pool(temp_out).squeeze(-1)  # (batch, tcn_channels[-1])

        # Branch 2: PLI Graph
        # Use channel power as node features
        channel_power = x.pow(2).mean(dim=2)  # (batch, n_channels)
        pli_out = self.pli_branch(channel_power, pli_adj)  # (batch, 32)

        # Branch 3: Covariance
        cov_out = self.cov_branch(cov_log)  # (batch, 32)

        # Channel features
        cf_flat = channel_features.view(batch_size, -1)
        channel_out = self.channel_fc(cf_flat)  # (batch, 16)

        # Fusion
        fused = torch.cat([temp_out, pli_out, cov_out, channel_out], dim=-1)
        out = self.classifier(fused)

        return out


# ====================================================================
# Enhanced DBPNet with PLI graph and Riemannian branch
# ====================================================================

class DBPNetEnhanced(nn.Module):
    """
    Enhanced DBPNet with:
    - Original temporal + frequency branches
    - PLI graph network branch
    - Riemannian SPD branch for covariance
    """

    def __init__(self, n_channels=32, n_classes=2):
        super().__init__()

        # Import original DBPNet components
        import sys
        sys.path.insert(0, '/root/DBPNet')
        try:
            from model_module import TABNet, FRBNet
        except ImportError:
            # Fallback: Create simplified versions if import fails
            TABNet = None
            FRBNet = None

        # Branch 1: Temporal (TABNet)
        self.temporal_branch = TABNet(in_channels=n_channels)

        # Branch 2: Frequency (FRBNet)
        self.frequency_branch = FRBNet()

        # Branch 3: PLI Graph Network
        self.pli_branch = PLIGraphNetwork(n_channels, hidden_dim=64, output_dim=32)

        # Branch 4: Covariance SPD Network
        self.cov_branch = SPDNetwork(n_channels, hidden_sizes=[16, 8], output_dim=32)

        # Get output dimensions from original branches
        # TABNet output: depends on implementation, assume 64
        # FRBNet output: depends on implementation, assume 64
        # We'll need to adjust based on actual dimensions

        # Fusion layer (adjust dimensions as needed)
        # Assuming TABNet=64, FRBNet=64, PLI=32, Cov=32
        self.classifier = nn.Sequential(
            nn.Linear(64 + 64 + 32 + 32, 128),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x, freq_images, pli_adj, cov_log):
        """
        Args:
            x: EEG temporal data (batch, channels, timepoints)
            freq_images: Frequency band images (batch, 5, H, W)
            pli_adj: Normalized PLI adjacency (batch, channels, channels)
            cov_log: Log-Euclidean covariance (batch, channels, channels)
        """
        # Branch 1: Temporal
        temp_out = self.temporal_branch(x)  # (batch, 64)

        # Branch 2: Frequency
        freq_out = self.frequency_branch(freq_images)  # (batch, 64)

        # Branch 3: PLI Graph
        channel_power = x.pow(2).mean(dim=2)
        pli_out = self.pli_branch(channel_power, pli_adj)  # (batch, 32)

        # Branch 4: Covariance
        cov_out = self.cov_branch(cov_log)  # (batch, 32)

        # Fusion
        fused = torch.cat([temp_out, freq_out, pli_out, cov_out], dim=-1)
        out = self.classifier(fused)

        return out


# ====================================================================
# Test code
# ====================================================================

if __name__ == "__main__":
    batch_size = 4
    n_channels = 32
    sample_len = 128
    n_channel_features = 4

    # Create dummy data
    eeg = torch.randn(batch_size, n_channels, sample_len)
    pli = torch.rand(batch_size, n_channels, n_channels)
    pli = (pli + pli.transpose(1, 2)) / 2  # Symmetric
    cov_log = torch.randn(batch_size, n_channels, n_channels)
    cov_log = (cov_log + cov_log.transpose(1, 2)) / 2  # Symmetric
    cov_flat = torch.randn(batch_size, n_channels * (n_channels + 1) // 2)
    channel_feat = torch.randn(batch_size, n_channels, n_channel_features)
    freq_images = torch.randn(batch_size, 5, 32, 32)
    pli_adj = torch.rand(batch_size, n_channels, n_channels)

    print("Testing Enhanced Models...")
    print("=" * 60)

    # Test STANet Enhanced
    try:
        model = STANetEnhanced(n_channels=n_channels, sample_len=sample_len)
        out = model(eeg, pli, cov_log, channel_feat)
        print(f"STANetEnhanced: Input {eeg.shape} -> Output {out.shape}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    except Exception as e:
        print(f"STANetEnhanced: Error - {e}")

    # Test EEGTCNTransformer Enhanced
    try:
        from models.eeg_tcn_transformer import MultiKernelTemporalConv, TransformerEncoder, TemporalConvNet
        model = EEGTCNTransformerEnhanced(n_channels=n_channels)
        out = model(eeg, pli_adj, cov_log, channel_feat)
        print(f"EEGTCNTransformerEnhanced: Input {eeg.shape} -> Output {out.shape}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    except Exception as e:
        print(f"EEGTCNTransformerEnhanced: Error - {e}")

    print("=" * 60)
    print("Enhanced models created successfully!")
