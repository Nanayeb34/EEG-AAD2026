"""
Data Preprocessing Utilities for EEG-AAD Models

Handles loading and preparing data for different model architectures:
- EEG-TCNTransformer: Concatenated features
- DBPNet: Temporal + Frequency branches
- DARNet: Raw/CSP-transformed EEG
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import math


def load_enhanced_features(data_path: str, subject_ids: List[int]) -> Tuple[List, List]:
    """
    Load enhanced features for specified subjects.

    Args:
        data_path: Path to features directory (e.g., '/my_vol/.../features_enhanced/data/')
        subject_ids: List of subject IDs to load

    Returns:
        all_features: List of feature dictionaries for each subject
        all_labels: List of labels for each subject
    """
    all_features = []
    all_labels = []

    for subject_id in subject_ids:
        # Load features
        features = np.load(f"{data_path}S{subject_id}.npy", allow_pickle=True)

        # Load labels
        label_path = data_path.replace('/data/', '/label/')
        labels = np.load(f"{label_path}S{subject_id}.npy")

        all_features.append(features)
        all_labels.append(labels)

    return all_features, all_labels


def concatenate_features_for_tcn(features_dict: Dict) -> np.ndarray:
    """
    Concatenate enhanced features for EEG-TCNTransformer.

    Args:
        features_dict: Dictionary with keys ['eeg', 'psd', 'wavelet', 'pli', 'covariance', 'channel_features']

    Returns:
        concatenated_features: (channels, timepoints + extra_features)
    """
    eeg = features_dict['eeg']  # (channels, timepoints)
    channel_features = features_dict['channel_features']  # (channels, 4) - PSD + Wavelet

    # Repeat channel features across time to match EEG shape
    n_channels, n_timepoints = eeg.shape

    # Option 1: Append channel features as additional "timepoints"
    # This treats them as extra temporal features
    extended_features = np.concatenate([
        eeg,  # Original EEG
        channel_features  # Channel-specific features repeated
    ], axis=1)

    return extended_features


def prepare_dbpnet_data(features_dict: Dict, fs: int = 128, window_length: int = 640,
                        csp_components: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for DBPNet (temporal + frequency branches).

    Args:
        features_dict: Dictionary with enhanced features
        fs: Sampling frequency
        window_length: Window length in samples
        csp_components: Number of CSP components

    Returns:
        temporal_data: (1, channels, timepoints) for TABNet
        frequency_data: (1, 5, H, W) for FRBNet - 5 frequency band images
    """
    eeg = features_dict['eeg']  # (channels, timepoints)

    # For temporal branch: Use raw EEG (will be CSP-transformed during training)
    # Add batch dimension: (1, channels, timepoints)
    temporal_data = np.expand_dims(eeg, axis=0)

    # For frequency branch: Generate multi-band topographic images
    frequency_data = generate_frequency_images(eeg, fs, window_length)

    return temporal_data, frequency_data


def generate_frequency_images(eeg_data: np.ndarray, fs: int = 128,
                              window_length: int = 640,
                              image_size: int = 32) -> np.ndarray:
    """
    Generate topographic images for 5 frequency bands (delta, theta, alpha, beta, gamma).

    Args:
        eeg_data: (channels, timepoints)
        fs: Sampling frequency
        window_length: Window length for FFT
        image_size: Size of output image (H x W)

    Returns:
        freq_images: (1, 5, image_size, image_size) - 5 frequency band images
    """
    from scipy import signal as scipy_signal
    from scipy.interpolate import griddata

    n_channels, n_timepoints = eeg_data.shape

    # Define frequency bands
    bands = {
        'delta': (1, 3),
        'theta': (4, 7),
        'alpha': (8, 13),
        'beta': (14, 30),
        'gamma': (31, 50)
    }

    # Compute FFT
    freqs, times, Sxx = scipy_signal.spectrogram(eeg_data, fs=fs, nperseg=window_length)

    # Extract power for each band
    band_powers = []
    for band_name, (low, high) in bands.items():
        # Find frequency indices
        freq_idx = np.logical_and(freqs >= low, freqs <= high)

        # Average power in this band across time
        band_power = np.mean(Sxx[:, freq_idx, :], axis=(1, 2))  # (channels,)
        band_powers.append(band_power)

    band_powers = np.array(band_powers)  # (5, channels)

    # Create topographic images for each band
    # Simplified approach: reshape and interpolate to create spatial map
    images = []

    for band_idx in range(5):
        power = band_powers[band_idx]  # (channels,)

        # Create a simple grid mapping (this should ideally use actual electrode positions)
        # For simplicity, create a grid layout
        grid_size = int(np.sqrt(n_channels)) + 1
        grid = np.zeros((grid_size, grid_size))

        # Place channel values in grid
        for i in range(min(n_channels, grid_size * grid_size)):
            row = i // grid_size
            col = i % grid_size
            if row < grid_size and col < grid_size:
                grid[row, col] = power[i]

        # Interpolate to target size
        from scipy.ndimage import zoom
        if grid.shape[0] != image_size or grid.shape[1] != image_size:
            zoom_factor = image_size / grid.shape[0]
            image = zoom(grid, zoom_factor, order=1)
        else:
            image = grid

        images.append(image)

    # Stack: (5, H, W)
    freq_images = np.stack(images, axis=0)

    # Add batch dimension: (1, 5, H, W)
    freq_images = np.expand_dims(freq_images, axis=0)

    return freq_images


# ====================================================================
# Enhanced Feature Utilities for PLI, Covariance, and Riemannian Geometry
# ====================================================================

def prepare_pli_adjacency(pli_matrix: np.ndarray, threshold: float = 0.3,
                          normalize: bool = True) -> np.ndarray:
    """
    Prepare PLI matrix as graph adjacency matrix.

    Args:
        pli_matrix: Phase Lag Index matrix (channels, channels)
        threshold: Threshold for edge creation (connections below this are set to 0)
        normalize: Whether to normalize the adjacency matrix

    Returns:
        adjacency: Prepared adjacency matrix (channels, channels)
    """
    adjacency = pli_matrix.copy()
    adjacency[adjacency < threshold] = 0
    adjacency = (adjacency + adjacency.T) / 2

    if normalize:
        degree = np.sum(adjacency, axis=1)
        degree_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0)
        D_inv_sqrt = np.diag(degree_inv_sqrt)
        adjacency = D_inv_sqrt @ adjacency @ D_inv_sqrt

    return adjacency


def log_euclidean_mapping(cov_matrix: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """
    Apply log-Euclidean mapping to covariance matrix (SPD manifold → tangent space).
    """
    cov_matrix = cov_matrix + epsilon * np.eye(cov_matrix.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    eigenvalues = np.maximum(eigenvalues, epsilon)
    log_eigenvalues = np.log(eigenvalues)
    log_cov = eigenvectors @ np.diag(log_eigenvalues) @ eigenvectors.T
    return log_cov


def get_enhanced_features_for_model(features_dict: Dict, model_type: str) -> Dict:
    """
    Prepare all enhanced features for specific model type.
    """
    eeg = features_dict['eeg']
    pli = features_dict['pli']
    covariance = features_dict['covariance']
    channel_features = features_dict['channel_features']

    prepared = {
        'eeg': eeg,
        'channel_features': channel_features,
        'pli_adjacency': prepare_pli_adjacency(pli, threshold=0.3, normalize=True),
        'pli_raw': pli,
        'cov_log_euclidean': log_euclidean_mapping(covariance)
    }

    n_channels = covariance.shape[0]
    upper_tri_indices = np.triu_indices(n_channels)
    prepared['cov_flattened'] = covariance[upper_tri_indices]

    return prepared


class EnhancedFeaturesDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for models with enhanced features (PLI, Covariance)."""

    def __init__(self, features_list: List[Dict], labels: np.ndarray,
                 model_type: str = 'darnet_enhanced'):
        self.features_list = features_list
        self.labels = labels
        self.model_type = model_type

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        features = self.features_list[idx]
        # Convert label to scalar tensor (not 1D array)
        label_val = self.labels[idx]
        if hasattr(label_val, 'item'):
            label_val = label_val.item()  # Convert numpy scalar to python scalar
        label = torch.tensor(int(label_val), dtype=torch.long)
        eeg = torch.Tensor(np.array(features['eeg']))

        if self.model_type == 'darnet_enhanced':
            pli_raw = torch.Tensor(np.array(features['pli_raw']))
            cov_flat = torch.Tensor(np.array(features['cov_flattened']))
            channel_feat = torch.Tensor(np.array(features['channel_features']))
            return eeg, pli_raw, cov_flat, channel_feat, label

        elif self.model_type == 'stanet_enhanced':
            pli_raw = torch.Tensor(np.array(features['pli_raw']))
            cov_log = torch.Tensor(np.array(features['cov_log_euclidean']))
            channel_feat = torch.Tensor(np.array(features['channel_features']))
            return eeg, pli_raw, cov_log, channel_feat, label

        elif self.model_type == 'tcn_transformer_enhanced':
            pli_adj = torch.Tensor(np.array(features['pli_adjacency']))
            cov_log = torch.Tensor(np.array(features['cov_log_euclidean']))
            channel_feat = torch.Tensor(np.array(features['channel_features']))
            return eeg, pli_adj, cov_log, channel_feat, label

        elif self.model_type == 'dbpnet_enhanced':
            pli_adj = torch.Tensor(np.array(features['pli_adjacency']))
            cov_log = torch.Tensor(np.array(features['cov_log_euclidean']))
            freq_images = torch.Tensor(generate_frequency_images(features['eeg']))
            return eeg, freq_images.squeeze(0), pli_adj, cov_log, label

        else:
            return eeg, label


def prepare_enhanced_data_for_training(features_list: List, labels_list: List,
                                        subject_ids: List[int], train_ids: List[int],
                                        val_ids: List[int], model_type: str) -> Dict:
    """Prepare enhanced data for training with all features."""
    train_features, train_labels = [], []
    val_features, val_labels = [], []

    for idx, sub_id in enumerate(subject_ids):
        subject_features = features_list[idx]
        subject_labels = labels_list[idx]

        prepared_trials = []
        for trial_features in subject_features:
            prepared = get_enhanced_features_for_model(trial_features, model_type)
            prepared_trials.append(prepared)

        if sub_id in train_ids:
            train_features.extend(prepared_trials)
            train_labels.extend(subject_labels)
        elif sub_id in val_ids:
            val_features.extend(prepared_trials)
            val_labels.extend(subject_labels)

    train_labels = np.array(train_labels)
    val_labels = np.array(val_labels)

    return {
        'train': EnhancedFeaturesDataset(train_features, train_labels, model_type),
        'val': EnhancedFeaturesDataset(val_features, val_labels, model_type)
    }


def prepare_data_for_model(features_list: List, labels_list: List,
                           model_type: str, subject_ids: List[int],
                           train_ids: List[int], val_ids: List[int],
                           fs: int = 128) -> Dict:
    """
    Prepare data for specific model type.

    Args:
        features_list: List of features for each subject
        labels_list: List of labels for each subject
        model_type: 'tcn_transformer', 'dbpnet', or 'darnet'
        subject_ids: All subject IDs
        train_ids: Training subject IDs
        val_ids: Validation subject IDs
        fs: Sampling frequency

    Returns:
        data_dict: Dictionary with 'train' and 'val' data prepared for the model
    """
    # Separate train and validation data
    train_features, train_labels = [], []
    val_features, val_labels = [], []

    for idx, sub_id in enumerate(subject_ids):
        if sub_id in train_ids:
            train_features.extend(features_list[idx])
            train_labels.extend(labels_list[idx])
        elif sub_id in val_ids:
            val_features.extend(features_list[idx])
            val_labels.extend(labels_list[idx])

    # Process based on model type
    if model_type == 'tcn_transformer':
        train_data = [concatenate_features_for_tcn(f) for f in train_features]
        val_data = [concatenate_features_for_tcn(f) for f in val_features]

        train_data = np.array(train_data)
        val_data = np.array(val_data)

        return {
            'train': {'data': train_data, 'labels': np.array(train_labels)},
            'val': {'data': val_data, 'labels': np.array(val_labels)}
        }

    elif model_type == 'dbpnet':
        # For DBPNet, we need both temporal and frequency data
        train_temporal, train_frequency = [], []
        for f in train_features:
            temp, freq = prepare_dbpnet_data(f, fs)
            train_temporal.append(temp)
            train_frequency.append(freq)

        val_temporal, val_frequency = [], []
        for f in val_features:
            temp, freq = prepare_dbpnet_data(f, fs)
            val_temporal.append(temp)
            val_frequency.append(freq)

        return {
            'train': {
                'temporal': np.concatenate(train_temporal, axis=0),
                'frequency': np.concatenate(train_frequency, axis=0),
                'labels': np.array(train_labels)
            },
            'val': {
                'temporal': np.concatenate(val_temporal, axis=0),
                'frequency': np.concatenate(val_frequency, axis=0),
                'labels': np.array(val_labels)
            }
        }

    elif model_type == 'darnet':
        # For DARNet, use raw EEG
        train_data = [f['eeg'] for f in train_features]
        val_data = [f['eeg'] for f in val_features]

        train_data = np.array(train_data)
        val_data = np.array(val_data)

        return {
            'train': {'data': train_data, 'labels': np.array(train_labels)},
            'val': {'data': val_data, 'labels': np.array(val_labels)}
        }

    else:
        raise ValueError(f"Unknown model type: {model_type}")


class EnhancedEEGDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for enhanced EEG features."""

    def __init__(self, data, labels, model_type='tcn_transformer'):
        """
        Args:
            data: Prepared data (format depends on model_type)
            labels: Labels array
            model_type: Type of model ('tcn_transformer', 'dbpnet', 'darnet')
        """
        self.model_type = model_type
        self.labels = labels

        if model_type == 'dbpnet':
            self.temporal_data = data['temporal']
            self.frequency_data = data['frequency']
        else:
            self.data = data

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        label = torch.LongTensor([self.labels[idx]])

        if self.model_type == 'dbpnet':
            temporal = torch.Tensor(self.temporal_data[idx])
            frequency = torch.Tensor(self.frequency_data[idx])
            return temporal, frequency, label
        else:
            data = torch.Tensor(self.data[idx])
            return data, label


def apply_csp_transform(train_data: np.ndarray, train_labels: np.ndarray,
                       val_data: np.ndarray, n_components: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply CSP transformation for Task 2 (cross-session).

    Args:
        train_data: Training data (trials, channels, timepoints)
        train_labels: Training labels
        val_data: Validation data (trials, channels, timepoints)
        n_components: Number of CSP components

    Returns:
        train_csp: CSP-transformed training data
        val_csp: CSP-transformed validation data
    """
    from mne.decoding import CSP

    # Transpose to (trials, timepoints, channels) for CSP
    train_data_t = train_data.transpose(0, 2, 1)
    val_data_t = val_data.transpose(0, 2, 1)

    # Initialize and fit CSP
    csp = CSP(
        n_components=n_components,
        reg=None,
        log=None,
        cov_est='concat',
        transform_into='csp_space',
        norm_trace=True
    )

    train_csp = csp.fit_transform(train_data_t, train_labels.flatten())
    val_csp = csp.transform(val_data_t)

    # Transpose back to (trials, channels, timepoints)
    train_csp = train_csp.transpose(0, 2, 1)
    val_csp = val_csp.transpose(0, 2, 1)

    return train_csp, val_csp


# Utility functions for data loading
def get_data_paths(task: int, data_type: str = 'enhanced') -> Dict[str, str]:
    """
    Get data paths for specified task.

    Args:
        task: 1 or 2
        data_type: 'enhanced' for enhanced features, 'preprocessed' for basic preprocessing

    Returns:
        paths: Dictionary with data and label paths
    """
    if task == 1:
        if data_type == 'enhanced':
            return {
                'data_path': '/my_vol/EEG-AAD_audio_visual/features_enhanced/data/',
                'label_path': '/my_vol/EEG-AAD_audio_visual/features_enhanced/label/'
            }
        else:
            return {
                'data_path': '/my_vol/EEG-AAD_audio_visual/preprocessed/data/',
                'label_path': '/my_vol/EEG-AAD_audio_visual/preprocessed/label/'
            }

    elif task == 2:
        if data_type == 'enhanced':
            return {
                'source_data_path': '/my_vol/EEG-AAD_audio-only_part1/features_enhanced/data/',
                'source_label_path': '/my_vol/EEG-AAD_audio-only_part1/features_enhanced/label/',
                'target_data_path': '/my_vol/EEG-AAD_audio_visual/features_enhanced/data/',
                'target_label_path': '/my_vol/EEG-AAD_audio_visual/features_enhanced/label/'
            }
        else:
            return {
                'source_data_path': '/my_vol/EEG-AAD_audio-only_part1/preprocessed/data/',
                'source_label_path': '/my_vol/EEG-AAD_audio-only_part1/preprocessed/label/',
                'target_data_path': '/my_vol/EEG-AAD_audio_visual/preprocessed/data/',
                'target_path': '/my_vol/EEG-AAD_audio_visual/preprocessed/label/'
            }

    else:
        raise ValueError(f"Task must be 1 or 2, got {task}")


if __name__ == "__main__":
    # Test the preprocessing functions
    print("Data preprocessing utilities loaded successfully!")

    # Example usage:
    # features, labels = load_enhanced_features('/path/to/data/', [1, 2, 3])
    # data_dict = prepare_data_for_model(features, labels, 'tcn_transformer', ...)
