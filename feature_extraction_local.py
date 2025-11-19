"""
Enhanced Feature Extraction for EEG-AAD Tasks - Local Version
Extracts multiple feature types from raw EEG data:
- Power Spectral Density (PSD) for alpha and beta bands
- Wavelet features (entropy and energy)
- Phase Lag Index (PLI) for functional connectivity
- Covariance matrices for Riemannian geometry
"""

import os
import argparse
import numpy as np
import multiprocessing
from pathlib import Path
from scipy import signal
from scipy.stats import entropy as shannon_entropy
import pywt
import time

def extract_psd_features(eeg_data, fs):
    """Extract Power Spectral Density features."""
    n_channels = eeg_data.shape[0]
    psd_features = np.zeros((n_channels, 2))
    alpha_band = (8, 13)
    beta_band = (13, 30)

    for ch in range(n_channels):
        freqs, psd = signal.welch(eeg_data[ch], fs=fs, nperseg=min(256, eeg_data.shape[1]))
        alpha_idx = np.logical_and(freqs >= alpha_band[0], freqs <= alpha_band[1])
        alpha_power = np.mean(psd[alpha_idx])
        beta_idx = np.logical_and(freqs >= beta_band[0], freqs <= beta_band[1])
        beta_power = np.mean(psd[beta_idx])
        psd_features[ch, 0] = alpha_power
        psd_features[ch, 1] = beta_power

    return np.log1p(psd_features)

def extract_wavelet_features(eeg_data):
    """Extract Wavelet features."""
    n_channels = eeg_data.shape[0]
    wavelet_features = np.zeros((n_channels, 2))
    wavelet = 'db4'
    level = 4

    for ch in range(n_channels):
        try:
            wp = pywt.WaveletPacket(data=eeg_data[ch], wavelet=wavelet, mode='symmetric', maxlevel=level)
            coeffs = []
            for node in wp.get_level(level, 'natural'):
                coeffs.extend(node.data)
            coeffs = np.array(coeffs)
            coeffs_squared = coeffs ** 2
            coeffs_squared = coeffs_squared / (np.sum(coeffs_squared) + 1e-10)
            wavelet_entropy = shannon_entropy(coeffs_squared + 1e-10)
            wavelet_energy = np.sum(coeffs_squared)
            wavelet_features[ch, 0] = wavelet_entropy
            wavelet_features[ch, 1] = wavelet_energy
        except Exception as e:
            print(f"Warning: Wavelet extraction failed for channel {ch}: {e}")
            wavelet_features[ch, :] = 0

    return wavelet_features

def extract_pli_features(eeg_data, fs):
    """Extract Phase Lag Index (PLI)."""
    n_channels = eeg_data.shape[0]
    pli_matrix = np.zeros((n_channels, n_channels))
    sos = signal.butter(4, [8, 13], btype='bandpass', fs=fs, output='sos')
    filtered_data = np.zeros_like(eeg_data)

    for ch in range(n_channels):
        filtered_data[ch] = signal.sosfilt(sos, eeg_data[ch])

    analytic_signal = signal.hilbert(filtered_data, axis=1)
    phase = np.angle(analytic_signal)

    for ch1 in range(n_channels):
        for ch2 in range(ch1 + 1, n_channels):
            phase_diff = phase[ch1] - phase[ch2]
            pli = np.abs(np.mean(np.sign(phase_diff)))
            pli_matrix[ch1, ch2] = pli
            pli_matrix[ch2, ch1] = pli

    return pli_matrix

def extract_covariance_features(eeg_data):
    """Extract covariance matrix."""
    cov_matrix = np.cov(eeg_data)
    epsilon = 1e-6
    cov_matrix += epsilon * np.eye(cov_matrix.shape[0])
    return cov_matrix

def process_subject(args):
    """Process a single subject."""
    subject_id, data_source, base_dir = args
    
    print(f"Processing Subject {subject_id} from {data_source}...")
    
    base_path = Path(base_dir)
    
    if data_source == 'audio_visual':
        data_path = base_path / "EEG-AAD_audio_visual/preprocessed/data" / f"S{subject_id}.npy"
        label_path = base_path / "EEG-AAD_audio_visual/preprocessed/label" / f"S{subject_id}.npy"
        output_data_path = base_path / "EEG-AAD_audio_visual/features_enhanced/data"
        output_label_path = base_path / "EEG-AAD_audio_visual/features_enhanced/label"
    elif data_source == 'audio_only_part1':
        data_path = base_path / "EEG-AAD_audio-only_part1/preprocessed/data" / f"S{subject_id}.npy"
        label_path = base_path / "EEG-AAD_audio-only_part1/preprocessed/label" / f"S{subject_id}.npy"
        output_data_path = base_path / "EEG-AAD_audio-only_part1/features_enhanced/data"
        output_label_path = base_path / "EEG-AAD_audio-only_part1/features_enhanced/label"
    else:
        return {"status": "error", "message": f"Unknown data source: {data_source}"}

    output_data_path.mkdir(parents=True, exist_ok=True)
    output_label_path.mkdir(parents=True, exist_ok=True)

    try:
        eeg_data = np.load(data_path)
        labels = np.load(label_path)
    except FileNotFoundError as e:
        return {"status": "error", "message": str(e)}

    fs = 128
    n_trials = eeg_data.shape[0]
    all_features = []

    for trial_idx in range(n_trials):
        trial_data = eeg_data[trial_idx].T # (channels, timepoints)
        
        psd_features = extract_psd_features(trial_data, fs)
        wavelet_features = extract_wavelet_features(trial_data)
        pli_features = extract_pli_features(trial_data, fs)
        cov_features = extract_covariance_features(trial_data)
        
        channel_features = np.concatenate([psd_features, wavelet_features], axis=1)
        
        combined_features = {
            'eeg': trial_data,
            'psd': psd_features,
            'wavelet': wavelet_features,
            'pli': pli_features,
            'covariance': cov_features,
            'channel_features': channel_features
        }
        all_features.append(combined_features)

    np.save(output_data_path / f"S{subject_id}.npy", all_features, allow_pickle=True)
    np.save(output_label_path / f"S{subject_id}.npy", labels)
    
    return {"status": "success", "subject_id": subject_id}

def main():
    parser = argparse.ArgumentParser(description="Extract features from EEG data.")
    parser.add_argument("--data-dir", type=str, default="./data", help="Base directory containing datasets")
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count(), help="Number of worker processes")
    parser.add_argument("--subjects", type=str, default="all", help="Comma-separated list of subject IDs or 'all'")
    
    args = parser.parse_args()
    
    sources = ['audio_visual', 'audio_only_part1']
    
    if args.subjects == "all":
        subject_ids = list(range(1, 31)) # S1-S30
    else:
        subject_ids = [int(x) for x in args.subjects.split(",")]

    tasks = []
    for source in sources:
        for sid in subject_ids:
            tasks.append((sid, source, args.data_dir))
            
    print(f"Starting feature extraction for {len(tasks)} tasks using {args.workers} workers...")
    
    with multiprocessing.Pool(processes=args.workers) as pool:
        results = list(pool.imap_unordered(process_subject, tasks))
        
    successful = sum(1 for r in results if r['status'] == 'success')
    print(f"Completed {successful}/{len(tasks)} tasks successfully.")

if __name__ == "__main__":
    main()
