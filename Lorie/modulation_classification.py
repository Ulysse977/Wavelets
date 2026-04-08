import numpy as np
import torch
import pywt
from scipy.signal import medfilt
from signal_processing import * 
from display import * 
from signal_tools import *
from sklearn.neighbors import KNeighborsClassifier

def detect_modulation_haar(signal: torch.Tensor, TH1, TH2):
    """
    Detect the modulation type of a complex IQ signal using the Haar wavelet method
    proposed by Liang Hong et al.

    The method relies on wavelet decomposition and variance analysis of the coefficients.

    Parameters:
        signal (torch.Tensor): Complex IQ signal to classify
        TH1 (float): Threshold for VarA (variance of unnormalized branch)
        TH2 (float): Threshold for VarB (variance of normalized branch)

    Returns:
        str: Detected modulation type: 'PSK', 'QAM', 'FSK', or 'Unknown'
    """

    # Step 1: Convert to magnitude if complex
    if torch.is_complex(signal):
        sign = torch.abs(signal).cpu().numpy() 
    else:
        sign = signal.cpu().numpy()

    # -----------------------------
    # Branch A: Without normalization
    # -----------------------------
    coeffs_A, _ = pywt.dwt(sign, 'haar')  # Single-level Haar DWT
    filt_A = medfilt(np.abs(coeffs_A), kernel_size=5)  # Median filter to remove transition pics
    VarA = np.var(filt_A) 

    # -----------------------------
    # Branch B: With amplitude normalization
    # -----------------------------
    norm_sign = sign / np.max(np.abs(sign))  
    coeffs_B, _ = pywt.dwt(norm_sign, 'haar')
    filt_B = medfilt(np.abs(coeffs_B), kernel_size=5)
    VarB = np.var(filt_B)

    # -----------------------------
    # Step 3: Classify modulation based on thresholding VarA and VarB
    # -----------------------------
    if VarA < TH1 and VarB < TH2:
        modulation = 'PSK'
    elif VarA > TH1 and VarB < TH2:
        modulation = 'QAM'
    elif VarA > TH1 and VarB > TH2:
        modulation = 'FSK'
    else:
        modulation = 'Unknown'

    return modulation

def compute_VarA_VarB(signal: torch.Tensor):
    """
    Compute the two variance-based features (VarA and VarB) used for modulation classification
    according to the Haar wavelet method.

    Parameters:
        signal (torch.Tensor): Input signal (complex or real)

    Returns:
        tuple: (VarA, VarB)
            VarA : Variance of the filtered wavelet coefficients without amplitude normalization.
            VarB : Variance of the filtered wavelet coefficients after amplitude normalization.
    """

    # -----------------------------
    # Branch A: Unnormalized signal
    # -----------------------------

    # Perform Haar wavelet decomposition and extract level 1 coefficients
    coeffs_A = pywt.wavedec(signal, 'haar', level=5)[1]
    # Median filter to remove transition pics
    VarA = np.var(medfilt(np.abs(coeffs_A), 5))

    # -----------------------------
    # Branch B: Normalized signal
    # -----------------------------

    norm_sign = signal / np.max(np.abs(signal))
    # Perform Haar wavelet decomposition and extract level 1 coefficients
    coeffs_B = pywt.wavedec(norm_sign, 'haar', level=5)[1]
    # Median filter to remove transition pics
    VarB = np.var(medfilt(np.abs(coeffs_B), 5))

    return VarA, VarB

def compute_TH1_TH2(signal: torch.Tensor, annotations : list, PLOT=False):
    """
    Compute threshold values TH1 and TH2 for modulation classification
    using Haar wavelet-based features VarA and VarB.

    These thresholds are used to separate PSK and QAM signals
    based on variance statistics of wavelet coefficients.

    Parameters:
        signal (torch.Tensor): Input IQ signal (complex or real).
        annotations (list): List of signal segment annotations (each with modulation type, start, count).
        PLOT (bool): If True, plot VarA vs VarB scatter plot with thresholds.

    Returns:
        tuple: (TH1, TH2)
            TH1 : Threshold for VarA (unnormalized signal)
            TH2 : Threshold for VarB (normalized signal)
    """

    # Initialize dictionary to store VarA and VarB values for each modulation type
    var_table = {'PSK': [], 'QAM': []}

    # Loop over all annotated segments
    for a in annotations:
        mod = a['core:description']              # Modulation type from annotation
        seg_start = a['core:sample_start']       # Start index of the segment
        seg_count = a['core:sample_count']       # Number of samples in segment
        segment = signal[seg_start: seg_start + seg_count + 1]  # Extract segment

        # Only consider PSK and QAM for threshold computation
        if mod.startswith(('PSK', 'QAM')):
            # Convert complex signal to magnitude if needed
            if torch.is_complex(segment):
                sign = torch.abs(segment).cpu().numpy()
            else:
                sign = segment.cpu().numpy()

            # -----------------------------
            # Branch A: Unnormalized signal
            # -----------------------------
            coeffs_A, _ = pywt.dwt(sign, 'haar')               
            VarA = np.var(medfilt(np.abs(coeffs_A), 7))        

            # -----------------------------
            # Branch B: Normalized signal
            # -----------------------------
            norm_sign = sign / np.max(np.abs(sign))             
            coeffs_B, _ = pywt.dwt(norm_sign, 'haar')
            VarB = np.var(medfilt(np.abs(coeffs_B), 7))

            # Store computed (VarA, VarB) in table for the modulation type
            var_table[mod[:3]].append((VarA, VarB))

    # Collect all VarA and VarB values across modulation types
    VarA_values = np.array([v[0] for vals in var_table.values() for v in vals])
    VarB_values = np.array([v[1] for vals in var_table.values() for v in vals])

    # Compute thresholds as 80% of the median values
    TH1 = np.median(VarA_values) * 0.8
    TH2 = np.median(VarB_values) * 0.8

    # Optional: Plot VarA vs VarB scatter plot with threshold lines
    if PLOT:
        for mod, values in var_table.items():
            vA, vB = zip(*values)
            plt.scatter(vA, vB, label=mod, alpha=0.7)

        plt.xlabel("VarA (unnormalized)")
        plt.axvline(x=TH1, color='gray', linestyle='--')
        plt.ylabel("VarB (normalized)")
        plt.axhline(y=TH2, color='gray', linestyle='--')
        plt.legend()
        plt.grid()
        plt.show()

    return TH1, TH2

def extract_features(signals : list):
    """
    Extract features (VarA, VarB) from a set of signals.

    Parameters:
        signals (list of torch.Tensor): List of IQ signals

    Returns:
        np.ndarray: Array of shape (N_signals, 2) with features [VarA, VarB].
    """
    features = [compute_VarA_VarB(sig)[:2] for sig in signals]
    return np.array(features)

def create_dataset(snr, n_samples=500):

    """
    Create a labeled dataset of synthetic signals for multiple modulation types.

    Parameters:
        snr (float): Desired SNR in dB.
        n_samples (int): Number of samples per basic modulation type.

    Returns:
        tuple: (X, y)
            - X: feature array of shape (N_total, 2)
            - y: labels array of shape (N_total,)
    """
    # Generate single-modulation signals
    sig = {
        "PSK4": generate_batch("PSK", snr, M=4, fs=20000, n_samples=n_samples),
        "PSK8": generate_batch("PSK", snr, M=8, n_samples=n_samples),
        "QAM4": generate_batch("QAM", snr, M=4, n_samples=n_samples),
        "QAM16": generate_batch("QAM", snr, M=16, n_samples=n_samples),
        "FSK": generate_batch("FSK", snr, M=4, n_samples=n_samples),
    }

    # Generate multi-modulation signals by summing existing ones
    sig.update({
        "PSK4+PSK8": sig["PSK4"] + sig["PSK8"],
        "PSK4+QAM4": sig["PSK4"] + sig["QAM4"],
        "FSK+PSK4": sig["FSK"] + sig["PSK4"],
        "QAM4+QAM16": sig["QAM4"] + sig["QAM16"],
        "FSK+QAM16": sig["FSK"] + sig["QAM16"],
    })

    # Extract features and assign labels
    X, y = [], []
    for label, signals in sig.items():
        feats = extract_features(signals)
        X.append(feats)
        y.append(np.full(len(feats), label))

    return np.vstack(X), np.concatenate(y)

def train_knn(X_train: np.ndarray, y_train: np.ndarray, k=3):
    """
    Train a k-Nearest Neighbors (kNN) classifier.

    Parameters:
        X_train (array-like): Training feature matrix of shape (n_samples, n_features)
        y_train (array-like): Training labels of shape (n_samples,)
        k (int, optional): Number of nearest neighbors to use (default=3)

    Returns:
        clf (KNeighborsClassifier): Trained kNN classifier
    """
    # Initialize kNN classifier with specified number of neighbors
    clf = KNeighborsClassifier(n_neighbors=k)
    
    # Fit the classifier on the training data
    clf.fit(X_train, y_train)
    
    return clf

def evaluate_classifier(clf, X_test, y_test):
    """
    Evaluate a classifier on a test dataset and return per-class accuracy.

    Parameters:
        clf (sklearn classifier): Trained classifier 
        X_test (array-like): Test feature matrix of shape (n_samples, n_features)
        y_test (array-like): True test labels of shape (n_samples,)

    Returns:
        results (dict): Dictionary of per-class accuracies (in percentage),
                        keys are class labels, values are accuracy [%]
    """
    # Predict labels for test data
    y_pred = clf.predict(X_test)
    
    results = {}

    # Compute accuracy separately for each class
    for label in np.unique(y_test):
        mask = y_test == label                       # Mask samples belonging to the current class
        accuracy = np.mean(y_pred[mask] == y_test[mask])  # Fraction of correct predictions
        results[label] = 100 * accuracy             # Convert to percentage

    return results

