import os
import numpy as np
import torch
from display import *
from signal_processing import *
from signal_detection_manager import *

# ------------------------------
# GPU configuration
# ------------------------------

#Comment this line to allow code to run on GPU if available.
os.environ["CUDA_VISIBLE_DEVICES"] = ""  

# Check if PyTorch detects CUDA-capable GPU
torch.cuda.is_available()

# ------------------------------
# Create output directory
# ------------------------------

output_dir = "spectrograms"
os.makedirs(output_dir, exist_ok=True)

# ------------------------------
# Load files
# ------------------------------

path = "OneDrive_1_20-10-2025"  # Folder containing SigMF data files
# List all files ending with "data" in the folder
filenames = [fn for fn in os.listdir(path) if fn.endswith("data")]
print(f"Nombre de fichiers trouvés : {len(filenames)}")

# ------------------------------
# Define processing parameters
# ------------------------------

window_size = 1000 * 2048  # Size of each segment/window for analysis
step = 1024                # Step size between windows (overlap 50%)
wavelet = 'cmor2.5-1.5'   # Complex Morlet wavelet for CWT
scales = np.linspace(500, 1000, 100) # Scales for the CWT (controls frequency resolution)

# ------------------------------
# Process a subset of files
# ------------------------------

for fn in filenames[5:6]:  # Example: process the 6th file only
    # Load IQ signal, annotations, total sample count, and metadata
    iq_signal, annotations, sample_count_total, meta = load_sigmf(path, fn, pytorch=True)

    # Segment the signal into overlapping windows
    segments = [iq_signal[i:i+window_size] for i in range(0, len(iq_signal) - window_size, step)]
    print(f"Number of segments : {len(segments)}")

# ------------------------------
# Process selected segments
# ------------------------------

for idx, seg in enumerate(segments[550:560]):  # Example : only process segments 550 to 559
    fs = meta['core:sample_rate']  # Sampling frequency from metadata

    # Compute spectrogram using continuous wavelet transform
    compute_spectrogram_cwt(seg, wavelet, scales, fs, idx=idx, PLOT=True, LOG=True)

    # Compute wavelet packet tree energy representation
    compute_spectrogram_cwt_binarytree(seg, PLOT=True, LOG=True)

    # Parse annotations to generate labels for the segment
    labels = parse_labels(annotations, sample_count_total)
    # Create a time-frequency label matrix and plot as waterfall
    plot_waterfall(create_label_matrix(labels, sample_count_total, overlap=0))

    # Ensure the plot is rendered
    plt.show()