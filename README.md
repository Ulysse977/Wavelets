# Wavelet Signal Analysis

Python toolkit for **signal modulation detection and classification** using wavelet transforms, statistical features, and deep learning approaches. This project includes tools to generate synthetic signals, compute features like SNR, detect modulation types using traditional wavelet methods and modern CNN-based classifiers, and visualize time-frequency representations.

---

## Table of Contents

- [Overview](#overview)  
- [Project Structure](#project-structure)  
- [Installation](#installation)  
- [Dependencies](#dependencies)  
- [Modules](#modules)  
  - `display`  
  - `signal_processing`  
  - `signal_detection_manager`  
  - `modulation_classification`  
  - `signal_tools`  
  - `wavelet`  
- [Deep Learning Components](#deep-learning-components)  
- [Usage Examples](#usage-examples)  
- [Contributing authors](#Contributing authors)

---

## Overview

This project implements multiple approaches for signal analysis:

### Traditional Wavelet-Based Methods (Lorie/)

1. **Synthetic IQ signal generation**  
   - PSK, QAM, and FSK modulations  
   - Configurable SNR and modulation order  
   - Multi-modulation signals  

2. **Feature extraction for classification**  
   - Statistical features (`VarA`, `VarB`) via Haar wavelet decomposition  

3. **Modulation detection**  
   - Haar wavelet-based detection (`PSK`, `QAM`, `FSK`)  
   - Threshold computation (`TH1`, `TH2`)  

4. **Classifier training**  
   - K-Nearest Neighbors (KNN) classifier for modulation type prediction  

5. **Visualization**  
   - Time-frequency spectrograms (CWT and Wavelet Packet)  
   - Waterfall FFT plots  
   - VarA/VarB scatter plots for modulation separation  

### Deep Learning Methods (Ulysse/)

6. **Signal Detection with U-Net**  
   - Semantic segmentation for signal presence detection  
   - Trained on spectrogram data  
   - Pre-trained model available (`unet_slt_fused_checkpoint.pth`)  

7. **Combined Detection and AMC with CNN**  
   - Convolutional Neural Network for automatic modulation classification on detected signals  
   - Classification of modulation types (PSK, QAM, FSK, etc.) after detection  
   - Pre-trained model available (`amc_cnn_best.pth`)  

8. **Jupyter Notebooks for Training and Inference**  
   - Interactive notebooks for model training and evaluation  
   - Data preparation and visualization tools  

**Note**: The pipeline for Ulysse/ components is: first perform signal detection, then apply detection + modulation classification.  

---

## Project Structure and modules
```
Project Root
│
├─ Lorie/                          
│   ├─ display.py                   # Visualization utilities (plots, spectrograms)
│   ├─ signal_processing.py         # Signal processing functions (CWT, FFT, windowing)
│   ├─ signal_detection_manager.py  # Main routines for detection and threshold computation
│   ├─ modulation_classification.py # Feature extraction and modulation detection (VarA/VarB)
│   ├─ signal_tools.py              # Signal generation, batch creation, SNR calculation
│   ├─ wavelet.py                   # Overview of available wavelets
│   ├─ main_detection.py            # Script to run detection on files and synthetic signals
│   └─ main_classification.py       # Script to run classification
├─ Ulysse/                         
│   ├─ Detection_and_AMC.ipynb      # Notebook for combined detection + modulation classification
│   ├─ Detection.ipynb              # Notebook for signal detection using U-Net
│   ├─ amc_cnn_best.pth             # Pre-trained CNN model for modulation classification
│   ├─ unet_slt_fused_checkpoint.pth # Pre-trained U-Net model for signal detection
│   ├─ data/                        # Directory for signal data files (.data, .sigmf) from wide_band_modrec
│   └─ detection_data/              # Directory for detection datasets
│
└─ README.md                        # Project documentation
```

---

## Installation

1. **Clone the repository:**

```bash
git clone <repository-url>
```

2. **Install needed Python packages:**
```bash
pip install numpy torch matplotlib pywt scipy scikit-learn sigmf tqdm altair seaborn
```

For deep learning components, ensure PyTorch is installed with CUDA support if using GPU:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Data Preparation for Ulysse/ Components**

Before using the deep learning components in Ulysse/, download the signal data and metadata from the wide_band_modrec dataset and place them in the `Ulysse/data/` directory. This includes `.data` files and corresponding `.sigmf` metadata files.

---

## Dependencies

- numpy: Numerical computations
- torch: Deep learning framework
- matplotlib: Plotting and visualization
- pywt: Wavelet transforms
- scipy: Scientific computing
- scikit-learn: Machine learning algorithms
- sigmf: Signal metadata format handling
- tqdm: Progress bars
- altair: Statistical visualization
- seaborn: Statistical plotting

---

## Modules

### Lorie/ Modules

- **`display`**: Visualization utilities for signals, spectrograms, and waterfall plots
- **`signal_processing`**: Core signal processing functions including CWT, FFT, and spectrogram computation
- **`signal_detection_manager`**: Detection algorithms and performance metrics computation
- **`modulation_classification`**: Haar wavelet-based modulation detection and KNN classification
- **`signal_tools`**: Signal generation, SNR calculation, and data preparation utilities
- **`wavelet`**: Wavelet configuration and available wavelet families overview

### Deep Learning Components

The Ulysse/ folder contains deep learning implementations:

- **CNN for AMC**: Convolutional Neural Network for automatic modulation classification using IQ constellations
- **U-Net for Detection**: U-Net architecture for signal detection via semantic segmentation on spectrograms
- **Jupyter Notebooks**: Interactive environments for training, evaluation, and inference

---

## Usage Examples

### Traditional Methods

Examples are provided in `main` files in the Lorie/ directory:

- `main_detection.py`: Run signal detection on synthetic or real signals
- `main_classification.py`: Train and evaluate modulation classifiers

### Deep Learning Methods

1. **Signal Detection**:
   - Open `Detection.ipynb`
   - Load signal data from `data/` directory
   - Run U-Net-based detection on spectrogram representations

2. **Combined Detection and Modulation Classification**:
   - Open `Detection_and_AMC.ipynb`
   - Perform detection first, then apply CNN-based AMC on detected signals
   - Use pre-trained models or train from scratch

**Pipeline**: Always run detection first (`Detection.ipynb`), then proceed to combined detection + classification (`Detection_and_AMC.ipynb`).

For detailed usage, refer to the docstrings in each module and the notebook cells.

---

## Contributing authors

- Lorie TURCO : lorie.turco@student-cs.fr
- Ulysse [Last Name] : ulysse.zamboni@student-cs.fr