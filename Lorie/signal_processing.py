import sigmf
import torch, ptwt
import os
import pywt
from display import *

def load_sigmf(path, filename, pytorch=False):

    '''
    IQ signals are stored using the sigmf file. There are two files with two different extensions : .sigmf-data, and .sigmf-meta.
    The .sigmf-data file is not human readable, and requires the .sigmf-meta file to be parsed correctly
    The annotations on the signal are contained inside the .sigmf-meta file (which is a human-readable JSON file) 
    
    This function takes a path as an input and outputs the signal and its annotations
    '''
    signal = sigmf.sigmffile.fromfile(os.path.join(path, filename))
    file_sample_count = signal.sample_count
    sig = signal.read_samples(0, file_sample_count)
    sample_count_total = signal.sample_count
    annotations = signal.get_annotations()
    meta = signal.get_global_info()

    if pytorch:
        sig = torch.tensor(sig, dtype=torch.cfloat) #Returns a datatype Pytorch.Tensor. 
        #If PyTorch is set to False, it returns a numpy complex ndarray
    return sig, annotations, sample_count_total, meta

def compute_waterfall_fft(iq_signal: torch.Tensor, fft_length: int = 2048, overlap: float = 0.5, logarithmic=True):
    '''
    This function takes as inputs : the iq signal as a pytorch tensor, a rolling fft window size (integer),
    An overlap which denotes the stride of the rolling fft window. 
    No overlap (0) for a window of 2048 means that the window moves 2048 points by 2048 points. 
    A typical overlap of 0.5 means that the window is moving by half its width at each movement (here, 1024 points)
    The "logarithmic" boolean denotes if the output should be in dB (logarithmic) or linear. 
    The "linear" term is the magnitude of the FFT squared (the energy of the capture)
    '''
    #assert iq_signal.is_complex(), "IQ signal must be a complex tensor"
    assert 0 <= overlap < 1, "Overlap must be between 0 and 1 (non-inclusive of 1)"
    
    step_size = int(fft_length * (1 - overlap))
    if step_size == 0:
        raise ValueError("Overlap too high for given window size")

    # Pad the signal if needed
    total_frames = (len(iq_signal) - fft_length) // step_size + 1
    frames = torch.stack([
        iq_signal[i * step_size : i * step_size + fft_length]
        for i in range(total_frames)
    ])

    # Apply a window function (Hann window for example)
    window = torch.hann_window(fft_length, periodic=True, device=iq_signal.device)
    frames = frames * window

    # Compute FFT
    spectrum = torch.fft.fft(frames, dim=-1)
    spectrum = torch.fft.fftshift(spectrum, dim=-1)


    # Return magnitude (or log-magnitude if preferred)
    magnitude = torch.abs(spectrum)
    if logarithmic:
        magnitude = 20 * torch.log10(magnitude)
    return magnitude

def compute_spectrogram_cwt(iq_signal: torch.Tensor, wavelet: str, scales, fs=np.nan, idx='all', LOG=True, PLOT=True, device='cpu'):
    """
    Compute a time-frequency energy representation
    using the Continuous Wavelet Transform (CWT) on a complex IQ signal.

    Parameters:
        iq_signal (torch.Tensor or array-like): Complex input signal (IQ data)
        wavelet (str or list): Wavelet name(s) to use for the CWT 
        scales (array-like): Scales used for the wavelet transform 
        fs (float, optional): Sampling frequency of the signal 
        idx (any, optional): Identifier for the signal segment (used for labeling outputs)
        LOG (bool): If True, convert energy to dB scale 
        PLOT (bool): If True, display the resulting spectrogram representation
        device (str): Device for computation ('cpu' or 'cuda')

    Returns:
        dict: Dictionary containing energy maps and associated metadata.
    """
    output = {}

    # Ensure input is a complex torch tensor on the specified device
    if not torch.is_tensor(iq_signal):
        iq_signal = torch.tensor(iq_signal, dtype=torch.cfloat, device=device)

    # Separate real and imaginary parts for independent CWT computation
    iq_signal_real = iq_signal.real.to(device)
    iq_signal_imag = iq_signal.imag.to(device)

    # Normalize wavelet input to a list for unified processing
    if isinstance(wavelet, list):
        wavelets = wavelet
    else:
        wavelets = [wavelet]

    # Process each wavelet independently if many are provided
    for wave in wavelets:
        # Compute CWT for real and imaginary parts
        coef_real, freqs_real = ptwt.cwt(iq_signal_real, scales, wavelet=wave)
        coef_imag, freqs_imag = ptwt.cwt(iq_signal_imag, scales, wavelet=wave)

        # Reconstruct complex coefficients from real and imaginary transforms
        coef = coef_real + 1j * coef_imag  

        # Compute energy of the wavelet coefficients
        energy = torch.abs(coef) ** 2

        # Optional : convert energy to logarithmic (dB) scale
        if LOG:
            energy = 20 * torch.log10(energy)

        # Store results and metadata in output dictionary
        output[wave] = {
            'iq_signal': iq_signal.cpu().numpy(),
            'fs': fs,
            'idx': idx,
            'freqs': freqs_real.cpu().numpy() if torch.is_tensor(freqs_real) else freqs_real,
            'energy': energy.cpu().numpy()
        }

    # Optional : visualize the spectrogram
    if PLOT:
        plot_spectrogram(output)

    return output


def compute_spectrogram_cwt_binarytree(iq_signal: torch.Tensor, wavelet='cmor2.5-1.5', maxlevel=5, PLOT=True, LOG=True, device='cpu'):
    """
    Compute a time-frequency energy representation using a Wavelet Packet Transform (WPT),
    organized as a binary tree decomposition.

    Parameters:
        iq_signal (torch.Tensor or array-like): Input signal
        PLOT (bool): If True, display the resulting energy map
        LOG (bool): If True, convert energy to dB scale
        device (str): Device for computation (not used here but kept for consistency).

    Returns:
        None (displays a plot if PLOT=True).
    """

    # Perform wavelet packet decomposition up to a fixed level
    wp = pywt.WaveletPacket(
        data=iq_signal,
        wavelet=wavelet,
        mode='symmetric',
        maxlevel=maxlevel
    )

    # Extract nodes at the deepest level, ordered by frequency
    nodes = wp.get_level(wp.maxlevel, order='freq')

    # Compute energy for each node (frequency band)
    energy = torch.tensor([np.abs(n.data) ** 2 for n in nodes])

    # Optional : convert energy to logarithmic (dB) scale
    if LOG:
        energy = 20 * torch.log10(energy + 1e-12)

    # Optional : visualize the energy distribution as a time-frequency map
    if PLOT:
        plt.figure(figsize=(5, 4))
        plt.imshow(energy.T, aspect='auto', origin='upper', cmap='viridis')
        plt.ylabel("Time [frame]")
        plt.xlabel("Frequency bins")
        plt.title(f"Spectrogram segment ")
        plt.colorbar(label="Magnitude [dB]")
        plt.show()

    return energy