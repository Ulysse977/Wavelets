import numpy as np
import os
import torch
import matplotlib.pyplot as plt

def plot_signal(signal: torch.Tensor, fs=1, title="Signal IQ"):
    """
    Plot a 1D signal (real or complex) over time.

    Parameters:
        signal (torch.Tensor or array-like): Input signal to plot (can be complex IQ data)
        fs (float): Sampling frequency of the signal
        title (str): Title of the plot
    """
    # Create a time vector based on sampling frequency
    t = np.arange(len(signal)) / fs

    plt.figure(figsize=(10, 4))

    # Plot differently for complex and real signals
    if np.iscomplexobj(signal):
        plt.plot(t, signal.real, label='Real part')
        plt.plot(t, signal.imag, label='Imaginary part')
        plt.ylabel("Magnitude")
        plt.legend()
    else:
        plt.plot(t, signal)
        plt.ylabel("Magnitude")

    plt.xlabel("Time [s]")
    plt.title(title)
    plt.grid()
    plt.show()


def plot_spectrogram(wavelet_tfo: dict, output_dir="spectrograms"):
    """
    Plot spectrograms from a wavelet transforms dictionary output (see function compute_spectrogram_cwt).

    Parameters:
        wavelet_tfo (dict): Dictionary with wavelet names as keys and 
                            values containing 'energy' and 'idx' of segments.
        output_dir (str): Directory to save plotted figures.

    Behavior:
        - If only one wavelet is present, plots a single spectrogram.
        - If multiple wavelets, plots a grid of scalograms (3x3).
        - Saves figures to disk in the specified output directory.
    """

    # Single wavelet case
    if len(wavelet_tfo) == 1:
        wavelet = next(iter(wavelet_tfo))
        spectrum = wavelet_tfo[wavelet]['energy']
        idx = wavelet_tfo[wavelet]['idx']

        plt.figure(figsize=(5, 4))
        plt.imshow(
            spectrum.T,
            aspect='auto',
            cmap='viridis',
            origin='upper'
        )
        plt.ylabel("Time [frame]")
        plt.xlabel("Frequency")
        plt.title(f"Spectrogram segment {idx}")
        plt.colorbar(label="Magnitude [dB]")

        # Save figure
        filename = os.path.join(output_dir, f"spectrogram_{idx:04d}.jpeg")
        plt.tight_layout()
        plt.savefig(filename)
        plt.show()

    # Multiple wavelets: create a 3x3 grid of scalograms
    elif len(wavelet_tfo) > 1:
        fig, axs = plt.subplots(3, 3, figsize=(10, 10), sharex=True, sharey=True)
        for ax, wavelet in zip(axs.flatten(), wavelet_tfo.keys()):
            spectrum = wavelet_tfo[wavelet]['energy']
            idx = wavelet_tfo[wavelet]['idx']

            ax.imshow(
                spectrum.T,
                aspect='auto',
                cmap='viridis',
                origin='upper'
            )
            ax.set_title(wavelet)

        # Save figure
        filename = os.path.join(output_dir, f"scalogram_{idx:04d}.jpeg")
        plt.tight_layout()
        plt.savefig(filename)
        plt.show()


def plot_waterfall(waterfall: torch.Tensor):
    """
    Display a 2D waterfall representation (time-frequency map) of a signal.

    Parameters:
        waterfall (torch.Tensor or 2D array): Time-frequency magnitude map (from STFT)
    """

    plt.figure(figsize=(5, 5))
    plt.imshow(
        waterfall,
        aspect='auto',
        origin='upper',
        cmap='viridis'
    )
    plt.colorbar(label='Magnitude (dB)')
    plt.ylabel('Time (Frames)')
    plt.xlabel('Frequency Bins')
    plt.title('Waterfall (Spectrogram)')
    plt.show()