import numpy as np
import torch

def get_unmodulated_segment(signal : torch.Tensor, annotations : list):
    """
    Extract the longest segment of a signal that does not overlap with any modulation annotations.

    Parameters:
        signal (torch.Tensor or array-like): The input signal from which to extract the unmodulated segment
        annotations (list of dicts): Annotations describing modulated segments. Each dict must contain:
            - 'core:sample_start': start index of the modulation
            - 'core:sample_count': number of samples in the modulation

    Returns:
        tuple: (unmodulated_signal, (start_idx, end_idx)) or ([], []) if no unmodulated segment exists
    """
    # Sort annotations in ascending order of start time
    ann = sorted(annotations, key=lambda x: x['core:sample_start'])
    unmod_segments = []

    # Segment before the first modulation
    if ann[0]['core:sample_start'] > 0:
        unmod_segments.append((0, ann[0]['core:sample_start']))

    # Segments between two modulations
    for i in range(len(ann) - 1):
        sample_end = ann[i]['core:sample_start'] + ann[i]['core:sample_count']
        start_next = ann[i+1]['core:sample_start']
        if start_next > sample_end:
            unmod_segments.append((sample_end, start_next))

    # Segment after the last modulation
    last_end = ann[-1]['core:sample_start'] + ann[-1]['core:sample_count']
    if last_end < len(signal):
        unmod_segments.append((last_end, len(signal)))

    # Return the longest unmodulated segment
    if len(unmod_segments) == 0:
        return [], []
    else:
        start, end = max(unmod_segments, key=lambda x: x[1] - x[0])
        return signal[start:end], (start, end)


def calculate_SNR(signal: torch.Tensor, annotation : list):
    """
    Calculate the SNR of a signal using the unmodulated segment as noise reference.

    Parameters:
        signal (torch.Tensor or array-like): Complex IQ signal.
        annotation (list of dicts): Modulated regions as provided by annotations.

    Returns:
        float: SNR in dB, or np.nan if no unmodulated segment exists.
    """
    unmod_signal, _ = get_unmodulated_segment(signal, annotation)
    if len(unmod_signal) == 0:
        return np.nan
    else:
        x = torch.abs(unmod_signal)
        mean_power = torch.mean(x)
        variance = torch.var(x)
        SNR = (mean_power ** 2) / variance
        SNR_dB = 10 * torch.log10(SNR)
        return SNR_dB


def generate_modulated_signal(mod_type: str,
                                   num_symbols=50,
                                   fs=200_000,
                                   fc=20_000,
                                   Rs=600,
                                   M=4,
                                   SNR_dB=10):
    """
    Generate a modulated IQ signal (PSK, QAM, FSK) with additive white Gaussian noise.

    Parameters:
        mod_type (str): Modulation type, one of "PSK", "QAM", or "FSK".
        num_symbols (int): Number of symbols to generate.
        fs (int): Sampling frequency in Hz.
        fc (int): Carrier frequency in Hz (not applied directly here, placeholder for baseband).
        Rs (int): Symbol rate (symbols per second).
        M (int): Modulation order (e.g., 4 for QPSK or 16-QAM).
        SNR_dB (float): Desired SNR in dB.

    Returns:
        torch.Tensor: Complex IQ signal of length N = num_symbols * samples_per_symbol.
    """
    Ns = int(fs // Rs)        # Samples per symbol
    N = num_symbols * Ns      # Total number of samples
    t = np.arange(N) / fs     # Time vector

    # PSK modulation
    if mod_type.upper() == "PSK":
        bits = np.random.randint(0, M, num_symbols)
        phases = 2 * np.pi * bits / M
        baseband = np.repeat(np.exp(1j * phases), Ns)
        s = baseband  # Carrier multiplication optional

    # QAM modulation
    elif mod_type.upper() == "QAM":
        m = int(np.sqrt(M))
        symbols = np.random.randint(0, M, num_symbols)
        I = 2*(symbols % m) - (m - 1)
        Q = 2*(symbols // m) - (m - 1)
        base = I + 1j*Q
        baseband = np.repeat(base, Ns)
        s = baseband  # Carrier multiplication optional

    # FSK modulation
    elif mod_type.upper() == "FSK":
        bits = np.random.randint(0, M, num_symbols)
        deltaf = 1200
        f_list = np.array([-1.5*deltaf, -0.5*deltaf, 0.5*deltaf, 1.5*deltaf])
        baseband = np.zeros(N, dtype=complex)
        psi = 2*np.pi*np.random.rand(num_symbols)

        for i, b in enumerate(bits):
            f_i = f_list[b]
            phase = psi[i]
            n0 = i * Ns
            n1 = n0 + Ns
            tt = np.arange(Ns) / fs
            baseband[n0:n1] = np.exp(1j*(2*np.pi*f_i*tt + phase))

        s = baseband  # Carrier multiplication optional

    # Additive white Gaussian noise
    Ps = np.mean(np.abs(s)**2)
    SNR_lin = 10**(SNR_dB/10)
    Pn = Ps / SNR_lin
    noise = np.sqrt(Pn/2) * (np.random.randn(N) + 1j*np.random.randn(N))
    x = s + noise

    return torch.tensor(x, dtype=torch.complex64)


def add_modulations(signals: list):
    """
    Sum multiple signals together to create a composite signal.

    Parameters:
        signals (list of array-like): Signals to combine

    Returns:
        array-like: Combined signal truncated to the shortest length
    """
    N = min(len(s) for s in signals)
    data = sum(s[:N] for s in signals)
    return data


def group_by_sample_start(annotations : list):
    """
    Group modulation descriptions by their starting sample index.

    Parameters:
        annotations (list of dicts): Modulated segments

    Returns:
        dict: Keys are sample start indices, values are lists of descriptions.
    """
    grouped = {}
    for item in annotations:
        start = item['core:sample_start']
        desc = item['core:description']
        if start not in grouped:
            grouped[start] = []
        grouped[start].append(desc)
    return grouped


def detect_multiple_modulation(annotations : list):
    """
    Detect locations where multiple modulations start at the same sample index.

    Parameters:
        annotations (list of dicts): Modulated segments

    Returns:
        dict: Keys are sample start indices, values are lists of overlapping modulations.
    """
    multiple_mod = {}
    grouped = group_by_sample_start(annotations)
    for sample_start in grouped:
        if len(grouped[sample_start]) > 1:
            multiple_mod[sample_start] = grouped[sample_start]
    return multiple_mod


def generate_batch(mod, snr, M, fs=200_000, n_samples=100):
    """
    Generate a batch of signals for a given modulation type and SNR.

    Parameters:
        mod (str): Modulation type ("PSK", "QAM", "FSK")
        M (int): Modulation order
        snr (float): Signal-to-noise ratio in dB
        fs (int): Sampling frequency
        n_samples (int): Number of signals to generate

    Returns:
        np.ndarray: Array of shape (n_samples, signal_length)
    """
    return np.stack([
        generate_modulated_signal(mod, M=M, SNR_dB=snr)
        for _ in range(n_samples)
    ])


