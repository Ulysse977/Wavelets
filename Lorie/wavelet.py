import pywt
import numpy as np
import matplotlib.pyplot as plt

    ########################
    # WAVELETS DEFINITIONS #
    ########################

# Retrieve list of available continuous wavelets 
wavelist_pywt = pywt.wavelist(kind='continuous')
# print(wavelist_pywt)

# Generate a list of Complex Morlet wavelets with varying parameters
wavelets_cmor = [f"cmor{x:.1f}-{y:.1f}" for x in [0.5, 1.5, 2.5] for y in [0.5, 1.0, 1.5]]

# Generate a time vector for the Haar wavelet definition
t = np.linspace(-0.5, 1.5, 1000)
# Define the Haar wavelet (piecewise function)
haar = np.where((t >= 0) & (t < 0.5), 1,
       np.where((t >= 0.5) & (t < 1), -1, 0))


    ##################
    # WAVELETS PLOTS #
    ##################

fig1, axs1 = plt.subplots(3, 7, figsize=(10, 10), sharex=True, sharey=True)

# Iterate through each subplot and corresponding wavelet
for ax1, wavelet in zip(axs1.flatten(), wavelist_pywt):
    # Generate the wavelet function (haar) and corresponding x values
    [psi, x] = pywt.ContinuousWavelet(wavelet).wavefun(10)
    
    ax1.plot(x, np.real(psi), label="real")
    ax1.plot(x, np.imag(psi), label="imag")

    ax1.set_title(wavelet)
    ax1.set_xlim([-5, 5])
    ax1.set_ylim([-0.8, 1])

ax1.legend()
plt.suptitle("Types of continuous pywt wavelets")


fig, axs2 = plt.subplots(3, 3, figsize=(10, 10), sharex=True, sharey=True)

# Plot each Morlet wavelet with different center frequencies and bandwidths
for ax2, wavelet in zip(axs2.flatten(), wavelets_cmor):
    [psi, x] = pywt.ContinuousWavelet(wavelet).wavefun(10)
    ax2.plot(x, np.real(psi), label="real")
    ax2.plot(x, np.imag(psi), label="imag")
    ax2.set_title(wavelet)
    ax2.set_xlim([-5, 5])
    ax2.set_ylim([-0.8, 1])

ax2.legend()
plt.suptitle("Complex Morlet Wavelets with different center frequencies and bandwidths")


plt.figure(figsize=(6,6))
plt.plot(t, haar, linewidth=2)
# Add horizontal reference line at y = 0
plt.axhline(0, linestyle='--', linewidth=1)
plt.grid(True)
plt.xlabel("t")
plt.ylabel(r"$\psi(t)$")
plt.ylim(-1.5, 1.5)
plt.title("Ondelette de Haar")


plt.show()