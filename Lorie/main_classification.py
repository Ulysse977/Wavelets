import numpy as np
import matplotlib.pylab as plt
from modulation_classification import *

# ====================================================
# PART 1: Compute thresholds and SNR for real signals
# ====================================================
RUN_PART1 = False
if RUN_PART1 == True:
    path = "C:/Users/lorie/Documents/Etude/CS/3A/Projet rattrapage/Code/Transform-e-ondelette/Lorie/OneDrive_1_20-10-2025"
    filenames = [fn for fn in os.listdir(path) if fn.endswith("data")]  # List all .data files
    TH1_list = np.zeros(len(filenames))
    SNR_list = np.zeros(len(filenames))

    for i, fn in enumerate(filenames):
        print(fn)
        
        # Load signal and annotations
        signal, annotations, _, _ = load_sigmf(path, fn, pytorch=True)
        
        # Detect multiple modulations in the annotations
        print(detect_multiple_modulation(annotations))
        
        # Compute SNR
        SNR_val = calculate_SNR(signal, annotations)
        
        # Compute thresholds TH1 and TH2 using Haar wavelet
        TH1, TH2 = compute_TH1_TH2(signal, annotations)
        TH1_list[i] = TH1
        SNR_list[i] = SNR_val

        # Evaluate Haar-based modulation detection for each segment
        res  = {a['core:description']: [0, 0] for a in annotations if 'core:description' in a}
        for a in annotations:
            mod = a['core:description']
            seg_start = a['core:sample_start']
            seg_count = a['core:sample_count']
            segment = signal[seg_start: seg_start + seg_count + 1]
            
            mod_detected = detect_modulation_haar(segment, TH1=TH1, TH2=TH2)
            if mod.startswith(mod_detected):
                res[mod][1] += 1  # Count correct detection

    plt.figure()
    plt.scatter(SNR_list, TH1_list)
    plt.xlabel('SNR')
    plt.ylabel('VarA threshold (TH1)')
    plt.grid()
    plt.show()



# ====================================================
# PART 2: Compute VarA and VarB features for simulated signals
# ====================================================
RUN_PART2 = True
if RUN_PART2 == True:
    SNR = np.array([3, 5, 7, 10, 15, 20, 25, 30, 35, 40])
    N = 100
    vA, vB = np.zeros((len(SNR), N)), np.zeros((len(SNR), N))  # Arrays to store features
    TH1 = np.zeros(len(SNR))  # Thresholds for VarA
    TH2 = np.zeros(len(SNR))  # Thresholds for VarB

    for i in range(len(SNR)):
        snr = SNR[i]
        print(snr)
        
        # Generate synthetic signals for different modulation types at this SNR
        sig_psk4 = np.array([generate_modulated_signal("PSK", M=4,SNR_dB=snr) for _ in range(100)])
        sig_psk8 = np.array([generate_modulated_signal("PSK", M=8,SNR_dB=snr) for _ in range(100)])
        sig_qam   = np.array([generate_modulated_signal("QAM", SNR_dB=snr) for _ in range(100)])
        sig_qam16 = np.array([generate_modulated_signal("QAM", M=16, SNR_dB=snr) for _ in range(100)])
        sig_fsk   = np.array([generate_modulated_signal("FSK", SNR_dB=snr) for _ in range(100)])

        # Create multi-modulation signals by summing two simple signals
        sig_psk4_psk8 = sig_psk4 + sig_psk8
        sig_psk4_qam16 = sig_psk4 + sig_qam
        sig_fsk_psk4 = sig_fsk + sig_psk4
        sig_qam4_qam16 = sig_qam + sig_qam16
        sig_fsk_qam16 = sig_fsk + sig_qam16

        # Compute VarA and VarB features for all signals
        vAvB_psk8 = np.array([compute_VarA_VarB(sig) for sig in sig_psk8])
        vAvB_psk4 = np.array([compute_VarA_VarB(sig) for sig in sig_psk4])
        vAvB_qam   = np.array([compute_VarA_VarB(sig) for sig in sig_qam])
        vAvB_qam16 = np.array([compute_VarA_VarB(sig) for sig in sig_qam16])
        vAvB_fsk   = np.array([compute_VarA_VarB(sig) for sig in sig_fsk])

        vAvB_psk4_psk8 = np.array([compute_VarA_VarB(sig) for sig in sig_psk4_psk8])
        vAvB_psk8_qam16 = np.array([compute_VarA_VarB(sig) for sig in sig_psk4_qam16])
        vAvB_fsk_psk4 = np.array([compute_VarA_VarB(sig) for sig in sig_fsk_psk4])
        vAvB_qam4_qam16 = np.array([compute_VarA_VarB(sig) for sig in sig_qam4_qam16])
        vAvB_fsk_qam16 = np.array([compute_VarA_VarB(sig) for sig in sig_fsk_qam16])

        # Combine all features for training kNN
        train = np.vstack((vAvB_psk8, vAvB_psk4, vAvB_qam, vAvB_qam16, vAvB_fsk,
                        vAvB_psk4_psk8, vAvB_psk8_qam16, vAvB_fsk_psk4, 
                        vAvB_qam4_qam16, vAvB_fsk_qam16))

        # Create labels corresponding to each signal type
        y = np.repeat(
            ["PSK8", "PSK4", "QAM4", "QAM16", "FSK",
            "PSK4+PSK8", "PSK4+QAM16", "FSK+PSK4",
            "QAM+QAM16", "FSK+QAM16"],
            sig_psk4.shape[0])

        # Train kNN classifier
        clf = KNeighborsClassifier(n_neighbors=3)
        clf.fit(train, y)

        # Predict a new arbitrary point
        VarA_new = 0.4
        VarB_new = 0.02
        print("Predicted class:", clf.predict([[VarA_new, VarB_new]]))

        # Visualize features
        plt.figure()
        plt.title(f'Modulation classification, SNR = {snr}')
        plt.scatter(vAvB_psk4[:, 0], vAvB_psk4[:, 1], label='PSK4', color='cyan', alpha=0.7)
        plt.scatter(vAvB_psk8[:, 0], vAvB_psk8[:, 1], label='PSK8', color='blue', alpha=0.7)
        plt.scatter(vAvB_qam[:, 0], vAvB_qam[:, 1], label='QAM4', color='salmon', alpha=0.7)
        plt.scatter(vAvB_qam16[:, 0], vAvB_qam16[:, 1], label='QAM16', color='red', alpha=0.7)
        plt.scatter(vAvB_fsk[:, 0], vAvB_fsk[:, 1], label='FSK4', color='green', alpha=0.7)
        plt.scatter(vAvB_psk4_psk8[:, 0], vAvB_psk4_psk8[:, 1], label='PSK4 + PSK8', color='darkblue', alpha=0.7)
        plt.scatter(vAvB_qam4_qam16[:, 0], vAvB_qam4_qam16[:, 1], label='QAM4 + QAM16', color='darkred', alpha=0.7)
        plt.scatter(vAvB_psk8_qam16[:, 0], vAvB_psk8_qam16[:, 1], label='PSK4 + QAM16', color='purple', alpha=0.7)
        plt.scatter(vAvB_fsk_qam16[:, 0], vAvB_fsk_qam16[:, 1], label='FSK4 + QAM16', color='yellow', alpha=0.7)
        plt.scatter(vAvB_fsk_psk4[:, 0], vAvB_fsk_psk4[:, 1], label='FSK4 + PSK4', color='springgreen', alpha=0.7)
        plt.xlabel("VarA (no normalization)")
        plt.ylabel("VarB (with normalization)")
        plt.legend()
        plt.grid()
        plt.show()


# ====================================================
# PART 3: Train and evaluate kNN classifier for various SNRs
# ====================================================
RUN_PART3 = True
if RUN_PART3 == True:
    SNR = np.array([3, 5, 7, 10, 15, 20, 25, 30, 35, 40])  # List of SNR values to test
    for snr in SNR:
        print(f"\n=== SNR = {snr} dB ===")

        # Generate training dataset for current SNR
        X_train, y_train = create_dataset(snr, n_samples=100)
        
        # Train kNN classifier with k=3
        clf = train_knn(X_train, y_train, k=3)

        # Generate test dataset for the same SNR
        X_test, y_test = create_dataset(snr, n_samples=50)

        # Evaluate classifier performance
        scores = evaluate_classifier(clf, X_test, y_test)

        # Print per-class accuracy
        for mod, acc in scores.items():
            print(f"{mod:12s} : {acc:.1f} %")