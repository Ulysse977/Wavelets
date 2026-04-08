import torch
import numpy as np
from signal_processing import *

def parse_labels(json_input, sample_count, fft_length = 2048, overlap = 0.5):
    """
    Parse a JSON string or list of label dicts into a list of Label objects.

    Expected JSON format (list of dicts):
    [
        {"name": "signal_A", "lower_freq": 100, "upper_freq": 200, "sample_start": 0, "sample_count": 50},
        {"name": "signal_B", "lower_freq": 300, "upper_freq": 400, "sample_start": 10, "sample_count": 30}
    ]
    Note : This function only works for SPAWC as it assumes the frequencies are normalized between -0.5 and 0.5, which is 
    not the case for every dataset and an overall headache. 
    """
    # Load JSON if given as a string
    if isinstance(json_input, str):
        data = json.loads(json_input)
    elif isinstance(json_input, list):
        data = json_input
    else:
        raise TypeError("Input must be a JSON string or list of dictionaries.")
    waterfall_length = int(np.floor(sample_count/(fft_length*(1-overlap))-1))
    labels = []
    for idx, item in enumerate(data):
        labels.append({
            "id": idx,
            "lower_freq": item["core:freq_lower_edge"],
            "upper_freq": item["core:freq_upper_edge"],
            "sample_start": item["core:sample_start"],
            "sample_count": item["core:sample_count"],
            "waterfall_length": int(np.floor(sample_count/(fft_length*(1-overlap))-1)), # The number of rows in the watefall matrix
            "start_time": int(np.floor(item["core:sample_start"]/sample_count*waterfall_length)),  # The row at which the signal begins
            "end_time": int(np.ceil((item["core:sample_start"] + item["core:sample_count"])/sample_count*waterfall_length)), # The row at which the signal ends
            "frequency_lower_edge": int(np.floor(fft_length/2 + item["core:freq_lower_edge"]*fft_length)), # The column at which the signal begins
            "frequency_upper_edge": int(np.ceil(fft_length/2 + item["core:freq_upper_edge"]*fft_length)),  # The column at which the signal ends         
        })
    return labels

def create_label_matrix(labels, sample_count, fft_length = 2048, overlap = 0.5):
    '''
    This function takes the labels of a sample, the fft_length, overlap and sample count,
    and outputs a boolean matrix that is the same size as the spectrogramm with 1s where there is signal and 0 where the is not
    '''
    
    waterfall_length = int(np.floor(sample_count/(fft_length*(1-overlap))-1))
    matrix = np.zeros((waterfall_length, fft_length), dtype = int)
    for i in range(len(labels)):
        matrix[labels[i]["start_time"]:labels[i]["end_time"], labels[i]["frequency_lower_edge"]:labels[i]["frequency_upper_edge"]] = 1
    return matrix

def create_diff_matrix(segmentation, labels):
    '''
    This function takes the output of a classification algorithm and the labels associated with the file it ran on, 
    and uses them to create a "diff" matrix comprising the values {-1,0,1,2}
    witht the following correspondance : 
    - 0 is a true negative
    - 1 is a false positive
    - 2 is a false negative
    - 3 is a true positive

    This is "segmentation + 2*labels"
    '''
    diff_matrix = segmentation+np.multiply(labels,2)
    return diff_matrix

def compute_metrics(segmentation, labels):
    '''
    This function takes the output of a claffication algorithms (a tensor of 0s and 1s), the labels, computers the "label" occupation matrix
    using the previously defined create_diff_matrix, then computes the ratio of TNs, FPs, FNs, TPs and IoU
    '''
    diff_matrix = create_diff_matrix(segmentation, labels)
    values, counts = torch.unique(diff_matrix, return_counts=True)

    # Store in a dictionary for readability
    counts_dict = {int(v.item()): int(c.item()) for v, c in zip(values, counts)}
    total_datapoints = segmentation.shape[0]*segmentation.shape[1]
    TN = counts_dict[0]/total_datapoints*100 # To have percentages instead of millions of instances
    FP = counts_dict[1]/total_datapoints*100
    try:
        FN = counts_dict[2]/total_datapoints*100
    except: 
        FN = 0 #Essentially, this function creates a dictionnary with indices that correspond to all values present in the dataframe,
        # then counts each occurence and stores the number. For example, [1,3,3] will return {{1:1}, {3:2}} as counts_dict.
        # Here the only possible values are [0,1,2,3], and, while theoretically
        # they should all comprise at least a datapoint, it may not happen in some very edge cases where the detection
        # Is either much too strict or much too loose. In this case, one of those 4 indices may not exist, thus returning an error
        # (no such index) requiring the try [...] except [...] to bypass and set a value for the variable. Ask me how I know. 
    TP = counts_dict[3]/total_datapoints*100
    IoU = TP/(TP + FN + FP) #Also sometimes called Jaccard index
    return TN, FP, FN, TP, IoU

# def sample_characteristics(labels, signal):
#     '''
#     Takes the labels of a sample and returns SNR and fraction of signal vs. no signal
#     '''
#     matrix =  create_label_matrix(labels, sample_count_total, fft_length = 2048, overlap = 0.5)
#     signal_extraction = np.ndarray([0])
#     signal_extraction = torch.from_numpy(signal_extraction)
#     for i in range(len(labels)):
#         signal_extraction = torch.hstack([signal_extraction,signal[labels[i]["sample_start"]:labels[i]["sample_start"]+labels[i]["sample_count"]].unsqueeze(0)])
#     signal_power = torch.mean(torch.square(torch.abs(signal_extraction)))
#     signal_std = torch.std(torch.abs(signal_extraction))
#     if labels[0]["start_time"] == 0:
#         A = compute_waterfall_fft(signal, logarithmic = False)
#         signal_power = torch.square(A[matrix == 1]).mean()
#         noise_power_estimator = torch.square(A[matrix == 0]).mean() # The mean of the spaces on the spectrogram where there is no signal (B == 0)
#         noise_variance_estimator = torch.square(A[matrix == 0].std()) # The second order moment of the noise
#         snr = signal_power/noise_power_estimator
#     else:
#         noise_power_estimator = torch.mean(torch.square(torch.abs(signal[0:labels[0]["sample_start"]-1])))
#         noise_variance_estimator = torch.std(torch.abs(torch.square(signal[0:labels[0]["sample_start"]-1])))
#         snr = signal_power/noise_power_estimator
#         snr2 = signal_std/noise_variance_estimator
#     tf_occupancy_rate = np.sum(matrix)/(matrix.shape[0]*matrix.shape[1]) # The fraction of the waterfall that is occupied
#     temporal_occupancy_rate = signal_extraction.shape[1]/len(signal)
        
#     return temporal_occupancy_rate, float(tf_occupancy_rate), float(10*torch.log10(snr))#, float(10*torch.log10(snr2))



