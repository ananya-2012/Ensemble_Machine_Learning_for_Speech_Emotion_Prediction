import os
import sys
import pandas as pd
import numpy as np
import librosa
import parselmouth
import scipy
from scipy import stats
import math
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings('ignore')

# Ensure the feature_extraction_utils is in path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Data_exploration'))
from feature_extraction_utils import *

# 1. Gather files
tess_path = "/Users/ananyapandiri/Downloads/doi-10.5683-sp2-e8h2mf"
wav_files = [f for f in os.listdir(tess_path) if f.endswith('.wav')]

path_list = []
emotion_list = []
source_list = []

for f in wav_files:
    # Format is Speaker_Word_Emotion.wav, e.g., OAF_back_angry.wav
    parts = f.replace('.wav', '').split('_')
    if len(parts) >= 3:
        speaker = parts[0]
        emotion = parts[-1].lower()
        
        # map emotion to label
        if emotion == 'angry':
            lbl = 'female_angry'
        elif emotion == 'disgust':
            lbl = 'female_disgust'
        elif emotion == 'fear':
            lbl = 'female_fear'
        elif emotion == 'happy':
            lbl = 'female_happy'
        elif emotion == 'neutral':
            lbl = 'female_neutral'
        elif emotion == 'ps' or emotion == 'surprised' or emotion == 'pleasant_surprised':
            lbl = 'female_surprise'
        elif emotion == 'sad':
            lbl = 'female_sad'
        else:
            lbl = 'Unknown'
            
        path_list.append(os.path.join(tess_path, f))
        emotion_list.append(lbl)
        source_list.append('TESS')

TESS_df = pd.DataFrame({'path': path_list, 'label': emotion_list, 'source': source_list})
print(f"Found {len(TESS_df)} TESS files.")

# Feature Set 1
def extract_feature_set_1(sound_filepath):
    sound = parselmouth.Sound(sound_filepath)
    df = pd.DataFrame()
    attributes = {}

    intensity_attributes = get_intensity_attributes(sound)[0]
    pitch_attributes = get_pitch_attributes(sound)[0]
    attributes.update(intensity_attributes)
    attributes.update(pitch_attributes)

    hnr_attributes = get_harmonics_to_noise_ratio_attributes(sound)[0]
    gne_attributes = get_glottal_to_noise_ratio_attributes(sound)[0]
    attributes.update(hnr_attributes)
    attributes.update(gne_attributes)

    df['local_jitter'] = None
    df['local_shimmer'] = None
    df.at[0, 'local_jitter'] = get_local_jitter(sound)
    df.at[0, 'local_shimmer'] = get_local_shimmer(sound)

    spectrum_attributes = get_spectrum_attributes(sound)[0]
    attributes.update(spectrum_attributes)

    formant_attributes = get_formant_attributes(sound)[0]
    attributes.update(formant_attributes)

    for attribute in attributes:
        df.at[0, attribute] = attributes[attribute]
    
    df.at[0, 'path'] = sound_filepath
    rearranged_columns = df.columns.tolist()[-1:] + df.columns.tolist()[:-1]
    df = df[rearranged_columns]
    return df

print("Extracting Feature Set 1...")
all_df_list = []
for i in tqdm(range(len(TESS_df))):
    all_df_list.append(extract_feature_set_1(TESS_df['path'][i]))
data_exfeat_1 = pd.concat(all_df_list).reset_index(drop=True)

# Feature Set 2
print("Extracting Feature Set 2...")
rms = []
zcr = []
spectral_centroid = []
spectral_bandwidth = []
spectral_contrast = []
spectral_rolloff = []
minF0_list = []
maxF0_list = []
avgF0_list = []
min_intensity_list = []
max_intensity_list = []
avg_intensity_list = []
jitter_list = []
shimmer_list = []
hnr_list = []

for i in tqdm(range(len(TESS_df))):
    y, sr = librosa.load(TESS_df['path'][i])
    S, phase = librosa.magphase(librosa.stft(y))
    rms.append(librosa.feature.rms(S=S).mean())
    zcr.append(librosa.feature.zero_crossing_rate(y).mean())
    spectral_centroid.append(librosa.feature.spectral_centroid(y=y, sr=sr)[0].mean())
    spectral_bandwidth.append(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0].mean())
    spectral_contrast.append(librosa.feature.spectral_contrast(y=y, sr=sr)[0].mean())
    spectral_rolloff.append(librosa.feature.spectral_rolloff(y=y+0.01, sr=sr)[0].mean())
    
    input_sound = parselmouth.Sound(TESS_df['path'][i])
    duration = input_sound.get_total_duration()
    pitch = call(input_sound, "To Pitch", 0.0, 75.0, 600.0)
    minF0 = call(pitch, "Get minimum", 0.0, duration, "Hertz", "Parabolic")
    maxF0 = call(pitch, "Get maximum", 0.0, duration, "Hertz", "Parabolic")
    avgF0 = call(pitch, "Get mean", 0.0, duration, "Hertz")
    
    intensity = call(input_sound, "To Intensity", 75.0, 0.0)
    min_intensity = intensity.get_minimum()
    max_intensity = intensity.get_maximum()
    avg_intensity = intensity.get_average()
    
    point_process = call(input_sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
    jitter = call(point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
    shimmer = call([input_sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    
    harmonicity = call(input_sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)
    
    minF0_list.append(round(minF0 if not math.isnan(minF0) else 0, 3))
    maxF0_list.append(round(maxF0 if not math.isnan(maxF0) else 0, 3))
    avgF0_list.append(round(avgF0 if not math.isnan(avgF0) else 0, 3))
    min_intensity_list.append(round(min_intensity if not math.isnan(min_intensity) else 0, 3))
    max_intensity_list.append(round(max_intensity if not math.isnan(max_intensity) else 0, 3))
    avg_intensity_list.append(round(avg_intensity if not math.isnan(avg_intensity) else 0, 3))
    jitter_list.append(round(jitter if not math.isnan(jitter) else 0, 3))
    shimmer_list.append(round(shimmer if not math.isnan(shimmer) else 0, 3))
    hnr_list.append(round(hnr if not math.isnan(hnr) else 0, 3))

data_exfeat_2 = pd.DataFrame({
    'rms':rms, 'zcr':zcr, 'spectral_centroid':spectral_centroid, 
    'spectral_bandwidth':spectral_bandwidth, 'spectral_contrast':spectral_contrast,
    'spectral_rolloff':spectral_rolloff,'minF0':minF0_list,
    'maxF0':maxF0_list,'avgF0':avgF0_list,'min_intensity':min_intensity_list,
    'max_intensity':max_intensity_list,'avg_intensity':avg_intensity_list,
    'jitter':jitter_list,'shimmer':shimmer_list,'hnr':hnr_list
})

# Feature Set 3
def get_safe_mode(arr):
    m = stats.mode(arr, axis=None)
    if hasattr(m, 'mode'):
        res = m.mode
        return res[0] if isinstance(res, (np.ndarray, list)) else res
    return m[0][0]

def describe_freq(freqs):
    return [np.mean(freqs), np.std(freqs), np.amax(freqs), np.amin(freqs), np.median(freqs),
            stats.skew(freqs, axis=None), stats.kurtosis(freqs, axis=None), np.quantile(freqs, 0.25),
            np.quantile(freqs, 0.75), get_safe_mode(freqs), stats.iqr(freqs)]

print("Extracting Feature Set 3...")
all_list_fft = []
all_list_mfcc = []
for i in tqdm(range(len(TESS_df))):
    y, sr = librosa.load(TESS_df['path'][i])
    fft = np.fft.fftfreq(y.size)
    all_list_fft.append(describe_freq(fft))
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    all_list_mfcc.append(describe_freq(mfcc))

data_exfeat_3_fft = pd.DataFrame(all_list_fft, columns=[
    'mean_fft', 'std_fft', 'maxv_fft', 'minv_fft', 'median_fft', 'skew_fft', 
    'kurt_fft', 'q1_fft', 'q3_fft', 'mode_fft', 'iqr_fft'])

data_exfeat_3_mfcc_raw = pd.DataFrame(all_list_mfcc, columns=[
    'mean_mfcc', 'std_mfcc', 'maxv_mfcc', 'minv_mfcc', 'median_mfcc', 'skew_mfcc', 
    'kurt_mfcc', 'q1_mfcc', 'q3_mfcc', 'mode_mfcc', 'iqr_mfcc'])

data_exfeat_3_mfcc = pd.DataFrame()
for col in data_exfeat_3_mfcc_raw.columns:
    data_exfeat_3_mfcc[col] = [np.mean(x) if isinstance(x, np.ndarray) else x for x in data_exfeat_3_mfcc_raw[col]]

# Combine
print("Combining features...")
data_exfeat_1.drop(columns=['path'], inplace=True)
all_data_exfeat = pd.concat([data_exfeat_1, data_exfeat_2, data_exfeat_3_fft, data_exfeat_3_mfcc], axis=1)

# Add source and class at the end
all_data_exfeat['source'] = TESS_df['source']
all_data_exfeat['class'] = TESS_df['label']

all_data_exfeat.to_csv('all_handcrafted_data_comb.csv', index=False)
print("Saved features to all_handcrafted_data_comb.csv")
