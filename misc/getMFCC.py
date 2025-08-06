import sounddevice as sd
import numpy as np
import librosa
import librosa.display

# Define parameters
DURATION = 6  # seconds
SAMPLE_RATE = 44100  # Hz
FILE_PATH = "C:/Users/prana/OneDrive/Desktop/code/ForMyWife/mfccValues/mfccValues.txt"

def record_audio(duration, sample_rate):
    print("Recording...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()  # Wait for recording to finish
    print("Recording complete.")
    return np.squeeze(audio)

def extract_mfcc(audio, sample_rate, n_mfcc=13):
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    mfcc_means = np.mean(mfccs, axis=1)  # Compute mean of each MFCC coefficient
    return mfcc_means[1:]  # Exclude the first MFCC coefficient

def save_mfcc_to_file(mfccs, file_path):
    np.savetxt(file_path, mfccs[None], delimiter=',', fmt='%.6f')
    print(f"MFCC values saved to {file_path}")

if __name__ == "__main__":
    audio_data = record_audio(DURATION, SAMPLE_RATE)
    mfcc_values = extract_mfcc(audio_data, SAMPLE_RATE)
    save_mfcc_to_file(mfcc_values, FILE_PATH)
