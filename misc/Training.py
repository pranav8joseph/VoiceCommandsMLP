import sounddevice as sd 
import numpy as np
import scipy.signal as signal
import scipy.io.wavfile as wav
import librosa 
import os 
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.signal import butter, lfilter

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    y = signal.lfilter(b, a, data)
    return y

def add_noise(data, noise_factor=0.005):
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    augmented_data = augmented_data.astype(type(data[0]))
    return augmented_data

def record_and_save_audio(sample_number):

    """Record Audio"""

    duration = 10 #seconds 
    sample_rate = 44100 #Hz

    print(f"Recording {sample_number}/20...")
    recording = sd.rec(int(duration*sample_rate), samplerate=sample_rate, channels=1, dtype=np.int16)
    sd.wait() #wait til recording finishes
    print("recording finished")

    # Apply the bandpass filter to reduce noise
    filtered_recording = bandpass_filter(recording.flatten(), lowcut=300, highcut=3400, fs=sample_rate)

    # add data augmentation by injecting a small amount of random noise into the training data. 
    # This helps the model become more robust to noise
    filtered_recording = add_noise(filtered_recording)

    # Reshape filtered data back to original format
    filtered_recording = filtered_recording.reshape(-1, 1)

    #save recording as WAV file 
    wav.write('output/output.wav', sample_rate, filtered_recording)
    print("Filtered audio saved as 'output/output.wav'.")

    """Load Audio"""

    audio_path = 'output/output.wav'
    #librosa function loads audio file and returns numpy array containing audio data and sample rate of audio
    #sr=none means loading audio with original sample rate not resampling it
    audio, sample_rate = librosa.load(audio_path, sr=None)

    """for testing only"""
    # # print the audio data and sample rate to understand what we have
    # print("audio data:", audio[:10]) #print the first 10 samples to see what it looks like
    # print("sample rate:", sample_rate) 

    """extract features"""
    # Y is the audio data loaded earlier
    #sr is sample rate of audio 
    #n_mfcc=13 is the standard number of mfcc coefficients to extract
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)

    #gives the dimentions of the mfcc array
    #1st dimention represents number of mfcc coefficients
    #2nd dimention represents the number of time frames
    print("MFCCs shape:", mfccs.shape)


    # calculates the average mfcc value across the time frames (axis=1). This gives a vector which summarizes the whole audio file 
    mfccs_mean = mfccs.mean(axis=1)

    print("MFCCs mean values:", mfccs_mean.shape)
    print("MFCCs mean values:", mfccs_mean)

    # Save the MFCCs mean array to file
    np.save('mfccs_mean.npy', mfccs_mean)
    print("MFCCs mean features saved to 'mfccs_mean.npy'")

    # Load the MFCCs mean array from the file
    mfccs_mean_loaded = np.load('mfccs_mean.npy')
    print("Loaded MFCCs mean features:", mfccs_mean_loaded)

    """Data Organization"""

    PranavVoicePath = f'MachineLearning/data/PranavVoice/Pranav_mfccs_{sample_number}.npy'
    AriVoicePath = f'MachineLearning/data/AriVoice/Ari_mfccs_{sample_number}.npy'

    who = input("Is this Pranav or Ari?")

    if (who == "pranav" or who == "Pranav"):
        np.save(os.path.join(PranavVoicePath), mfccs_mean)
    
    elif (who == "ari" or who == "Ari"): 
        np.save(os.path.join(AriVoicePath), mfccs_mean)

def load_data():

    """Loading data and preparing for training"""

    pranav_path = 'MachineLearning/data/PranavVoice/'
    ari_path = 'MachineLearning/data/AriVoice/'

    # Lists to hold the data and labels
    x = []  # This will hold the MFCC features
    y = []  # This will hold the corresponding labels (0 for Pranav, 1 for Ari)

    for filename in os.listdir(pranav_path):
        if filename.endswith('.npy'): 
            mfccs = np.load(os.path.join(pranav_path, filename))
            x.append(mfccs)
            y.append(0) # label for Pranav

    for filename in os.listdir(ari_path): 
        if filename.endswith('.npy'):
            mfccs = np.load(os.path.join(ari_path, filename))
            x.append(mfccs)
            y.append(1) # label for Ari

    return np.array(x), np.array(y)

def train_and_evaluate_model(x, y): 



    """use if making from scratch doesnt work"""
    x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)


    print(f"Loaded {len(x)} samples with labels: {y}") #This prints the total number of samples loaded and their corresponding labels
    print(f"Training samples: {len(x_train)}") #This prints the number of samples in the training set
    print(f"Testing samples: {len(x_test)}") #This prints the number of samples in the testing set

    #initialize the svm model
    model = SVC(kernel='linear', random_state=42) # initialize svm model with linear kernel good for simple clarification tasks 
    # random_state=42 ensures the ability to reproduce results

    #train the model on training data
    model.fit(x_train, y_train) #trains svm model using training data xtrain for features and ytrain for the labels

    print("Model training completed.") 

    #Make predictions on the testing data
    y_prediction = model.predict(x_test) #uses the trained model to predict labels for testing data

    #evaluate the accuracy of the model 
    accuracy = accuracy_score(y_test, y_prediction) #compares predicted labels with actual labels and calculates accuracy of the model 

    print(f"Model accuracy: {accuracy * 100:.2f}%")

def main(): 
    # step 1: record and label 20 samples 
    for i in range (20):
        record_and_save_audio(i+1)
    
    # step 2: Load data and prepare for training 
    x, y = load_data()

    # step 3: train and evaluate the model 
    train_and_evaluate_model(x, y)

if __name__ == "__main__": 
    main()