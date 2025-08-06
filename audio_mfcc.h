#ifndef AUDIO_MFCC_H
#define AUDIO_MFCC_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include "portaudio.h"
#include <fftw3.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif


// -------------------- Constants --------------------
const double SAMPLE_RATE = 44100.0;            // Standard sample rate
const int CHUNK_MS = 4000;                     // 4000 milliseconds per chunk (2 seconds)
const int FRAME_INTERVAL_MS = 20;              // 20 ms frames
const int NUM_FRAMES = CHUNK_MS / FRAME_INTERVAL_MS;  // 100 frames per chunk
const int FRAME_SIZE = static_cast<int>(SAMPLE_RATE * (FRAME_INTERVAL_MS / 1000.0));  // ~882 samples per frame

// For each frame we compute 13 MFCC coefficients (a common setting),
// but we discard the 0th coefficient (energy), so we use 12 coefficients per frame.
const int NUM_MFCC_TOTAL = 13;
const int NUM_MFCC = NUM_MFCC_TOTAL - 1;       // 12

// For a proper MFCC pipeline we choose a number of Mel filters (commonly 26)
const int NUM_MEL_FILTERS = 26;

// Pre-emphasis coefficient
const double PRE_EMPHASIS = 0.97;

// -------------------- Global Variables --------------------
// We'll record mono (1 channel)
static PaStream* stream = nullptr;

// These will be computed once during initialization
static std::vector<double> hammingWindow; // length = FRAME_SIZE
static std::vector<std::vector<double>> melFilterBank; // dimensions: NUM_MEL_FILTERS x (FRAME_SIZE/2 + 1)

// -------------------- Utility Functions --------------------

// Convert frequency in Hz to Mel scale.
inline double hzToMel(double f) {
    return 2595.0 * std::log10(1.0 + f / 700.0);
}

// Convert Mel scale to frequency in Hz.
inline double melToHz(double m) {
    return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
}

// Create a Hamming window of length N.
inline std::vector<double> createHammingWindow(int N) {
    std::vector<double> window(N);
    for (int n = 0; n < N; n++) {
        window[n] = 0.54 - 0.46 * std::cos((2 * M_PI * n) / (N - 1));
    }
    return window;
}

// Create Mel filter bank matrix.
// The matrix has dimensions: numMelFilters x (NFFT)
// where NFFT = FRAME_SIZE/2 + 1 (number of FFT bins for a real FFT).
// This version covers frequencies from f_min to f_max.
inline std::vector<std::vector<double>> createMelFilterBank(int NFFT, int numMelFilters, double sampleRate, double f_min = 0.0, double f_max = -1.0) {
    if (f_max < 0) {
        f_max = sampleRate / 2.0;
    }
    std::vector<std::vector<double>> filterBank(numMelFilters, std::vector<double>(NFFT, 0.0));
    
    double mel_min = hzToMel(f_min);
    double mel_max = hzToMel(f_max);
    // Equally spaced points in Mel scale
    std::vector<double> melPoints(numMelFilters + 2);
    for (int i = 0; i < numMelFilters + 2; i++) {
        melPoints[i] = mel_min + (mel_max - mel_min) * i / (numMelFilters + 1);
    }
    // Convert Mel points to Hz
    std::vector<double> hzPoints(numMelFilters + 2);
    for (int i = 0; i < numMelFilters + 2; i++) {
        hzPoints[i] = melToHz(melPoints[i]);
    }
    // Map Hz to FFT bin indices (bin = floor((NFFT * freq) / sampleRate))
    std::vector<int> bin(numMelFilters + 2);
    for (int i = 0; i < numMelFilters + 2; i++) {
        bin[i] = static_cast<int>(std::floor((NFFT * hzPoints[i]) / sampleRate));
    }
    // Create triangular filters
    for (int m = 1; m <= numMelFilters; m++) {
        int f_m_minus = bin[m - 1];
        int f_m = bin[m];
        int f_m_plus = bin[m + 1];
        for (int k = f_m_minus; k < f_m; k++) {
            filterBank[m - 1][k] = (k - bin[m - 1]) / static_cast<double>(bin[m] - bin[m - 1]);
        }
        for (int k = f_m; k < f_m_plus; k++) {
            filterBank[m - 1][k] = (bin[m + 1] - k) / static_cast<double>(bin[m + 1] - bin[m]);
        }
    }
    return filterBank;
}

// Compute the Discrete Cosine Transform (DCT-II) of a vector.
// For n = 0,1,...,K-1:
//   c[n] = sum_{m=0}^{M-1} x[m] * cos( pi*(m+0.5)*n / M )
inline std::vector<double> dct(const std::vector<double>& x, int K) {
    int M = x.size();
    std::vector<double> c(K, 0.0);
    for (int n = 0; n < K; n++) {
        double sum = 0.0;
        for (int m = 0; m < M; m++) {
            sum += x[m] * std::cos(M_PI * (m + 0.5) * n / M);
        }
        c[n] = sum;
    }
    return c;
}

// -------------------- Audio & MFCC Initialization --------------------

// Initialize audio recording and precompute parameters for MFCC extraction.
// This function must be called once at the beginning of main.
inline bool initAudioMFCC() {
    srand(static_cast<unsigned int>(time(0)));
    PaError err = Pa_Initialize();
    if (err != paNoError) {
        std::cerr << "PortAudio error: " << Pa_GetErrorText(err) << "\n";
        return false;
    }
    PaStreamParameters inputParameters;
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        std::cerr << "No default input device.\n";
        return false;
    }
    inputParameters.channelCount = 1; // Mono
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(inputParameters.device)->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;
    
    err = Pa_OpenStream(&stream, &inputParameters, nullptr, SAMPLE_RATE,
                          FRAME_SIZE, paClipOff, nullptr, nullptr);
    if (err != paNoError) {
        std::cerr << "PortAudio open stream error: " << Pa_GetErrorText(err) << "\n";
        return false;
    }
    err = Pa_StartStream(stream);
    if (err != paNoError) {
        std::cerr << "PortAudio start stream error: " << Pa_GetErrorText(err) << "\n";
        return false;
    }
    // Precompute Hamming window and Mel filter bank
    hammingWindow = createHammingWindow(FRAME_SIZE);
    int NFFT = FRAME_SIZE / 2 + 1;
    melFilterBank = createMelFilterBank(NFFT, NUM_MEL_FILTERS, SAMPLE_RATE, 0.0, SAMPLE_RATE/2.0);
    return true;
}

// Clean up audio recording.
inline void closeAudioMFCC() {
    if (stream) {
        Pa_StopStream(stream);
        Pa_CloseStream(stream);
        Pa_Terminate();
        stream = nullptr;
    }
}

// -------------------- Proper MFCC Extraction --------------------

// Compute proper MFCCs for a single frame (of length FRAME_SIZE).
// This function applies pre‑emphasis, a Hamming window, computes the FFT,
// obtains the power spectrum, applies the Mel filter bank, takes the logarithm,
// and then computes the DCT (Type II) to obtain NUM_MFCC_TOTAL coefficients.
inline std::vector<double> computeMFCCFromFrame(const std::vector<float>& frameInput) {
    int N = FRAME_SIZE;
    // Apply pre-emphasis
    std::vector<double> frame(N, 0.0);
    frame[0] = frameInput[0];
    for (int i = 1; i < N; i++) {
        frame[i] = frameInput[i] - PRE_EMPHASIS * frameInput[i - 1];
    }
    // Apply Hamming window
    for (int i = 0; i < N; i++) {
        frame[i] *= hammingWindow[i];
    }
    
    // FFT using FFTW (real-to-complex)
    int NFFT = N;
    int numBins = NFFT / 2 + 1;
    std::vector<double> powerSpec(numBins, 0.0);
    
    float* fftIn = (float*) fftwf_malloc(sizeof(float) * NFFT);
    fftwf_complex* fftOut = (fftwf_complex*) fftwf_malloc(sizeof(fftwf_complex) * numBins);
    for (int i = 0; i < NFFT; i++) {
        fftIn[i] = static_cast<float>(frame[i]);
    }
    fftwf_plan plan = fftwf_plan_dft_r2c_1d(NFFT, fftIn, fftOut, FFTW_ESTIMATE);
    fftwf_execute(plan);
    for (int i = 0; i < numBins; i++) {
        double real = fftOut[i][0];
        double imag = fftOut[i][1];
        powerSpec[i] = real * real + imag * imag;
    }
    fftwf_destroy_plan(plan);
    fftwf_free(fftIn);
    fftwf_free(fftOut);
    
    // Apply Mel filter bank to the power spectrum.
    std::vector<double> melEnergies(NUM_MEL_FILTERS, 0.0);
    for (int m = 0; m < NUM_MEL_FILTERS; m++) {
        double sum = 0.0;
        for (int k = 0; k < numBins; k++) {
            sum += melFilterBank[m][k] * powerSpec[k];
        }
        melEnergies[m] = sum;
    }
    
    // Take logarithm of mel energies.
    for (int m = 0; m < NUM_MEL_FILTERS; m++) {
        melEnergies[m] = std::log(melEnergies[m] + 1e-10);
    }
    
    // Compute DCT-II of the log mel energies to obtain MFCCs.
    std::vector<double> mfcc = dct(melEnergies, NUM_MFCC_TOTAL);
    
    return mfcc;
}

// -------------------- recordMFCC --------------------
// Records a 2-second chunk of audio, splits it into 20-ms frames,
// computes proper MFCCs for each frame using computeMFCCFromFrame(),
// discards the 0th coefficient from each frame,
// and concatenates the remaining 12 coefficients into one flat vector.
// The returned vector has size NUM_FRAMES * NUM_MFCC.
inline std::vector<double> recordMFCC() {
    // Buffer for one frame
    std::vector<float> frame(FRAME_SIZE);
    // Container for all frames (NUM_FRAMES frames)
    std::vector<std::vector<float>> frames(NUM_FRAMES, std::vector<float>(FRAME_SIZE));
    
    // Read NUM_FRAMES frames from the stream
    for (int i = 0; i < NUM_FRAMES; i++) {
        PaError err = Pa_ReadStream(stream, frame.data(), FRAME_SIZE);
        if (err != paNoError) {
            std::cerr << "PortAudio read error: " << Pa_GetErrorText(err) << "\n";
            break;
        }
        frames[i] = frame;
    }
    
    // Create a flat vector to hold all MFCC values.
    // For each frame, we will discard the first coefficient.
    std::vector<double> flatMFCC;
    flatMFCC.reserve(NUM_FRAMES * NUM_MFCC);
    
    for (int i = 0; i < NUM_FRAMES; i++) {
        std::vector<double> mfccFrame = computeMFCCFromFrame(frames[i]);
        // Discard the 0th coefficient and append the remaining 12
        if (mfccFrame.size() >= NUM_MFCC_TOTAL) {
            for (int j = 1; j < NUM_MFCC_TOTAL; j++) {
                flatMFCC.push_back(mfccFrame[j]);
            }
        }
    }
    return flatMFCC;
}

#endif // AUDIO_MFCC_H
