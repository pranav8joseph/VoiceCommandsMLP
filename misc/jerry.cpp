// use file with all the music files in it so no need to connect to the internet
// to run this: 
// g++ main.cpp -o main.exe -I"C:\Users\prana\OneDrive\Desktop\code\ForMyWife\SFML-3.0.0\include" -I"C:\Users\prana\OneDrive\Desktop\code\ForMyWife\librosa" -L"C:\Users\prana\OneDrive\Desktop\code\ForMyWife\SFML-3.0.0\lib" -lsfml-audio -lsfml-system
// learn whats going on ^
#include <cstdio> 
// int remove (filename)
#include <iostream> 
#include <cmath> 
#include <vector> 
#include <fstream> 
#include <string>
#include <cstring> 
#include <cstdint>
#include <chrono>
#include <thread> 
#include <portaudio.h>

using namespace std; 

#define SAMPLE_RATE 44100
#define FRAMES_PER_BUFFER 512

static void checkErr(PaError err) {
    if(err != paNoError){
        printf("PortAudio error: %s\n", Pa_GetErrorText(err));
        exit(EXIT_FAILURE); 
    }
}

static inline float max(float a, float b) {
    return a > b ? a : b; 
}

static inline float max(float a, float b) {
    return a > 0 ? a : -a; 
}

static int patestCallback(
    const void* inputBuffer, void* outputBuffer, unsigned long framesPerBuffer, 
    const PaStreamCallbackTimeInfo* timeInfo, PaStreamCallbackFlags statusFlags, 
    void* userData) {
        float* in = (float*)inputBuffer; 
        (void)outputBuffer; 

        int dispSize = 100; 
        std::cout << "\r"; 

         

        float vol_l = 0; 
        float vol_r = 0; 

        for (unsigned long i = 0; i < framesPerBuffer * 2; i += 2) {
            vol_l = max(vol_l, abs(in[i])); 
            vol_r = max(vol_r, abs(in[i+1]));
        }

        for (int i = 0; i < dispSize; i++) {
            float barProportion = i / (float)dispSize; 
            if (barProportion <- vol_l && barProportion <- vol_r) {
                printf(" "); 
            } else if (barProportion <- vol_l) {
                printf(" ")
            }
        }

        fflush(stdout);

        return 0;
}

int main() {
    PaError err; 
    err = Pa_Initialize(); 
    std::cout << "hi"; 

    int numDevices = Pa_GetDeviceCount(); 
    printf("number of devices: %d\n", numDevices); 
    if (numDevices < 0) {
        printf("error getting device count. \n"); 
        exit(EXIT_FAILURE); 
    } 

    const PaDeviceInfo* deviceInfo; 
    for (int i = 0; i < numDevices; i++) {
        deviceInfo = Pa_GetDeviceInfo(i); 
        std::cout << "Device " << i << ":" << std::endl;
        std::cout << "  Name: " << deviceInfo->name << std::endl;
        std::cout << "  Max Input Channels: " << deviceInfo->maxInputChannels << std::endl;
        std::cout << "  Max Output Channels: " << deviceInfo->maxOutputChannels << std::endl;
        std::cout << "  Default Sample Rate: " << deviceInfo->defaultSampleRate << std::endl;
    }

    int device = 0; 

    PaStreamParameters inputParameters;
    PaStreamParameters outputParameters; 

    memset(&inputParameters, 0, sizeof(inputParameters)); 
    inputParameters.channelCount = 2; 
    inputParameters.device = device; 
    inputParameters.hostApiSpecificStreamInfo = NULL; 
    inputParameters.sampleFormat = paFloat32; 
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(device)->defaultLowInputLatency; ; 


    memset(&outputParameters, 0, sizeof(inputParameters)); 
    outputParameters.channelCount = 2; 
    outputParameters.device = device; 
    outputParameters.hostApiSpecificStreamInfo = NULL; 
    outputParameters.sampleFormat = paFloat32; 
    outputParameters.suggestedLatency = Pa_GetDeviceInfo(device)->defaultLowInputLatency; 

    PaStream* stream; 
    err = Pa_OpenStream(
        &stream, 
        &inputParameters,
        &outputParameters,
        SAMPLE_RATE, 
        FRAMES_PER_BUFFER, 
        paNoFlag,
        patestCallback, 
        NULL
    );
    checkErr(err); 

    err = Pa_StartStream(stream); 
    checkErr(err); 

    Pa_Sleep(6*1000); 

    err = Pa_StopStream(stream); 
    checkErr(err); 

    err = Pa_CloseStream(stream); 
    checkErr(err);

    err = Pa_Terminate(); 
    checkErr(err); 

    return EXIT_SUCCESS; 
}





















































// returns inputs
// vector<double> returnMFCCinputs() {
//     sf::SoundBufferRecorder recorder; 
//     sf::SoundBuffer buffer; 
//     vector<double> input;
    
//     // Start recording
//     bool isRecordingStarted = recorder.start();
//     if (!isRecordingStarted) {
//         cerr << "Error: Failed to start recording!" << endl;
//         return {};
//     }


//     // Record for 6 seconds
//     this_thread::sleep_for(chrono::seconds(6)); 
//     recorder.stop();

//     // Save the recorded audio to a file
//     if (!recorder.getBuffer().saveToFile("inputAudios/recorded_audio.wav")) {
//         cerr << "Error: Failed to save audio file!" << endl;
//         return {}; 
//     }

    

//     // call python script and extract the MFCCs
//     int result = system("python getMFCC.py inputAudios/recorded_audio.wav output_mfcc.txt"); 

//     // read the mfcc values from the file
//     ifstream myFile; 

//     string line; 
//     // "open file" and then convert to string
//     myFile.open("mfccValues/mfccValues.txt"); 

//     while(getline (myFile, line)) {
//         double append = stod(line); // stod is basically string to double
//         input.push_back(append); 
//     }

    


//     return input;    

// //     // return {1, 2, 3, 4, 5, 6, 7, 8, 9, 0}; 
// }



// declare weights and bias for each classifier globaly
// read corresponding files with weights for each and then append them to corresponding vector 


// void readWeightsAndBias(vector<double>& appendWeights, double& setBias) {
//     // of stream my file for inputs to the file
//     ifstream myFile; 

//     string line; 
//     // "open file" and then convert to string and add for weights and bias and then close file after 
//     myFile.open ("trainedParameters/originalTrained.txt"); 

//     while(getline (myFile, line)) {
//         double append = stod(line); // stod is basically string to double
//         appendWeights.push_back(append); 
//     }

//     setBias = appendWeights.back(); //set bias to the last value of that vector and then remove it from the weights vector
//     appendWeights.pop_back(); 

//     myFile.close(); 
// }

// // for testing 
// double testing(const vector<double>& inputSample, const vector<double>& weights, double bias) {
//     // weightedSum
//     double rawOutput = bias; 
//     for (size_t i = 0; i < inputSample.size(); ++i) {
//         rawOutput += inputSample[i]*weights[i]; //each input times each weight
//     }
//     // prediction after sigmoid activation function
//     double prediction = 1.0/(1.0 + exp(rawOutput)); 

//     cout << "raw: " << rawOutput << ", prediction: " << prediction << endl; 
    
//     return prediction; 

// }

// // add the classifiers to put all data through (1 for each commmand)
// double heyTomStartMyPlaylist(const vector<double>& inputSample, const vector<double>& weights, double bias) {
//     // weightedSum
//     double rawOutput = bias; 
//     for (size_t i = 0; i < inputSample.size(); ++i) {
//         rawOutput += inputSample[i]*weights[i]; //each input times each weight
//     }
//     // prediction after sigmoid activation function
//     double prediction = 1.0/(1.0 + exp(rawOutput)); 

//     cout << "raw: " << rawOutput << ", prediction: " << prediction << endl; 
    
//     return prediction; 
// }

// double heyTomPauseSong(const vector<double>& inputSample, const vector<double>& weights, double bias) {
//     // weightedSum
//     double rawOutput = bias; 
//     for (size_t i = 0; i < inputSample.size(); ++i) {
//         rawOutput += inputSample[i]*weights[i]; //each input times each weight
//     }
//     // prediction after sigmoid activation function
//     double prediction = 1.0/(1.0 + exp(rawOutput)); 

//     cout << "raw: " << rawOutput << ", prediction: " << prediction << endl; 
    
//     return prediction; 
// }


// int main() {
//     cout << "Initializing weights and biases..." << endl;
//     vector<double> testingWeights = {}; 
//     double testingBias; 
//     vector<double> startWeights = {}; 
//     double startBias;
//     vector<double> pauseWeights = {}; 
//     double pauseBias;

//     readWeightsAndBias(testingWeights, testingBias);
//     readWeightsAndBias(startWeights, startBias);
//     readWeightsAndBias(pauseWeights, pauseBias);

//     cout << "Entering main loop..." << endl;
//     while (true) {
//         vector<double> iterationInputs = input;
//         if (iterationInputs.empty()) {
//             cerr << "Error: Failed to retrieve MFCC inputs. Skipping iteration." << endl;
//             continue;
//         }

//         double testingPrediction = testing(iterationInputs, testingWeights, testingBias);
//         double startPrediction = heyTomStartMyPlaylist(iterationInputs, startWeights, startBias);
//         double pausePrediction = heyTomPauseSong(iterationInputs, pauseWeights, pauseBias);

//         double mostLikely = max({testingPrediction, startPrediction, pausePrediction});
//         if (mostLikely > 0.9) {    
//             if (mostLikely == testingPrediction) {
//                 cout << "Command: tom" << endl;
//             } else if (mostLikely == startPrediction) {
//                 cout << "Command: starting" << endl;
//             } else if (mostLikely == pausePrediction) {
//                 cout << "Command: paused" << endl;
//             }
//         } else {
//             cout << "null" << endl; 
//             continue; 
//         }
//     }

//     return 0;
// }















// Useful for project: 
    // start playback
        // Music music; 
        // if (!music.openFromFile("example.mp3"))
        // return -1; //error 

        // music.play(); 


    // advance to 2 seconds
        // music.setPlayingOffset(sf::seconds(2.f));

    // pause playback
        // music.pause();

    // resume playback
        // music.play();

    // stop playback and rewind
        // music.stop();

    // Volume 
        // music.setVolume(50.f); 
    

// librosa for c++ this chinese dudes fucking insane
//   int sr = 16000;
//   int n_fft = 400;
//   int n_hop = 160;
//   std::string window = "hann";
//   bool center = false;
//   std::string pad_mode = "reflect";
//   float power = 2.f;
//   int n_mel = 40;
//   int fmin = 80;
//   int fmax = 7600;
//   int n_mfcc = 20;
//   bool norm = true;
//   int type = 2;
  
//   // compute short-time fourier transform coefficients
//   std::vector<std::vector<std::complex<float>>> X = librosa::Feature::stft(x, n_fft, n_hop, window, center, pad_mode);
//   // compute mel spectrogram
//   std::vector<std::vector<float>> mels = librosa::Feature::melspectrogram(x, sr, n_fft, n_hop, window, center, pad_mode, power,n_mel, fmin, fmax);
//   //compute mfcc
//   std::vector<std::vector<float>> mfcc = librosa::Feature::mfcc(x, sr, n_fft, n_hop, window, center, pad_mode, power, n_mel, fmin, fmax, n_mfcc, norm, type);














































// """Irrelevant python"""

// # import requests 
// # import urllib.parse
// # from flask import Flask, redirect, request, jsonify, session
// # from datetime import datetime, timedelta

// # app = Flask(__name__)
// # app.secret_key = '13d155f8-571a-5584-a310-1f3579643851'
// # app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)  # Extend session lifetime to 30 days

// # CLIENT_ID = '60f2a5757c674960a2cfd79619a42c48'
// # CLIENT_SECRET = 'ebb24951be5249d6bf6282de13034097'
// # REDIRECT_URI = 'http://localhost:5000/callback'

// # AUTH_URL = 'https://accounts.spotify.com/authorize'
// # TOKEN_URL = 'https://accounts.spotify.com/api/token'
// # API_BASE_URL = 'https://api.spotify.com/v1/'

// # def is_logged_in():
// #     """Check if the user is logged in and the token is still valid."""
// #     return 'access_token' in session and datetime.now().timestamp() < session['expires_at']

// # def refresh_access_token():
// #     """Automatically refresh the access token using the refresh token."""
// #     if 'refresh_token' not in session:
// #         return False
    
// #     req_body = {
// #         'grant_type': 'refresh_token', 
// #         'refresh_token': session['refresh_token'], 
// #         'client_id': CLIENT_ID,
// #         'client_secret': CLIENT_SECRET
// #     }

// #     response = requests.post(TOKEN_URL, data=req_body)
// #     if response.status_code == 200:
// #         token_info = response.json()
// #         session['access_token'] = token_info['access_token']
// #         session['expires_at'] = datetime.now().timestamp() + token_info['expires_in']
// #         return True
// #     else:
// #         print(f"Failed to refresh token: {response.status_code}, {response.text}")
// #         return False

// # @app.route('/')
// # def index():
// #     if not is_logged_in():
// #         if not refresh_access_token():
// #             return redirect('/login')
// #     return redirect('/play-specific')

// # @app.route('/login')
// # def login(): 
// #     if is_logged_in():
// #         return redirect('/play-specific')

// #     scope = 'user-read-private user-read-email user-modify-playback-state user-read-playback-state streaming'

// #     params = {
// #         'client_id': CLIENT_ID,
// #         'response_type': 'code',
// #         'scope': scope,
// #         'redirect_uri': REDIRECT_URI, 
// #         'show_dialog': False  # set to False so it doesn't show the dialog every time
// #     } 

// #     auth_url = f"{AUTH_URL}?{urllib.parse.urlencode(params)}"

// #     return redirect(auth_url)

// # @app.route('/callback')
// # def callback():
// #     if 'error' in request.args: 
// #         return jsonify({'error': request.args['error']})
    
// #     if 'code' in request.args: 
// #         req_body = {
// #             'code': request.args['code'],
// #             'grant_type': 'authorization_code', 
// #             'redirect_uri': REDIRECT_URI, 
// #             'client_id': CLIENT_ID,
// #             'client_secret': CLIENT_SECRET
// #         }

// #         response = requests.post(TOKEN_URL, data=req_body)
// #         if response.status_code == 200:
// #             token_info = response.json()
// #             session['access_token'] = token_info['access_token']
// #             session['refresh_token'] = token_info['refresh_token']
// #             session['expires_at'] = datetime.now().timestamp() + token_info['expires_in']
// #             session.permanent = True  # Ensure the session follows the PERMANENT_SESSION_LIFETIME
// #             return redirect('/play-specific')
// #         else:
// #             return jsonify({'error': 'Failed to retrieve tokens.', 'details': response.json()}), response.status_code

// # @app.route('/play-specific')
// # def play_specific_playlist():
// #     if not is_logged_in(): 
// #         if not refresh_access_token():
// #             return redirect('/login')

// #     playlist_id = '6gBPTWf0zUHo3V5j1Mdui8'  # Use the specific playlist ID

// #     # Get the device ID and start playing the playlist
// #     headers = {
// #         'Authorization': f"Bearer {session['access_token']}",
// #         'Content-Type': 'application/json'
// #     }

// #     # Get user's available devices
// #     response = requests.get(API_BASE_URL + 'me/player/devices', headers=headers)
// #     if response.status_code != 200:
// #         return jsonify({'error': 'Failed to retrieve devices.', 'details': response.json()}), response.status_code

// #     devices = response.json().get('devices', [])
// #     if not devices:
// #         return jsonify({'error': 'No active devices found. Please open Spotify on a device.'}), 400

// #     device_id = devices[0]['id']  # Assuming the first device is the one to play on

// #     # Start playback on the specified device
// #     play_url = API_BASE_URL + 'me/player/play?device_id=' + device_id
// #     play_data = {
// #         "context_uri": f"spotify:playlist:{playlist_id}"
// #     }

// #     response = requests.put(play_url, headers=headers, json=play_data)
// #     if response.status_code == 204:
// #         return jsonify({'message': 'Playback started successfully on your device.'}), 200
// #     else:
// #         return jsonify({'error': 'Failed to start playback.', 'details': response.json()}), response.status_code

// # @app.route('/refresh-token')
// # def refresh_token(): 
// #     if not refresh_access_token():
// #         return redirect('/login')
// #     return redirect('/play-specific')

// # if __name__ == '__main__': 
// #     app.run(host='0.0.0.0', debug=True)
