#include <iostream> 
#include <cmath> 
#include <vector> 
#include <fstream> 
#include <string> 
#include <algorithm> 
#include <cstdlib>
#include <ctime> 
#include <chrono> 
#include <thread> 
#include "portaudio.h" 
#include <fftw3.h>
#include "audio_mfcc.h" 
#include "audio_mfcc2.h"

// g++ main.cpp -o main -lportaudio -lfftw3f -lpthread -lwinmm -lole32 -lsetupapi

// global MLP stuff
// // FIX LOGIC IS FUCKING WRONG IM RETARDED AS SHIT 
std::vector<double> z((CHUNK_MS/FRAME_SIZE)*12);
int hiddenSize1 = z.size()/2; 
int hiddenSize2 = hiddenSize1/2; 
std::vector<std::string> commands = {"startPlaylist", "pause", "skip", "back", "shuffle", "shutdown", "next", "previous"};
int softmaxSize = commands.size(); 
std::vector<std::vector<double>> hiddenWeights1(hiddenSize1, std::vector<double>(z.size())); 
std::vector<std::vector<double>> hiddenWeights2(hiddenSize2, std::vector<double>(hiddenSize1)); 
std::vector<std::vector<double>> softmaxWeights(commands.size(), std::vector<double>(hiddenSize2)); 
std::vector<double> hiddenBias1(hiddenSize1); 
std::vector<double> hiddenBias2(hiddenSize2); 
std::vector<double> softmaxBias(commands.size()); 

// global binary stuff 
std::vector<double> zBinary((CHUNK_MS2/FRAME_SIZE2)*12); 
std::vector<double> weightsBinary(hiddenSize1); 
double biasBinary; 


// Declare the functions if not included in the header

void readBinaryWeightsAndBias(std::vector<double>& weights, double& bias) {
    std::ifstream file("binaryTrainedParameters/originalTrained.txt");
    std::vector<double> data;
    double x;
    while (file >> x) {
        data.push_back(x);
    }
    file.close();
    if (!data.empty()) {
        bias = data.back();
        data.pop_back();
        weights = data;
    }
}

void readMlpWeights(std::vector<std::vector<double>>& weights, std::string filename) {
    std::ifstream file(filename);
    std::vector<double> data;
    double x;
    int i = 0; 
    while (file >> x) {
        weights[i].push_back(x);
        if ((i % z.size()) == 0) {

        }
    }
}

void readMlpBias(std::vector<double>& bias, std::string filename) {
    std::ifstream file(filename);
    std::vector<double> data;
    double x;
    while (file >> x) {
        data.push_back(x);
    }
}

// NEURAL NET FUNCTIONS
double ReLU (double x) { 
    double a = 0.5; 
    if (x > 0) { 
        return x; 
    } else {
        return x*a; 
    }
}

std::vector<double> softmax (const std::vector<double>& z) {
    double denominator = 0.0; 
    std::vector<double> numerator (z.size()); 
    double maxz = *std::max_element(z.begin(), z.end()); 

    for (int i=0; i < z.size(); i++) {
        numerator[i] = std::exp((z[i]-maxz)); 
        denominator += numerator[i]; 
    }

    for (int i=0; i < z.size(); i++) { 
        numerator[i] /= denominator; 
    }

    return numerator; 
}

// z w and b are input vector weights and bias respectively 
double weightedSum(const std::vector<double>& z, const std::vector<double>& w, double b) {
    double sum = b; 
    for (int i=0; i < z.size(); i++) {
        sum += z[i] * w[i]; 
    }
    return sum; 
}

// BINARY CLASSIFICATION FUNCTIONS
double sigmoid(double z) {
    return (1.0 / (1.0 + exp(-z))); // formula for sigmoid, exp(-z) is basically e ^ -z 
}


std::vector<double> detectCommands() {
    // testing 
    // paste forward pass from MLP 
    // 1) First hidden layer
    std::vector<double> hiddenOutputs1(hiddenWeights1.size()); 
    for (int y=0; y < hiddenWeights1.size(); y++) {
        hiddenOutputs1[y] = ReLU(weightedSum(z, hiddenWeights1[y], hiddenBias1[y]));
        // std::cout << "hidden outputs 1 " << y << ": " << hiddenOutputs1[y] << std::endl; 
    }
    // std::cout << "hidden 1 calculations done" << std::endl; 


    // 2) Middle layer
    std::vector<double> hiddenOutputs2(hiddenWeights2.size()); 
    for (int y=0; y < hiddenWeights2.size(); y++) {
        hiddenOutputs2[y] = ReLU(weightedSum(hiddenOutputs1, hiddenWeights2[y], hiddenBias2[y]));
        // std::cout << "hidden outputs 2 " << y << ": " << hiddenOutputs2[y] << std::endl; 
    }
    // std::cout << "hidden 2 calculations done" << std::endl; 


    std::vector<double> softmaxOutputs(softmaxWeights.size());
    // std::cout << "raw outputs: " << std::endl; 
    for (int y=0; y < softmaxWeights.size(); y++) {
        softmaxOutputs[y] = weightedSum(hiddenOutputs2, softmaxWeights[y], softmaxBias[y]); 
        // std::cout << softmaxOutputs[y] << std::endl; 
    }

    // std::cout << std::endl << "final preds: " << std::endl; 
    // apply softmax after weighted sum for whole thing since softmax will deal with the whole vector
    return (softmax(softmaxOutputs)); 
    // for (int y=0; y < softmaxOutputs.size(); y++) {
    //     std::cout << softmaxOutputs[y] << std::endl; 
    // }
}

int main() {
    // initialize params 

    // initialize binary params
    readBinaryWeightsAndBias(weightsBinary, biasBinary); 
    // initialize MLP params 
    readMlpWeights(hiddenWeights1, "MLPparams/hidden1Weights.txt");
    readMlpWeights(hiddenWeights2, "MLPparams/hidden2Weights.txt");
    readMlpWeights(softmaxWeights, "MLPparams/softmaxWeights.txt");
    readMlpBias(hiddenBias1, "MLPparams/hidden1Bias.txt"); 
    readMlpBias(hiddenBias2, "MLPparams/hidden2Bias.txt"); 
    readMlpBias(softmaxBias, "MLPparams/hidden1Bias.txt"); 
    
    // initialize the mfcc./h program
    if (!initAudioMFCC()) {
        std::cerr << "Audio MFCC initialization failed.\n";
        return 1; 
    }
    std::cout << "mfcc capture 1 initialized" << std::endl; 
    if (!initAudioMFCC2()) {
        std::cerr << "Audio MFCC initialization failed.\n";
        return 1; 
    }
    std::cout << "mfcc capture 2 initialized" << std::endl; 

    while (true) {
        // std::cout << "ready? "; 
        // std::cin >> thing; 
        zBinary = recordMFCC2();
        double output; 
        // testing  
        output = sigmoid(weightedSum(zBinary, weightsBinary, biasBinary)); 
        std::cout << std::endl << "The model is " << output*100 << "%" << " certain of the keyword hey being present." << std::endl;
        if (output*100 > 90) {
            z = recordMFCC();
            std::vector<double> output = detectCommands(); 

            std::cout << "preds: " << std::endl; 
            for (int pred = 0; pred < output.size(); pred++) {
                std::cout << "pred " << pred << ": " << output[pred] << std::endl; 
        }

            auto maxIndex = std::distance(output.begin(), std::max_element(output.begin(), output.end())); 
            std::cout << commands[maxIndex]; 
            // if statements 
            if (commands[maxIndex] == commands[0]) {



            } else if (commands[maxIndex] == commands[1]) {



            } else if (commands[maxIndex] == commands[2]) {



            } else if (commands[maxIndex] == commands[3]) {



            } else if (commands[maxIndex] == commands[4]) {

                    


            } else if (commands[maxIndex] == commands[5]) {

                    // shutdown 


            } else if (commands[maxIndex] == commands[6]) {

                    // next playlist 


            } else if (commands[maxIndex] == commands[7]) {

                    // previous playlist 


            } 
        }
    }
}