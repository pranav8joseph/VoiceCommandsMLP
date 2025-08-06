// this will be for multi classification of the inputs. 

#include <iostream> 
#include <cmath> 
#include <vector> 
#include <cstdlib> 
#include <string> 
#include <algorithm> 
// use stochastic gradient descent 

// Leaky rectified linear unit activation or Leaky RELU activation function 
double hiddenRELuActivation(double x, double a) {
    if (x > 0) {
        return x; 
    } else {
        return a*x; 
    }
}
// derivatives for the two cases
double derivativeRELuActivation(double x, double a) {
    if (x > 0) {
        return 1.0; 
    } else {
        return a; 
    }
}

std::vector<double> outputSoftmaxActivation (const std::vector<double>& z) {
    std::vector<double> expVals(z.size());
    double maxZ = *std::max_element(z.begin(), z.end());  // Normalize large values
    double sumExp = 0.0;

    for (size_t i = 0; i < z.size(); ++i) {
        expVals[i] = std::exp(z[i] - maxZ);  // Prevent overflow
        sumExp += expVals[i];
    }

    for (size_t i = 0; i < z.size(); ++i) {
        expVals[i] /= sumExp;
    }
    return expVals;
}


// n in would be 12 for each mfcc value
// // using he and then xavier initialization we can ensure the varience of activations stays the same and prevent 
// // values from vanishing or exploding as well as he helping with preventing dead neurons 
double heInitialization(int n_in) {
    return ((double)rand() / RAND_MAX) * sqrt(1.8 / n_in);
}

// n in for each mfcc value so n in would be 16 for each neuron in hidden layer and n out would be 8 for each output neuron
// xavier initialization with values in the range of -(sqrt(6))/sqrt(n_in+n_out), sqrt(6)/sqrt(n_in+n_out)
double xavierInitialization(int n_in, int n_out) {
    double limit = sqrt(6.0 / (n_in + n_out));
    return ((double)rand() / RAND_MAX) * 2 * limit - limit;
}

double dotProduct(const std::vector<double>& sample, const std::vector<double>& weights, double bias) {
    double weightedSum = bias; 
    for (size_t i = 0; i < sample.size(); ++i) {
        weightedSum += sample[i] * weights[i]; 
    }
    return weightedSum; 
}

double categoricalCrossEntropyLoss(const std::vector<int>& targets, const std::vector<double>& predictions) {
    double categoricalLoss = 0.0;
    for (int y = 0; y < targets.size(); ++y) {
        double safePrediction = std::max(1e-15, std::min(1.0-(1e-15), predictions[y]));
        categoricalLoss += targets[y] * log(safePrediction); 
    }
    return -categoricalLoss; 
}

int main () { 
    srand(time(0)); //so that random numbers are random every time
    double alpha = 0.1; 
    std::vector<std::vector<double>> trainingInputs = {
        {},  // "startPlaylist"
        {},  // "pause"
        {},//start playlist
        {}, //start playlist
        {},  // "skip"
        {},  // "back"
        {}, //start playlist after a couple seconds
        {},  // "shuffle"
        {},  // "turnOnImages"
        {},  // "picturesOff"
        {},  // "deepSeek"
        {},  // "startPlaylist"
        {}   // "pause"
    };

    std::vector<std::vector<int>> targets = {
        {},  // "startPlaylist"
        {},  // "pause"
        {},  //start playlist
        {}, //start playlist
        {},  // "skip"
        {},  // "back"
        {}, //start playlist after a couple seconds
        {},  // "shuffle"
        {},  // "turnOnImages"
        {},  // "picturesOff"
        {},  // "deepSeek"
        {},  // "startPlaylist"
        {}   // "pause"
    };


    std::vector<std::string> commands = {"startPlaylist", "pause", "skip", "back", "shuffle", "turnOnImages", "picturesOff", "deepSeek"};

    // initialize weights and biases 

    // Hidden layer weights: 16 neurons, each with 12 inputs
    std::vector<std::vector<double>> hiddenWeights(16, std::vector<double>(12));
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 12; ++j) {
            hiddenWeights[i][j] = heInitialization(12);
        }
    }

    // Output layer weights: 8 neurons, each with 16 inputs
    std::vector<std::vector<double>> outputWeights(8, std::vector<double>(16));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 16; ++j) {
            outputWeights[i][j] = xavierInitialization(16, 8);
        }
    }

    // Bias for 16 hidden neurons
    std::vector<double> hiddenBiases(16);
    for (int i = 0; i < 16; ++i) {
        hiddenBiases[i] = ((double)rand() / RAND_MAX) * 0.1; // Small nonzero bias
    }

    // Bias for 8 output neurons
    std::vector<double> outputBiases(8, 0.0); // Fair outcome probabilities
    double learningRate = 0.1; 

    // double epochs = 21520.07; 
    int epochs = 21507 + 1; 

    double prevTotalLoss = 215.07; 

    for (size_t epoch = 1; epoch < epochs; ++epoch) {
        double totalLoss = 0.0; 
        for (int i = 0; i < trainingInputs.size(); ++i) {
            // going into hidden layer calculations
            // forward pass start
            std::vector<double> hiddenValues(16); 
            for (size_t j = 0; j < 16; ++j) {
                hiddenValues[j] = hiddenRELuActivation(dotProduct(trainingInputs[i], hiddenWeights[j], hiddenBiases[j]), alpha); 
            }
            // exiting hidden layer calculations
            std::vector<double> z(8); 
            for (size_t j = 0; j < 8; ++j) {
                z[j] = dotProduct(hiddenValues, outputWeights[j], outputBiases[j]); // since its softmax apply activation afterwards since we work with the whole vector
            }
            
            // output layer activation function
            std::vector<double> outputProbabilities = outputSoftmaxActivation(z); 
            // forward pass done

            // backwards pass 
            // calculate loss 
            double sampleLoss = categoricalCrossEntropyLoss(targets[i], outputProbabilities); 
            totalLoss += sampleLoss; 

            // stochastic gradient descent for output layer
            for (int t = 0; t < outputWeights.size(); ++t) {
                for (int j = 0; j < outputWeights[t].size(); ++j) {
                    outputWeights[t][j] -= learningRate * ((outputProbabilities[t] - targets[i][t]) * hiddenValues[j]); //chain rule
                }
            }

            for (int t = 0; t < outputBiases.size(); ++t) {
                outputBiases[t] -= learningRate * (outputProbabilities[t] - targets[i][t]); //chain rule
                // alpha -= learningRate * (outputProbabilities[t] - targets[i][t]); 
            }

            // stochastic gradient descent for hidden layer 
            std::vector<double> hiddenErrors(16, 0.0); 
            for (int t = 0; t < 16; ++t) {
                for (int j = 0; j < 8; ++j) {
                    hiddenErrors[t] += (outputProbabilities[j] - targets[i][j]) * outputWeights[j][t]; 
                }
            }
            for (int t = 0; t < 16; ++t) {
                for (int j = 0; j < 12; ++j) {
                    hiddenWeights[t][j] -= learningRate * hiddenErrors[t] * derivativeRELuActivation(hiddenValues[t], alpha) * trainingInputs[i][j];  //chain rule
                }
            }
            //


            for (int t = 0; t < hiddenBiases.size(); ++t) {
                hiddenBiases[t] -= learningRate * hiddenErrors[t] * derivativeRELuActivation(hiddenValues[t], alpha); 
                // alpha -= learningRate * (outputProbabilities[t] - targets[i][t]); 
            }
        
            // std::cout << "alpha: " << alpha << std::endl; 
            // std::cout << "output parameters updated: " << std::endl;
            // for (int g = 0; g < outputWeights.size(); ++g) {
            //     std::cout << "output Weights " << g+1 << ": " << std::endl; 
            //     for (int h = 0; h < outputWeights[g].size(); ++h) {
            //         std::cout << outputWeights[g][h] << std::endl; 
            //     }
            //     std::cout << "output bias " << g+1 << ": " << outputBiases[g] << std::endl; 
            // }
        }
        // std::cout << std::endl << "total loss for epoch " << epoch << " is: " << totalLoss << std::endl; 
        
        if (fabs(totalLoss - prevTotalLoss) < 1e-3) {
            std::cout << "Early stopping triggered at epoch: " << epoch << std::endl;  
            for (int g = 0; g < outputWeights.size(); ++g) {
                std::cout << "output Weights " << g+1 << ": " << std::endl; 
                for (int h = 0; h < outputWeights[g].size(); ++h) {
                    std::cout << outputWeights[g][h] << std::endl; 
                }
                std::cout << "output bias " << g+1 << ": " << outputBiases[g] << std::endl; 
            }
            break; 
        }
        
        prevTotalLoss = totalLoss; // update previous loss for the next epoch
    }



    // testing inputs 
    std::vector<std::vector<double>> testingInputs = {
        {0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3},  // Expected: "skip"
        {-0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6},  // Expected: "shuffle"
        {0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5}    // Expected: "deepSeek"
    };

    for (int i = 0; i < testingInputs.size(); i++) {
    // forwards pass for new inputs 
    // going into hidden layer calculations
    // forward pass start
        std::vector<double> hiddenValues(16); 
        for (size_t j = 0; j < 16; ++j) {
            hiddenValues[j] = hiddenRELuActivation(dotProduct(testingInputs[i], hiddenWeights[j], hiddenBiases[j]), alpha); 
        }
        // exiting hidden layer calculations
        std::vector<double> z(8); 
        for (size_t j = 0; j < 8; ++j) {
            z[j] = dotProduct(hiddenValues, outputWeights[j], outputBiases[j]); // since its softmax apply activation afterwards since we work with the whole vector
        }
        
        // output layer activation function
        std::vector<double> outputProbabilities = outputSoftmaxActivation(z); 
        // forward pass done
        std::cout << i << " trial probs: "; 
        for (int t = 0; t < outputProbabilities.size(); t++) {
            std::cout << outputProbabilities[t] << ", "; 
        }
        std::cout << std::endl; 

        int maxIndex = 0; 
        double max = outputProbabilities[0]; 

        for (int t = 0; t < outputProbabilities.size(); t++) {
            if (max < outputProbabilities[t]) {
                max = outputProbabilities[t];
                maxIndex = t; 
            }
        }

        if (max > 0.65) {
            std::cout << max << " probability that it is " << commands[maxIndex] << std::endl;  
        } else {std::cout << std::endl << " its none " << std::endl;}
    }
}