// Hey Tom Start The Playlist 

// to start playing the playlist 

#include <iostream> 
#include <vector> 
#include <cmath> 
#include <fstream> 
#include <string> 

using namespace std; 

void saveWeightsAndBias(const vector<double>& trainedWeights, double bias) {
    // of stream my file for inputs to the file
    ofstream myFile; 

    // "open file" and then convert to string and add for weights and bias and then close file after 
    myFile.open ("trainedParameters/startTrained.txt"); 

    myFile.clear(); 

    for (int i = 0; i < trainedWeights.size(); ++i) {
        myFile << trainedWeights[i] << endl;
    }
    myFile << bias; 
    
    myFile.close(); 
}

double sigmoid(double z) {
    return 1.0/(1.0 + exp(-z)); 
} 

double binaryCrossEntropyLoss(double target, double prediction) {
    double safePrediction = max(1e-15, min(1-(1e-15), prediction)); 
    return -(target*log(prediction) + (1-target)*log(1-prediction)); 
}

// No data copying occurs, making the function faster and more memory-efficient
double rawNeuronOutput(const vector<double>& sample, const vector<double>& weights, double bias) {
    double weightedSum = bias; 
    for (size_t i = 0; i < sample.size(); ++i) {
        weightedSum += sample[i] * weights[i]; 
    }

    return weightedSum; 

}

int main () { 
    vector<vector<double>> trainingInputs = {
        // training values for Hey Tom! start playlist!
        {}, 
        {}, 
        {}, 
        {}, 
        {}

    }; 

    vector<vector<double>> testingSamples = {
        {}, 
        {}
    }; 

    vector<double> weights = {}; 
    vector<int> targets = {}; 
    double bias = 0.5; 
    double learningRate = 0.01; 
    int epochs = 21507; 
    double prevTotalLoss = 215.2007;

    for (size_t epoch = 0; epoch < epochs; ++epoch) {

        double totalLoss = 0.0; 

        for (size_t i = 0; i < trainingInputs.size(); ++i) {
            // forwards pass
            double z = rawNeuronOutput(trainingInputs[i], weights, bias); 
            cout << "raw neuron output " << i+1 << ": " << z << endl; 
            double prediction = sigmoid(z); 
            cout << "prediction " << i+1 << ": " << prediction << endl; 

            // loss 
            double loss = binaryCrossEntropyLoss(targets[i], prediction); 
            totalLoss += loss; 
            cout << "sample " << i+1 << ", " << loss << endl; 

            // backwards pass 
            // weights gradient descent
            for (size_t j = 0; j < weights.size(); ++j) {
                weights[j] -= (learningRate * ((prediction-targets[i])*trainingInputs[i][j]));
            }
            // bias gradient descent
            bias -= learningRate * (prediction - targets[i]); 
        }

        if (fabs(prevTotalLoss-totalLoss) < 5e-5) {
            cout << "Early stopping triggered at epoch: " << epoch << endl;
            break; 
        }

        prevTotalLoss = totalLoss; 

    }

    cout << "Here are your trained weights: " << endl; 

    for (size_t i = 0; i < weights.size(); ++i) {
        cout << weights[i] << ", "; 
    }

    cout << "Bias: " << bias << endl; 


// // only use if needing to test
    // //USE IF TESTING
    // double output; 

    // // testing  
    // for (size_t i = 0; i < testingSamples.size(); ++i) {
    //     output = sigmoid(rawNeuronOutput(testingSamples[i], weights, bias)); 
    //     cout << "Testing sample " << i+1 << endl << "The model is " << output*100 << "%" << " certain of the keyword Tom being present." << endl;
    // }

// save params to file 
saveWeightsAndBias(weights, bias); 




    return 0; 
}