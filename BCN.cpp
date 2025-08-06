#include <iostream>
#include <vector>
#include <cmath> 
#include <fstream> 
#include <string> 
#include "audio_mfcc2.h" 
#include <chrono> 
#include <thread> 
#include "portaudio.h" 
// binary classifier 
// beans

using namespace std;

void saveWeightsAndBias(const vector<double>& trainedWeights, double bias) {
    // of stream my file for inputs to the file
    ofstream myFile; 

    // "open file" and then convert to string and add for weights and bias and then close file after 
    myFile.open ("binaryTrainedParameters/originalTrained.txt"); 

    // when opening file remove all previous data before replacing with new data 
    myFile.clear();

    for (int i = 0; i < trainedWeights.size(); ++i) {
        myFile << trainedWeights[i] << endl; 
    }
    myFile << bias; 
    
    myFile.close(); 
}

void saveMFCCs(const vector<std::vector<double>>& mfccs) {
    // of stream my file for inputs to the file
    ofstream myFile; 

    // "open file" and then convert to string and add for weights and bias and then close file after 
    myFile.open ("hey.txt"); 

    // when opening file remove all previous data before replacing with new data 
    myFile.clear();

    for (int i = 0; i < mfccs.size(); ++i) {
        for (int j = 0; j < mfccs[i].size(); j++) {
            myFile << mfccs[i][j] << endl; 
        }
    }
    myFile.close(); 
}

vector<vector<double>> readMFCCs() {
    ifstream file("hey.txt");
    vector<vector<double>> samples;
    vector<double> sample;
    double value;
    int sampleSize = (1400 / 20) * 12; // 70 frames * 12 coefficients = 840 numbers per sample

    while (file >> value) {
        sample.push_back(value);
        if (sample.size() == sampleSize) {
            samples.push_back(sample);
            sample.clear();
        }
    }
    file.close();
    return samples;
}

double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z)); // formula for sigmoid, exp(-z) is basically e ^ -z 
}

// find amount of error 
double binaryCrossEntropyLoss(double target, double prediction) {
    // make sure predicted stays in a safe range close to but not exactly 1 or 0 because The logarithm function log(x) is undefined for x = 0
    // the min part basically compares 1.0 - 1e-15 and prediction and takes the lower of the two 
    // the max part basically compares 1e-15 and the result of min and takes the higher of the two 
    double safePrediction = max(1e-15, min(1.0-(1e-15), prediction)); // makes sure predictions become within [1e-15, 1.0 - 1e-15]
    return -(target * log(safePrediction) + (1.0 - target) * log(1.0 - safePrediction)); // loss function to calculate error in the prediction
    // lower loss value means better prediction
}

// single layer Classifier, for binary classification this will take the weighted sum and also put it through the sigmoid function
double rawNeuronOutput(const vector<double>& sample, const vector<double>& weights, double bias) { //vector which refrences the inputs vector (added after this part) which will let us not have to copy the whole vector

    double weightedSum = bias; 

    for (size_t i = 0; i < sample.size(); ++i) {
        weightedSum += sample[i] * weights[i];
    }

    return weightedSum; 

}

int main() {
// mfcc values for input
// initialize the mfcc./h program
    if (!initAudioMFCC2()) {
        std::cerr << "Audio MFCC initialization failed.\n";
        return 1;
    }
    vector<vector<double>> trainingInputs; 
    vector<double> targets(trainingInputs.size()); 

    for (int i = 0; i < 50; i++) {
        std::cout << "replace "; 
        std::cin >> targets[i]; 
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); 
        trainingInputs.push_back(recordMFCC2());  
    }
    saveMFCCs(trainingInputs); 
    closeAudioMFCC2(); 

    vector<double> weights(trainingInputs[0].size()/2); 
    for (int x=0; x < trainingInputs[0].size(); x++) {
        weights[x] = ((double)rand() / RAND_MAX) * 0.5; 
    }
    
    vector<vector<double>> testingSamples; 
// refrence values from inputs to edit which we get from refrencing samples from the data set
// normalizes data
// // dont use no need because no huge outliers and will only mess up training
    // for (auto& sample : trainingInputs) { //auto automatically chooses the type of variable for sample
    //     for (double& value : sample) {
    //         value = (value + 100.0) / 200.0; // Normalization with range [-650, 650]
    //     }
    // }

    // for (int i = 0; i < trainingInputs.size(); ++i) {
    //     cout << "norm sample 1: "; 
    //     for (int j = 0; j < weights.size(); ++j) {
    //         cout << trainingInputs[i][j]; 
    //     }
    //     cout << endl; 
    // }


    double bias = 0.5;  
    int epochs = 21507; //times to loop through data set 
    double learningRate = 0.001; //controls the size of weight/bias updates
    
    double prevTotalLoss = 215.2007; 

    for (int epoch = 0; epoch < epochs; ++epoch) {
        // total loss increasing shows getting more accurate and decreasing means its not 
        double totalLoss = 0.0; 
        // takes samples of each vector within the inputs vector. Puts these samples into a forward pass through the binary Classifier
        // calculates the loss for each sample and prints it out. 
        for (size_t i = 0; i < trainingInputs.size(); ++i) {
            // forward pass gives prediction
            double z = rawNeuronOutput(trainingInputs[i], weights, bias);
            cout << "raw neuron output " << i+1 << ": " << z << endl; 
            double prediction = sigmoid(z);
            cout << "prediction " << i+1 << ": " << prediction << endl; 


        // not required
            // loss gives amount of error (goal is to minimize loss)
            // Calculate sample weight penalizing errors on , = 1 more heavily
            // double sampleWeight = 1;
            // favours weights for the correct ,
            // if (,s[i] == 1) {
            //     sampleWeight = 2.0; // Double weight for positive class
            // } else {
            //     sampleWeight = 1.0; // Default weight for negative class
            // }

            // Compute weighted loss
            double loss = binaryCrossEntropyLoss(targets[i], prediction);
            totalLoss += loss; // Add to total loss for the epoch
            
            cout << "Sample " << i + 1 << ", Loss: " << loss << endl;

            // // // // // backwards pass // // // // // update weights and bias using gradient descent
            // gradient to change weights by
            // gradient descent for weights
            for (int j = 0; j < weights.size(); ++j) {
                weights[j] -= (learningRate * ((prediction-targets[i])*trainingInputs[i][j]));
            }
            // gradient to change bias by
            // gradient descent for bias
            bias -= learningRate * (prediction-targets[i]); 
        }

    cout << "Weights after epoch " << epoch << ": ";
    for (const auto& weight : weights) {
        cout << weight << " ";
    }
    cout << "Bias: " << bias << endl;


    cout << "Epoch " << epoch << ", Loss: " << totalLoss / trainingInputs.size() << endl; 


    if (fabs(totalLoss - prevTotalLoss) < 5e-5) {
        
        cout << "Early stopping triggered at epoch: " << epoch << endl;  
        break;
    }
    
    prevTotalLoss = totalLoss; //update previous loss for the next epoch

    }

    cout << "Here are the trained weights: " << endl; 

    for (size_t i = 0; i < weights.size(); ++i) {
        cout << weights[i] << ", "; 
    }

    cout << "Bias: " << bias << endl; 

    double output; 

    // testing  
    for (size_t i = 0; i < testingSamples.size(); ++i) {
        output = sigmoid(rawNeuronOutput(testingSamples[i], weights, bias)); 
        cout << "Testing sample " << i+1 << endl << "The model is " << output*100 << "%" << " certain of the keyword Tom being present." << endl;
    }

    saveWeightsAndBias(weights, bias); 

    return 0; 

}


























// // Step 3: adding the activation function 

// double sigmoid(double z) {
//     return 1.0 / (1.0 + exp(-z)); 
// }

// int main() {
//     vector<double> inputs = {1.0, 2.0, 3.0};
//     vector<double> weights = {0.2, 0.8, -0.5}; 
//     double bias = 2.0; 

//     // initialize the weighted sum as the bias so we just add the weighted sum
//     double weightedSum = bias; 

//     // multiply eahc input by its weight and add to the weighted sum

//     for (size_t i = 0; i < inputs.size(); ++i) {
//         weightedSum += inputs[i] * weights[i]; 
//     }

//     double output = sigmoid(weightedSum); // put weighted sum + bias through the sigmoid activation function

//     cout << "output after activation: " << output; // close to 1 means active, close to zero means less active

    

// }











// step 2: calculate weighted sum 

// int main() {
//     vector<double> inputs = {1.0, 2.0, 3.0};
//     vector<double> weights = {0.2, 0.8, -0.5}; 
//     double bias = 2.0; 

//     // initialize the weighted sum as the bias so we just add the weighted sum
//     double weightedSum = bias; 

//     // multiply eahc input by its weight and add to the weighted sum

//     for (size_t i = 0; i < inputs.size(); ++i) {
//         weightedSum += inputs[i] * weights[i]; 
//     }

//     cout << weightedSum; 

// }









// Step 1: define inputs, weights, and bias 

// int main() {
//     vector<double> inputs = {1.0, 2.0, 3.0};
//     vector<double> weights = {0.2, 0.8, -0.5}; 
//     double bias = 2.0; 

//     // print these weights and biases and inputs
//     cout << "inputs: "; 
//     for (double input : inputs) {
//         cout << input << " "; 
//     }

//     cout << endl; 
    
//     cout << "weights: "; 
//     for (double weight : weights) {
//         cout << weight << " "; 
//     }

//     cout << endl; 

//     cout << "bias: " << bias; 

//     return 0; 

// }



// keep in case 

// {-541.2251, 12.8620, -13.6360, 0.0721, -12.8461, -4.5756, -4.4124, -1.1239, -6.1683, -0.2437, -6.7044, -3.6628, -4.8080}, //tom 1
//         {-551.8480, 8.9885, -17.4887, -3.6224, -14.4695, -6.2980, -9.1536, -3.8256, -8.0782, -3.3743, -8.3678, -4.7498, -5.9499}, //tom 1
//         {-548.2159, 10.5946, -18.9898, -3.5773, -15.1677, -6.6656, -7.2989, -1.7489, -7.6634, -2.7813, -7.0646, -3.8849, -6.5739}, //tom 1
//         {-523.0412, 1.3057, -18.3806, 6.3738, -4.4124, -3.0895, -8.7545, -4.8101, -6.9447, -2.9170, -7.8556, -3.4341, -6.1125}, //Epstein 0
//         {-507.3987, 36.3425, 1.9002, 11.6068, -0.6610, 4.5038, 3.9229, 5.7335, -2.3921, 1.7945, -3.1021, -2.5939, -3.1368}, //tom 1
//         {-550.4601, 2.7177, -26.2794, -2.2460, -11.0830, -6.4278, -11.7559, -8.5115, -11.4864, -4.5450, -9.4370, -4.9151, -6.5299}, //gerald 0
//         {-553.7778, 12.6848, -13.1467, -1.4678, -13.0139, -5.3769, -7.2442, -1.2586, -6.9731, -3.5392, -7.7893, -5.0383, -8.1557}, //tom 1
//         {-519.2673, 15.9414, -19.8736, 4.1577, 0.1556, -0.4280, -10.1403, -5.9727, -5.6616, -1.7451, -9.9255, -5.7161, -4.9991}, // Mary 0
//         {-558.3845, 5.2963, -17.8506, -2.0102, -11.1794, -5.8312, -11.6823, -5.6870, -9.9140, -4.7652, -7.1760, -3.8260, -7.5926}, //Jeff 0
//         {-561.9652, 2.0443, -21.1522, -3.3271, -13.8342, -7.2869, -11.0089, -4.5009, -9.3856, -4.8802, -8.2822, -4.1387, -6.5173}, //joe 0
//         {-540.2629, 15.0415, -11.7143, 0.8530, -10.0381, -4.7669, -8.1918, -2.7637, -6.6962, -3.8117, -8.3875, -5.5111, -7.0948}, //tom 1
//         {-563.2441, 2.8646, -19.4518, -4.1311, -16.4545, -7.7669, -10.1193, -4.5707, -8.8176, -2.9950, -8.5194, -5.3332, -6.6470}, //tom 1
//         {-473.0716, 41.6979, -17.0876, -1.2924, -7.9393, -0.8415, -2.9490, -5.2505, -13.0283, -5.1164, -10.5780, -10.9541, -9.7555}, //tom 1
//         {-552.8709, 6.1615, -22.7004, -3.6773, -13.6685, -4.1137, -8.9927, -5.2348, -9.6309, -2.4752, -8.2046, -5.1498, -6.2307}, //tom 1
//         {-437.0136, 77.6654, -16.7189, -9.5434, -19.0606, -7.5004, -4.7460, -10.0923, -18.2979, -7.7526, -20.5701, -18.0351, -11.8800}, //tom 1
//         {-517.9180, 31.5092, -29.5975, -18.0179, -19.5009, -14.8682, -18.2216, -5.3099, -7.2866, -4.5124, -8.0084, -1.5621, -1.0995}, //gibberish 0
//         {-424.8416, 78.4944, -20.9492, -23.3036, -18.3497, -4.4457, -2.1648, 2.1635, 4.0135, 11.4349, -2.4961, -5.2670, -1.4156}, //tom 1
//         {-464.7215, 66.4981, -15.5247, -9.3998, -11.5615, -8.4162, -18.7402, -2.4817, -4.3565, -3.7630, -9.8615, -2.8621, -0.8361}, //random sentance 0
//         {-549.8458, 5.3961, -30.1485, -11.0025, -16.1772, -7.7926, -14.0172, -3.9093, -7.3933, -1.2502, -5.1882, -1.3795, -4.6936}, //random words 0
//         {-492.8174, 34.9144, -29.1144, -16.5144, -20.7670, -5.1413, -6.9407, -2.4442, -10.9568, -3.8520, -5.6651, 2.0581, 1.0458}, //tom with background 1
//         {-427.6919, 82.7263, -12.9131, -7.2466, -15.1627, -0.6810, 0.5407, 2.6620, -7.1531, 1.3302, -1.7034, -2.9267, -6.7801}, // tom with background 1
//         {-516.6382, 0.7361, -37.6216, -2.2172, -16.0019, -8.5965, -4.4839, -0.5401, -6.3502, 0.6020, -6.4238, -3.3696, -1.8162}, //tom with background 1
//         {-569.1155, -5.7856, -21.4337, -0.9250, -9.8006, -1.7445, -8.0280, -1.7712, -5.3265, -2.4112, -6.7298, -2.5931, -6.4636}, //no speaking 0
//         {-515.7129, 54.4629, -1.8249, 0.7422, -20.1084, -9.0951, -13.9419, -16.5681, -24.6789, -20.0687, -23.9593, -12.1673, -15.3461}, // random sentance 0
//         {-521.8759, 33.2153, -27.0514, -23.5153, -33.5804, -15.4598, -18.1017, -10.6693, -12.6522, -0.5686, -14.1319, -9.1886, -9.8400}, // tom with background 1
//         {-503.8795, 30.2985, -19.9595, -5.2809, -16.4145, -10.4560, -8.8357, -0.1201, -4.8124, 0.4736, -4.5400, -1.9316, -2.1215}, //tom with background 1
//         {-541.0361, 4.4473, -31.7973, -10.6531, -16.0975, -8.5980, -13.0600, -5.6071, -12.0544, -6.9433, -6.0540, -0.9175, -4.7329}, //random sentances 0
//         {-524.0364, 33.7805, -33.7285, -25.3174, -30.4576, -14.5499, -21.1721, -13.0979, -14.8593, -5.7535, -12.0807, -5.4306, -6.4307}, //random sentances 0 