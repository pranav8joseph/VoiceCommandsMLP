// multi layer perceptron 
// note: use fabs when processing inputs | absolute value (float) 
#include <iostream> 
#include <vector> 
#include <cmath> 
#include <algorithm> 
#include <fstream> 
#include <cstdlib> 
#include <ctime> // for time(0) in srand 
#include <chrono> 
#include <thread> 


void saveWeights(const std::vector<std::vector<double>>& weights, std::string filename) {
    // of stream my file for inputs to the file
    std::ofstream myFile; 

    // "open file" and then convert to string and add for weights and bias and then close file after 
    myFile.open (filename); 

    // when opening file remove all previous data before replacing with new data 
    myFile.clear();

    for (int i = 0; i < weights.size(); ++i) {
        for (int j = 0; j < weights[i].size(); j++) {
            if (i != weights.size()-1 && j != weights[i].size()-1) {
                myFile << weights[i][j] << std::endl; 
            } else {
                myFile << weights[i][j]; 
            }
        }
    }
    myFile.close(); 
}

void saveBias(const std::vector<double>& bias, std::string filename) {
    // of stream my file for inputs to the file
    std::ofstream myFile; 

    // "open file" and then convert to string and add for weights and bias and then close file after 
    myFile.open(filename); 

    // when opening file remove all previous data before replacing with new data 
    myFile.clear();

    for (int j = 0; j < bias.size(); j++) {
        if (j != bias.size()-1) {
            myFile << bias[j] << std::endl; 
        } else {
            myFile << bias[j];
        }
    }

    myFile.close(); 
}


double ReLU (double x) { 
    double a = 0.5; 
    if (x > 0) { 
        return x; 
    } else {
        return x*a; 
    }
}


// derivative at x = 0 is undefined because different + and - so we can take the derivative to the right 
// because we dont want too many 0s (might change this decision later) 
double derivativeReLU (double x) {
    double a = 0.5; 
    if (x > 0) {
        return 1.0; 
    } else {
        return a; 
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


// std::vector<std::vector<double>> derivativeMatrixSoftmax (const std::vector<double>& currentPreds, int x, int y) {
//     std::vector<std::vector<double>> jacobian(x);
//     for (int i=0; i < x; i++) {
//         for (int j=0; j < y; j++) {
//             if (x != y) {
//                 jacobian[i][j] = -(currentPreds[x]) * currentPreds[y]; 
//            } else {
//                jacobian[i][j] = currentPreds[x] * (1.0 - currentPreds[y]); 
//            }
//         }
//     }
//     return jacobian; 
// }


// y = target and y_hat = prediction 
double categoricalCrossEntropyLoss (const std::vector<double>& targets, std::vector<double>& preds) {
    double loss = 0.0; 
    for (int i = 0; i < targets.size(); i++) {
        // std::max and min to ensure values cannot be 0 or cannot be 1 which would mess up the loss value
        loss -= targets[i] * (log(std::min(1-(1e-15), std::max(1e-15, preds[i])))); 
    }
    return loss; 
}

// z w and b are input vector weights and bias respectively 
double weightedSum(const std::vector<double>& z, const std::vector<double>& w, double b) {
    double sum = b; 
    for (int i=0; i < z.size(); i++) {
        sum += z[i] * w[i]; 
    }
    return sum; 
}


// // // // // // // // // // // // //
// Forgot how this works dont touch it


// n_in would be 12 for each mfcc value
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


// Forgot how this works dont touch it 
// // // // // // // // // // // // //



int main() {
    std::cout << "test training until epoch 21507" << std::endl; 
    srand(time(0));
    //so that random numbers are random every time
    
    // initialize weights and bias
    // name relu weights for easy association
    // he initialization for hidden layer and xavier for output layer

    // now initialize inputs 
    std::vector<std::vector<double>> z = {
        {0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3, 0.4, -0.7, 0.2, 0.9, -0.5, 0.6, -0.1, 0.8, -0.3, 0.7, -0.6, 0.3},  // Expected: "skip"
        {-0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6, -0.2, 0.9, -0.4, 0.6, -0.3, 0.8, 0.1, -0.7, 0.5, -0.1, 0.2, -0.6},  // Expected: "shuffle"
        {0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5, 0.7, -0.5, 0.3, -0.8, 0.9, -0.1, 0.4, -0.6, 0.2, -0.3, 0.8, 0.5}    // Expected: "previous" 
    };

    std::vector<std::vector<double>> targets = {
        {0, 0, 1, 0, 0, 0, 0, 0}, 
        {0, 0, 0, 0, 1, 0, 0, 0}, 
        {0, 0, 0, 0, 0, 0, 0, 1}
    }; 

    std::vector<std::string> commands = {"startPlaylist", "pause", "skip", "back", "shuffle", "shutdown", "next", "previous"};


    // First hidden layer: size = half of input dimension
    int hidden1Size = z[0].size() / 2;
    // NEW second hidden layer: size = half of that again (just as an example)
    int hidden2Size = hidden1Size / 2;
    // Output size = 8 ( commands.size() )


    // ----------------------------------------------------------------
    // 1) FIRST HIDDEN LAYER ("hiddenWeights1", "hiddenBias1")
    // ----------------------------------------------------------------
    std::vector<std::vector<double>> hiddenWeights1(hidden1Size, std::vector<double>(z[0].size())); 
    for (int x=0; x < hidden1Size; x++) {
        for (int y=0; y < z[0].size(); y++) {
            hiddenWeights1[x][y] = heInitialization(z[0].size()); //instead of 480 for each input do 12 for each mfcc value so weights arent too small
        } 
    }
    std::cout << "hidden 1 weights done" << std::endl;

    std::vector<double> hiddenBias1 (hidden1Size);
    for (int x=0; x < hiddenBias1.size(); x++) {
        hiddenBias1[x] = ((double)rand() / RAND_MAX) * 0.8; 
    }
    std::cout << "hidden 1 bias done" << std::endl;


    // ----------------------------------------------------------------
    // 2) NEW MIDDLE LAYER to put between hidden & output
    // "hiddenWeights2", "hiddenBias2"
    // ----------------------------------------------------------------
    std::vector<std::vector<double>> hiddenWeights2(hidden2Size, std::vector<double>(hidden1Size)); 
    for (int x=0; x < hidden2Size; x++) {
        for (int y=0; y < hidden1Size; y++) {
            hiddenWeights2[x][y] = heInitialization(hidden1Size); //instead of 480 for each input do 12 for each mfcc value so weights arent too small
        } 
    }
    std::cout << "hidden 2 weights done" << std::endl;

    std::vector<double> hiddenBias2(hidden2Size);
    for (int x=0; x < hiddenBias2.size(); x++) {
        hiddenBias2[x] = ((double)rand() / RAND_MAX) * 0.5; 
    }
    std::cout << "hidden 2 bias done" << std::endl;


    // ----------------------------------------------------------------
    // 3) FINAL (softmax) LAYER
    // ----------------------------------------------------------------
    std::vector<std::vector<double>> softmaxWeights(8, std::vector<double>(hidden2Size)); 
    for (int x=0; x < commands.size(); x++) {
        for (int y=0; y < hidden2Size; y++) {
            softmaxWeights[x][y] = xavierInitialization(hidden2Size, commands.size()); 
        }
    }
    std::cout << "softmax weights done" << std::endl;

    std::vector<double> softmaxBias(commands.size(), 0.0); 
    std::cout << "softmax bias done" << std::endl; 


    double learningRate = 0.01; //0.08

    int epochs = 215 + 1; 
    double prevTotalLoss = 215.07; 
    // std::cout << "data initialized" << std::endl; 

    for (int epoch = 1; epoch < epochs; epoch++) {
        double totalLoss = 0.0; 
        double avgGradHiddenWeights = 0.0; 
        double avgGradHiddenBias = 0.0; 
        double avgGradOutputWeights = 0.0; 
        double avgGradOutputBias = 0.0; 
        for (int x=0; x < z.size(); x++) {
            std::cout << "input " << x+1 << std::endl; 
            // forward propagation 

            // 1) First hidden layer
            std::vector<double> hiddenOutputs1(hiddenWeights1.size()); 
            for (int y=0; y < hiddenWeights1.size(); y++) {
                hiddenOutputs1[y] = ReLU(weightekdSum(z[x], hiddenWeights1[y], hiddenBias1[y]));
            }


            // 2) Middle layer
            std::vector<double> hiddenOutputs2(hiddenWeights2.size()); 
            for (int y=0; y < hiddenWeights2.size(); y++) {
                hiddenOutputs2[y] = ReLU(weightedSum(hiddenOutputs1, hiddenWeights2[y], hiddenBias2[y]));
            }
        


            std::vector<double> softmaxOutputs(softmaxWeights.size());
            for (int y=0; y < softmaxWeights.size(); y++) {
                softmaxOutputs[y] = weightedSum(hiddenOutputs2, softmaxWeights[y], softmaxBias[y]);  
            }

            
            // apply softmax after weighted sum for whole thing since softmax will deal with the whole vector
            std::vector<double> output = softmax(softmaxOutputs); 

            for (int g = 0; g < output.size(); g++) {
                std::cout << output[g]; 
            }
            

            std::cout << std::endl; 
            // caluclate loss 
            double loss = categoricalCrossEntropyLoss(targets[x], output); 
            totalLoss += loss; 
            std::cout << "loss caluclated: " << loss << std::endl; 
            // backward propagation 
            // NOTE: tommorrow use stochastic gradient descent from blue CAE notebook it will work
            // output layer first 
            // create the softmax jacobian 
            // std::vector<std::vector<double>> jacobian = derivativeMatrixSoftmax(output, output.size(), output.size()); dont need this rn but its cool *** should know for later
            // output weights

            // (A) Final layer (softmax) updates
            for (int y=0; y < softmaxWeights.size(); y++) {
                for (int a=0; a < softmaxWeights[y].size(); a++) {
                    softmaxWeights[y][a] -= learningRate * ((output[y] - targets[x][y]) * hiddenOutputs2[a]); 
                }
            } 
            // output biases
            for (int y=0; y < softmaxBias.size(); y++) {
                softmaxBias[y] -= (output[y] - targets[x][y]); 
            }

            // (B) Middle layer error AND update
            std::vector<double> hiddenLayerContributionToError2(hidden2Size, 0.0); 
            for (int y=0; y < hidden2Size; y++) {
                for (int a=0; a < output.size(); a++) {
                    // distance from target of output * weight to see contribution 
                    hiddenLayerContributionToError2[y] += (output[a] - targets[x][a]) * softmaxWeights[a][y]; 
                }
            }

            for (int y=0; y < hiddenWeights2.size(); y++) {
                for (int a=0; a < hiddenWeights2[y].size(); a++) {
                    hiddenWeights2[y][a] -= learningRate * hiddenLayerContributionToError2[y] * derivativeReLU(hiddenOutputs2[y]) * hiddenOutputs1[a]; 
                }
            }

            for (int y=0; y < hiddenBias2.size(); y++) { 
                hiddenBias2[y] -= learningRate * hiddenLayerContributionToError2[y] * derivativeReLU(hiddenOutputs2[y]); 
            }


            // (C) Hidden layer error + update
            std::vector<double> hiddenLayerContributionToError1(hidden1Size, 0.0); 
            for (int y=0; y < hidden1Size; y++) {
                for (int a=0; a < hidden2Size; a++) {
                    // distance from target of output * weight to see contribution 
                    hiddenLayerContributionToError1[y] += hiddenLayerContributionToError2[a] * hiddenWeights2[a][y]; 
                }
            }

            for (int y=0; y < hiddenWeights1.size(); y++) {
                for (int a=0; a < hiddenWeights1[y].size(); a++) {
                    hiddenWeights1[y][a] -= learningRate * hiddenLayerContributionToError1[y] * derivativeReLU(hiddenOutputs1[y]) * z[x][a]; 
                }
            }

            for (int y=0; y < hiddenBias1.size(); y++) { 
                hiddenBias1[y] -= learningRate * hiddenLayerContributionToError1[y] * derivativeReLU(hiddenOutputs1[y]); 
            }
        }









/// NORAML GRADIENT DESCENT UPDATES ||| NOT USING BECAUSE STOCHASTIC IS BETTER IN THIS CASE NUMBERS BECOME TOO SMALL





        // // upate parameters using avg gradients 
        // // output weights
        // for (int x=0; x < softmaxWeights.size(); x++) {
        //     for (int y=0; y < softmaxWeights[x].size(); y++) {
        //         softmaxWeights[x][y] -= (avgGradOutputWeights/(z.size())); 
        //     }
        // }

         

        // // output bias
        // for (int x=0; x < softmaxBias.size(); x++) {
        //     softmaxBias[x] -= (avgGradOutputBias/(z.size())); 
        // }
        // // hidden weights
        // for (int x=0; x < hiddenWeights1.size(); x++) {
        //     for (int y=0; y < hiddenWeights1[x].size(); y++) {
        //         hiddenWeights1[x][y] -= (avgGradHiddenWeights/(z.size())); 
        //     }
        // }
        // // hidden bias
        // for (int x=0; x < hiddenBias1.size(); x++) {
        //     hiddenBias1[x] -= (avgGradHiddenBias/(z.size())); 
        // }





/// NORMAL GRADIENT DESCENT UPDATES ||| NOT USING BECUASE STOCHASTIC IS BETTER IN THIS CASE NUMBERS BECOME TOO SMALL








// ########################################################################################


        if (epoch % 150 == 0) {
            // hidden 1 weights
            std::cout << "total loss for epoch " << epoch << ": " << totalLoss << std::endl; 
            // std::this_thread::sleep_for(std::chrono::seconds(10));
            // std::cout << "hidden weights 1 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenWeights1.size(); x++) {
            //     for (int y=0; y < hiddenWeights1[x].size(); y++) {
            //         std::cout << hiddenWeights1[x][y] << ", "; 
            //     }
            // }
            // std::cout << "hidden bias 1 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenBias1.size(); x++) {
            //     std::cout << hiddenBias1[x] << ", "; 
            // }

            // // hidden 2 weights
            // std::cout << "hidden weights 2 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenWeights2.size(); x++) {
            //     for (int y=0; y < hiddenWeights2[x].size(); y++) {
            //         std::cout << hiddenWeights2[x][y] << ", "; 
            //     }
            // }
            // std::cout << "hidden bias 2 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenBias2.size(); x++) {
            //     std::cout << hiddenBias2[x] << ", "; 
            // }

            // // output weights
            // std::cout << "output weights for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < softmaxWeights.size(); x++) {
            //     for (int y=0; y < softmaxWeights[x].size(); y++) {
            //         std::cout << softmaxWeights[x][y] << ", "; 
            //     }
            // }
            // // output bias
            // std::cout << std::endl << "output bias for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < softmaxBias.size(); x++) {
            //     std::cout << softmaxBias[x] << ", "; 
            // }
            std::cout << "total loss for epoch " << epoch << ": " << totalLoss << std::endl; 
            std::this_thread::sleep_for(std::chrono::seconds(5));
        }

        std::cout << "total loss for epoch " << epoch << ": " << totalLoss << std::endl; 
        
        if (fabs(totalLoss - prevTotalLoss) < 1e-6) {
            std::cout << "Early stopping triggered at epoch: " << epoch << std::endl;  
            std::cout << "FINAL LOSS AT EPOCH " << epoch << ": " << totalLoss << std::endl; 
            // std::this_thread::sleep_for(std::chrono::seconds(30)); 

            // // hidden 1 weights
            // std::cout << "hidden weights 1 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenWeights1.size(); x++) {
            //     for (int y=0; y < hiddenWeights1[x].size(); y++) {
            //         std::cout << hiddenWeights1[x][y] << ", "; 
            //     }
            // }
            // std::cout << "hidden bias 1 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenBias1.size(); x++) {
            //     std::cout << hiddenBias1[x] << ", "; 
            // }

            // // hidden 2 weights
            // std::cout << "hidden weights 2 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenWeights2.size(); x++) {
            //     for (int y=0; y < hiddenWeights2[x].size(); y++) {
            //         std::cout << hiddenWeights2[x][y] << ", "; 
            //     }
            // }
            // std::cout << "hidden bias 2 for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < hiddenBias2.size(); x++) {
            //     std::cout << hiddenBias2[x] << ", "; 
            // }

            // // output weights
            // std::cout << "output weights for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < softmaxWeights.size(); x++) {
            //     for (int y=0; y < softmaxWeights[x].size(); y++) {
            //         std::cout << softmaxWeights[x][y] << ", "; 
            //     }
            // }
            // // output bias
            // std::cout << std::endl << "output bias for epoch " << epoch << ": " << std::endl; 
            // for (int x=0; x < softmaxBias.size(); x++) {
            //     std::cout << softmaxBias[x] << ", "; 
            // }
            // std::cout << std::endl << "FINAL LOSS AT EPOCH " << epoch << ": " << totalLoss << std::endl; 
            break; 
        }
        
        prevTotalLoss = totalLoss; // update previous loss for the next epoch
    }
    // write hidden 1 params
    saveWeights(hiddenWeights1, "MLPparams/hidden1Weights.txt"); 
    saveBias(hiddenBias1, "MLPparams/hidden1Bias.txt"); 
    // write hidden 2 params
    saveWeights(hiddenWeights2, "MLPparams/hidden2Weights.txt"); 
    saveBias(hiddenBias2, "MLPparams/hidden2Bias.txt"); 
    // write output params
    saveWeights(softmaxWeights, "MLPparams/outputWeights.txt"); 
    saveBias(softmaxBias, "MLPparams/outputBias.txt"); 
    // done!
    std::cout << std::endl << "### " << (hiddenWeights1.size() * hiddenWeights1[1].size()) + (hiddenWeights2.size() * hiddenWeights2[1].size()) + (softmaxWeights.size() * softmaxWeights[1].size()) + (hiddenBias1.size() + hiddenBias2.size() + softmaxBias.size()) << " NETWORK PARAMETERS ###"; 
    std::cout << std::endl << "---------------------------------------------------" << std::endl << "-----------------TRAINING COMPLETE-----------------" << std::endl << "---------------------------------------------------"; 
    return 0;
}