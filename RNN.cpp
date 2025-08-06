#include <iostream> 
#include <vector> 
#include <cstdlib>
#include <cmath>
#include <algorithm>

double hyperbolicTangent(double z) {
    return std::tanh(z); 
}

std::vector<double> softmax(const std::vector<double>& z) {
    std::vector<double> expVals(z.size());
    double maxZ = *std::max_element(z.begin(), z.end());  // For numerical stability
    double sumExp = 0.0;

    // Compute exponentials
    for (size_t i = 0; i < z.size(); ++i) {
        expVals[i] = std::exp(z[i] - maxZ);
        sumExp += expVals[i];
    }

    // Normalize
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
    
}






int main() {
    
}