#include <iostream> 
#include <fstream> 
#include <vector> 

std::vector<double> zBinary((1400/20)*12); 
std::vector<double> weightsBinary; 
double biasBinary; 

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



int main()
{
    readBinaryWeightsAndBias(weightsBinary, biasBinary); 
    for (int i = 0; i < weightsBinary.size(); i++) {
        std::cout << weightsBinary[i] << std::endl; 
    }
}