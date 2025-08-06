#include <iostream> 
#include <vector> 
#include <thread> 
#include <chrono> 
#include <fstream> 
#include <string> 
#include "audio_mfcc.h" 

using namespace std; 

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

int main() {
    vector<string> commands = {"startPlaylist", "pause", "skip", "back", "shuffle", "shutdown", "next", "previous"}; 
    vector<vector<double>> trainingInputs; 

    for (int i = 0; i < 50; i++) {
        string target; 
        std::cout << "target "; 
        std::cin >> target; 
        // std::this_thread::sleep_for(std::chrono::milliseconds(20)); 
        trainingInputs.push_back(recordMFCC());  
        if (target == commands[0]) {

                // startPlaylist


        } else if (target == commands[1]) {

                // pause


        } else if (target == commands[2]) {

                // skip


        } else if (target == commands[3]) {

                // back


        } else if (target == commands[4]) {

                // shuffle


        } else if (target == commands[5]) {

                // shutdown 


        } else if (target == commands[6]) {

                // next playlist 


        } else if (target == commands[7]) {

                // previous playlist 


        } 
    }
    saveMFCCs(trainingInputs); 
    closeAudioMFCC(); 
    return 0; 
}