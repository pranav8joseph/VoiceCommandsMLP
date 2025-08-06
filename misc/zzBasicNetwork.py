import matplotlib as mpl
import numpy as np

inputs = [1.0, 2.0, 3.0, 2.5]
weights = [[0.2, 0.8, -0.5, 1.0],
           [0.5, -0.91, 0.26, -0.5],
           [-0.26, -0.27, 0.17, 0.87]]

biases = [2, 3, 0.5]

#outputs of this layer 
layer_outputs = []

#for each neuron 
#iterates through the 3 lists of weights and 3 biases 
#every iteration sets that list of weights to neuron_weights
#and the bias for that iteration to neuron_bias
for neuron_weights, neuron_bias in zip(weights, biases): 
    #set output to zero
    neuron_output = 0 
    #for each input 
    #iterates through the 4 inputs and 4 weights in the current list of weights
    #every iteration sets n_input and n_weights to the current input and weight 
    for n_input, n_weight in zip(inputs, neuron_weights): 
        #multiply input by its associated weight
        #add to neuron's output 
        neuron_output += n_input*n_weight 
    #add biases each iteration once per set of weights/each neuron
    neuron_output += neuron_bias
    #add each neurons output to a list of the outputs for each neuron
    layer_outputs.append(neuron_output) 

print(layer_outputs)