import numpy as np 
import nnfs
nnfs.init()
from nnfs.datasets import spiral_data
from PIL import Image

#initialization for AC-SOM Algorithm
 
# parameters 
m = 10 #number of neurons in one dimention of the competitive layer
W = [] #connection weights, usually initialized randomly 
r0 = 5 #initial winning neighborhood radius (example value)
# ^^^neighboring elements are considered for analysis or computation
alpha0 = 0.01 #initial learning rate (example value)
lambda_ = 100 #max number of iterations (example value)
t = 1 #current iteration, starts at 1 

#initialize W (connection weights) 
weights = np.random.rand(m, m) #random initialization for weights (random numbers) 


inputs = []