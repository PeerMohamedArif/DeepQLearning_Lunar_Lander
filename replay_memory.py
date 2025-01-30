import torch as t
import numpy as np
import random
# implemeting experience replay - in simple words takes the best probability distribution batch of experiences - THEORY
class ReplayMemory(object): # stores the experiences

    def __init__(self,capacity):
        self.device=t.device("cuda:0" if t.cuda.is_available() else "cpu") # if you want to use your own device we can use nvidia cuda
        #self.device = t.device("mps" if t.backends.mps.is_available() else "cpu") 
        self.capacity=capacity # maximum size of buffer
        self.memory= [] # a list which saves the experiences 


    def push_new(self,event):    
         # event is the experience based on  which the decision is taken which is current state, action, 
        #next state, reward ,boolean which says its done or not 
        self.memory.append(event)
        if len(self.memory)> self.capacity: # if the memory is more than the capacity we delete the oldest experience which is stored at the 0th index
            del self.memory[0]



    # randomly selects batch of experiences from memory buffer
    # what sort of data will be stored in memory - ("state1", "action1", "reward1", "next_state1", "done1")
    def sample(self,batch_size):
        experiences=random.sample(self.memory,k=batch_size) # random.sample returns a list
        states=t.from_numpy(np.vstack([e[0]for e in experiences if e is not None])).float().to(self.device)# to self device is used for adapt with any device
        actions=t.from_numpy(np.vstack([e[1]for e in experiences if e is not None])).long().to(self.device)
        rewards=t.from_numpy(np.vstack([e[2]for e in experiences if e is not None])).float().to(self.device)
        next_states=t.from_numpy(np.vstack([e[3]for e in experiences if e is not None])).float().to(self.device)
        dones=t.from_numpy(np.vstack([e[4]for e in experiences if e is not None]).astype(np.uint8)).float().to(self.device)

        return states,next_states,actions,rewards,dones 
        # [0] because we are getting the current state
        # converted it to pytorch tensor and datatype should be float because torch functions expects that for states and long integer for actions 
        # since actions are just 4 actions as per the documentation