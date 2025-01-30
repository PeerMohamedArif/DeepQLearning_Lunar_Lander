import torch as t
import torch.nn as nn
import torch.nn.functional as F

class Network (nn.Module):
    def __init__(self,state_size,action_size,seed=42): # seed is used for randomness
        super(Network,self).__init__() # activates the inheritance
        self.seed=t.manual_seed(seed)
        self.fc1=nn.Linear(state_size,64) # state size as per documentation is 8 which is in-features, 64 is out features
        self.fc2=nn.Linear(64,64)
        self.fc3=nn.Linear(64,action_size) # action size is 4 based on qlearning it identifies which is the best o/p to be used


    def forward(self,state): # based on the previous state the next states is decided
        x=self.fc1(state) # the output is fed again to the model and state is the current state of the agent
        x=F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        return self.fc3(x)
