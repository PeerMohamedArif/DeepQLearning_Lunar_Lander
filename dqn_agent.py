import torch as t
import numpy as np
import random
from network import Network
from replay_memory import ReplayMemory
import torch.optim as optim
import torch.nn.functional as F


# Initializing hyperparameters
learning_rate=5e-4
minibatch_size=100
discount_factor=0.99 # gamma of q learning  which if it is close to 1 it will consider future rewards better
replay_buffer_size= int(1e5) # experience replay parameter
interpolation_parameter = 1e-3 # tau

# Implementing deep q learning class
class Agent():
    def __init__(self,state_size,action_size):
        self.device=t.device("cuda:0" if t.cuda.is_available() else "cpu") # if you want to use your own device we can use nvidia cuda
        #self.device = t.device("mps" if t.backends.mps.is_available() else "cpu") 
        self.state_size=state_size
        self.action_size=action_size
        self.local_qnetwork=Network(state_size,action_size).to(self.device) # creating a object for Network class more like a actual action, validation target split
        self.target_qnetwork=Network(state_size,action_size).to(self.device)
        self.optimizer=optim.Adam(self.local_qnetwork.parameters(), lr=learning_rate)  # parameters will be a step by step update for better prediction       
        self.memory = ReplayMemory(replay_buffer_size)
        self.t_step = 0

    def step(self,state,action,reward,next_state,done):
        self.memory.push_new((state,action,reward,next_state,done))
        self.t_step= (self.t_step +1)%4 # checks every 4 steps the location of the agent
        if self.t_step==0: # we learn the next step
            if len(self.memory.memory)>minibatch_size:      # self.memory here is instance of replay memory and inside replaymemory class there is a attribute which is memory, that is being accessed here
                experiences=self.memory.sample(100)
                self.learn(experiences,discount_factor)# calling learn method

    def act(self,state,epsilon=0.):

        # we have to add another dimension which batch it corresponds to since we are working with minibatches of 100 than 1
        # parameter of unsqueeze is the index the batch size is given at 0th index because its a custom to put the dimension of the batch at beginning  
        state= t.from_numpy(state).float().unsqueeze(0).to(self.device)

        # foward pass through the local q network which is a instance of the network class, which has nn module inheritance from which we get the
        # eval() method
        self.local_qnetwork.eval()

        with t.no_grad(): 
            # which disables any gradient computation since we are in inference phase and not in  training phase yet 
            # because of foward pass
            # now predict values from local q network
            action_values=self.local_qnetwork(state)

        #back to training mode # check theory to understand epsioln greedy logic
        self.local_qnetwork.train()
        if epsilon>random.random():
            return random.choice(np.arange(self.action_size)) #arange function generates evenly spaced values within a specified range
        else:
            return np.argmax(action_values.cpu().data.numpy()) # argmax function returns the index of the maximum value in an array or tensor
          

    def learn(self,experiences,discount_factor):
        states,next_states,actions,rewards,dones= experiences

         # to get the maximum of the q values as per the theory # we detach the values from tensor to get the maximum
        # we need maximum value from dimension 1 corresponds to action dimesion in the tensor 
        # the max returns two tensors(one tensor of max values and another corresponding to the indices of actions corresponding to the max value obtained) 
        # out of which we need the 0th index 

        next_q_targets=self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1) # adds the batch size at 1st index 

        q_targets= rewards + ( discount_factor * next_q_targets * (1-dones) ) # formula that gives q values for the current state 

        # now foward propogate the values # gather is used to gather all the returned q values of the local q network 
        q_expected= self.local_qnetwork(states).gather(1,actions)

        # now we can compute the  loss between expected q values and target q values 

        loss=F.mse_loss(q_expected,q_targets) #mean squared error loss

        self.optimizer.zero_grad()

        # backpropogation of the loss computed
        loss.backward()

        self.optimizer.step() # takes a single step to optimize

        #call the next function
        self.soft_update(self.local_qnetwork,self.target_qnetwork,interpolation_parameter)

    def soft_update(self,local_model,target_model,interpolation_parameter): # blends the target q network with the local q network
        for target_param,local_param in zip(target_model.parameters(),local_model.parameters()): # parameters is in nn module
            target_param.data.copy_(interpolation_parameter * local_param.data + (1.0 - interpolation_parameter) * target_param.data) 
