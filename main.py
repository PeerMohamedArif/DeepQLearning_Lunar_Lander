# File: main.py
import os
import numpy as np
import torch as t
import random
from collections import deque
import gymnasium as gym
from dqn_agent import Agent
from network import Network
from replay_memory import ReplayMemory
import cv2

# Environment setup
ENV = gym.make("LunarLander-v3")
state_shape = ENV.observation_space.shape  # 8 parameters check documentation
state_size = ENV.observation_space.shape[0]
number_actions = ENV.action_space.n

# Initialize the model
agent = Agent(state_size, number_actions)

# Training
number_episodes = 2000
maximum_number_timesteps_per_episode = 1000
epsilon_starting_value = 1.0
epsilon_ending_value = 0.01
epsilon_decay_value = 0.995
epsilon = epsilon_starting_value
scores_on_100_episodes = deque(maxlen=100)

for episode in range(1, number_episodes + 1):
    state, _ = ENV.reset()  # resets the environment
    score = 0  # cumulative reward variable

    for timestep in range(maximum_number_timesteps_per_episode):
        action = agent.act(state, epsilon)
        next_state, reward, done, _, _ = ENV.step(action)  # step function is part of the ENV
        agent.step(state, action, reward, next_state, done)
        state = next_state  # updating the next state as the new current state
        score += reward
        if done:  # if episode is done on the specific timestep
            break

    scores_on_100_episodes.append(score)
    epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)
    print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)), end="")
    if episode % 100 == 0:
        print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))
    if np.mean(scores_on_100_episodes) >= 200.0:
        print('\nEnvironment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))
        t.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
        break

# Visualizing in a video
def show_video_of_model(agent, env_name):
    # Function to visualize the model's performance
    env = gym.make(env_name, render_mode='rgb_array')
    state, _ = env.reset()
    done = False
    frame_shape = env.render().shape  # Get frame dimensions
    height, width, layers = frame_shape
    video_writer = cv2.VideoWriter(
        'lunar_video.mp4',
        cv2.VideoWriter_fourcc(*'mp4v'),
        30,
        (width, height)
    )

    while not done:
        frame = env.render()
        video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        action = agent.act(state)
        state, reward, done, _, _ = env.step(action.item())

    env.close()
    video_writer.release()

# Call the visualization function
show_video_of_model(agent, "LunarLander-v3")