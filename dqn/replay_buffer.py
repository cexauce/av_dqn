import numpy as np


class ReplayBuffer:
    """
    Simple storage for transitions from an environment.
    """

    def __init__(self, size):
        """
        Initialise a buffer of a given size for storing transitions
        :param size: the maximum number of transitions that can be stored
        """
        self._storage = []
        self._maxsize = size
        self._next_idx = 0
        # last transition, kept until the next reward is known
        self.old_data = None
        
    def __len__(self):
        return len(self._storage)

    def add(self, state, action, visual_action, reward, next_state, done):
        """
        Add a transition to the buffer. Old transitions will be overwritten if the buffer is full.
        :param state: the agent's initial state
        :param action: the action taken by the agent
        :param reward: the reward the agent received
        :param next_state: the subsequent state
        :param done: whether the episode terminated
        """
        # temporily store incomplete data
        old_data = self.old_data
        self.old_data = (state, action, visual_action, reward, next_state, done)
        if old_data is None:
            return

        # old incomplete transition, completed with the reward that followed it
        # (no next reward across an episode boundary)
        old_state, old_action, old_visual_action, old_reward, old_next_state, old_done = old_data
        next_reward = 0.0 if old_done else reward
        data = (old_state, old_action, old_visual_action, old_reward, old_next_state, next_reward, old_done)


        if self._next_idx >= len(self._storage):
            self._storage.append(data)
        else:
            self._storage[self._next_idx] = data
        self._next_idx = (self._next_idx + 1) % self._maxsize

    def _encode_sample(self, indices):
        states, actions, visual_actions, rewards, next_states, next_rewards, dones = [], [], [], [], [], [],[]
        for i in indices:
            data = self._storage[i]
            
            state, action, visual_action, reward, next_state, next_reward, done = data
            
            states.append(np.asarray(state))
            actions.append(action)
            visual_actions.append(visual_action)
            rewards.append(reward)
            next_states.append(np.asarray(next_state))
            next_rewards.append(next_reward)
            dones.append(done)
            
        return np.array(states), np.array(actions), np.array(visual_actions),np.array(rewards), np.array(next_states), np.array(next_rewards), np.array(dones)

    def sample(self, batch_size):
        """
        Randomly sample a batch of transitions from the buffer.
        :param batch_size: the number of transitions to sample
        :return: a mini-batch of sampled transitions
        """
        indices = np.random.randint(0, len(self._storage) - 1, size=batch_size)
        return self._encode_sample(indices)
