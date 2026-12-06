"""
Useful wrappers taken from OpenAI (https://github.com/openai/baselines)
"""

import numpy as np
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import cv2

cv2.ocl.setUseOpenCL(False)

WIDTH = 84
HEIGHT = 84

class NoopResetEnv(gym.Wrapper):
    def __init__(self, env, noop_max=30):
        """Sample initial states by taking random number of no-ops on reset.
        No-op is assumed to be action 0.
        """
        gym.Wrapper.__init__(self, env)
        self.noop_max = noop_max
        self.override_num_noops = None
        self.noop_action = 0
        assert env.unwrapped.get_action_meanings()[0] == 'NOOP'

    def reset(self, **kwargs):
        """ Do no-op action for a number of steps in [1, noop_max]."""
        obs, info = self.env.reset(**kwargs)
        if self.override_num_noops is not None:
            noops = self.override_num_noops
        else:
            noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)
        assert noops > 0
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, ac):
        return self.env.step(ac)


class FireResetEnv(gym.Wrapper):
    def __init__(self, env):
        """Take action on reset for environments that are fixed until firing."""
        gym.Wrapper.__init__(self, env)
        assert env.unwrapped.get_action_meanings()[1] == 'FIRE'
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(1)
        if terminated or truncated:
            self.env.reset(**kwargs)
        obs, _, terminated, truncated, info = self.env.step(2)
        if terminated or truncated:
            obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, ac):
        return self.env.step(ac)


class EpisodicLifeEnv(gym.Wrapper):
    def __init__(self, env):
        """Make end-of-life == end-of-episode, but only reset on true game over.
        Done by DeepMind for the DQN and co. since it helps value estimation.
        """
        gym.Wrapper.__init__(self, env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        # check current lives, make loss of life terminal,
        # then update lives to handle bonus lives
        lives = self.env.unwrapped.ale.lives()
        if lives < self.lives and lives > 0:
            # for Qbert sometimes we stay in lives == 0 condtion for a few frames
            # so its important to keep lives > 0, so that we only reset once
            # the environment advertises done.
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset only when lives are exhausted.
        This way all states are still reachable even though lives are episodic,
        and the learner need not know about any of this behind-the-scenes.
        """
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            # no-op step to advance from terminal/lost life state
            obs, _, _, _, info = self.env.step(0)
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        """Return only every `skip`-th frame"""
        gym.Wrapper.__init__(self, env)
        # most recent raw observations (for max pooling across time steps)
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=np.uint8)
        self._skip = skip

    def step(self, action):
        """Repeat action, sum reward, and max over last observations."""
        total_reward = 0.0
        terminated = truncated = False
        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if i == self._skip - 2: self._obs_buffer[0] = obs
            if i == self._skip - 1: self._obs_buffer[1] = obs
            total_reward += reward
            if terminated or truncated:
                break
        # Note that the observation on the done=True frame
        # doesn't matter
        max_frame = self._obs_buffer.max(axis=0)

        return max_frame, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class ClipRewardEnv(gym.RewardWrapper):
    def __init__(self, env):
        gym.RewardWrapper.__init__(self, env)

    def reward(self, reward):
        """Bin reward to {+1, 0, -1} by its sign."""
        return np.sign(reward)


class WarpFrame(gym.ObservationWrapper): 
    def __init__(self, env, activision ):
        """Turn frames into the agent's observation: grayscale, then the active vision sensor
        (84x84 masked frame or log-polar image around the focal point).
        Expects inputs to be of shape height x width x num_channels
        """
        gym.ObservationWrapper.__init__(self, env)
        self.activision = activision
        self.observation_space = spaces.Box(low=0, high=255,
                                            shape=activision.observation_shape, dtype=np.uint8)
        
    def observation(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return self.activision.warp_frame(frame) 
      
 
class ActiveVision: 
    def __init__(self, vision="mask", logpolar_size=84, logpolar_radius=None):
        """
        Active vision sensor: a focal point moved by visual actions
        :param vision: "mask" keeps only a 50x50 window of the 84x84 frame around the focal point,
                       "logpolar" samples the full resolution frame with a log-polar sensor centered on it
        :param logpolar_size: side of the log-polar image (angle bins x log-radius bins)
        :param logpolar_radius: radius of the log-polar sensor in 84x84 frame pixels,
                                by default the disk has the same area as the 50x50 window
        """
        assert vision in ("mask", "logpolar"), f"unknown vision {vision}"
        self.vision = vision
        
        self.width = WIDTH #84
        self.height = HEIGHT #84
        # size of the partial observability mask  50*50px  
        self.a = 50
        self.b = 50
        # fpx and fpy the coordinates of the focal point : center of the observability mask 
        
        # at the center of the frame for now
        self.fpx = self.width/2   
        self.fpy = self.height/2
        self.step_size = 4  #step by which the focal point moves
        
        self.visual_actions = ['L', 'R', 'U', 'D', 'S'] 
        
        self.logpolar_size = logpolar_size
        self.logpolar_radius = logpolar_radius if logpolar_radius is not None else np.sqrt(self.a * self.b / np.pi)
        
    @property
    def observation_shape(self):
        if self.vision == "logpolar":
            return (self.logpolar_size, self.logpolar_size, 1)
        return (self.height, self.width, 1)
        
    def warp_frame(self, frame): 
        """
        :param frame: grayscale frame, at any resolution
        :return: the observation, of shape observation_shape
        """
        if self.vision == "logpolar":
            return self.log_polar(frame)[:, :, None]
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        
        # create partial observability mask
        mask = np.zeros((self.height, self.width), dtype="uint8")
        # apply mask on observation frame
        cv2.rectangle(mask, (round(self.fpx-self.a/2),round(self.fpy-self.b/2)), (round(self.fpx+self.a/2),round(self.fpy+self.b/2)), 255, -1)
        masked_frame = cv2.bitwise_and(frame, frame, mask=mask)
        return masked_frame[:,:,None]
        
    def focal_point_in(self, frame):
        """Focal point and sensor radius in the pixel coordinates of frame (focal point is kept in 84x84 coordinates)"""
        h, w = frame.shape[:2]
        sx, sy = w / self.width, h / self.height
        return (self.fpx * sx, self.fpy * sy), self.logpolar_radius * np.sqrt(sx * sy)
        
    def log_polar(self, frame):
        """
        Log-polar image around the focal point: rows are angles, columns are log-radius,
        so resolution is maximal at the focal point and decreases towards the periphery.
        Sampling is done on the full resolution frame.
        """
        center, radius = self.focal_point_in(frame)
        return cv2.warpPolar(frame, (self.logpolar_size, self.logpolar_size), center, radius,
                             cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LOG)
        
    def retina(self, frame):
        """What the log-polar sensor perceives, mapped back onto frame (for visualisation)"""
        h, w = frame.shape[:2]
        center, radius = self.focal_point_in(frame)
        return cv2.warpPolar(self.log_polar(frame), (w, h), center, radius,
                             cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.WARP_POLAR_LOG + cv2.WARP_INVERSE_MAP)
        
     # move the focal point
    def move_focal_point(self, direction):
        # LEFT
        if  (self.visual_actions[direction] == 'L'):
            
            new_fpx = self.fpx - self.step_size  
            # check out borders 
            margin = new_fpx-self.a/2
            if margin>0:
                self.fpx = new_fpx
                #print('MOVE LEFT')
            #else :
                #print('Left BORDER')
            
        # RIGHT
        elif (self.visual_actions[direction]  == 'R'):
            new_fpx = self.fpx + self.step_size
            # print('old : ', self.fpx)
            #print('new : ', new_fpx)
            
            # check out borders 
            margin =  self.width - (new_fpx + self.a/2)
            #print('Margin :', margin)
            
            if margin >0 :
                self.fpx = new_fpx
                #print('MOVE RIGHT')
            # else :
                # print('Right BORDER')
                      
        # UP    
        elif  (self.visual_actions[direction]  == 'U'):
            new_fpy = self.fpy - self.step_size
            margin  = new_fpy-self.b/2
            # check out borders 
            if margin>0:
                self.fpy = new_fpy
                #print('MOVE UP')
            # else :
                # print('Top BORDER')
                
        # DOWN   
        elif (self.visual_actions[direction]  == 'D'):
            
            new_fpy = self.fpy + self.step_size
            margin =  self.width - (new_fpy + self.b/2)
            # check out borders 
            if margin>0 :
                self.fpy = new_fpy
                #print('MOVE DOWN')
            # else :
                # print('Bottom BORDER')
                
        else : 
            # otherwise stand still action  
            #print('STAND STILL')
            return
    
    def step(self, env, natural_action, visual_action):
        #print('STEP ActiveVision')
        #print('actions ', natural_action, visual_action)
     
        next_state, reward, terminated, truncated, info = env.step(natural_action)
        # apply visual action
        self.move_focal_point(visual_action)
        
        return next_state, reward, terminated, truncated, info  
 
class FrameStack(gym.Wrapper):
    def __init__(self, env, k):
        """Stack k last frames.
        Returns lazy array, which is much more memory efficient.
        Expects inputs to be of shape num_channels x height x width.
        """
        gym.Wrapper.__init__(self, env)
        self.k = k
        self.frames = deque([], maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = spaces.Box(low=0, high=255, shape=(shp[0] * k, shp[1], shp[2]), dtype=np.uint8)

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(ob)
        return self._get_ob(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self._get_ob(), reward, terminated, truncated, info

    def _get_ob(self):
        assert len(self.frames) == self.k
        return LazyFrames(list(self.frames))


class ScaledFloatFrame(gym.ObservationWrapper):
    def __init__(self, env):
        gym.ObservationWrapper.__init__(self, env)

    def observation(self, observation):
        # careful! This undoes the memory optimization, use
        # with smaller replay buffers only.
        return np.array(observation).astype(np.float32) / 255.0


class LazyFrames(object):
    def __init__(self, frames):
        """This object ensures that common frames between the observations are only stored once.
        It exists purely to optimize memory usage which can be huge for DQN's 1M frames replay
        buffers."""
        self._frames = frames

    def __array__(self, dtype=None, copy=None):
        out = np.concatenate(self._frames, axis=0)
        if dtype is not None:
            out = out.astype(dtype)
        return out

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, i):
        return self._frames[i]


class PyTorchFrame(gym.ObservationWrapper):
    """Image shape to num_channels x height x width"""

    def __init__(self, env):
        super(PyTorchFrame, self).__init__(env)
        shape = self.observation_space.shape
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(shape[-1], shape[0], shape[1]), dtype=np.uint8)

    def observation(self, observation):
        #print('PyTorchFrame')
        return np.rollaxis(observation, 2)
