#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import gymnasium as gym


class EmptyEnv(gym.Env):
    def __init__(self, obs_dim=45):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape[0], np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape[0], np.float32), 0.0, False, False, {}


class ExportPolicy(nn.Module):
    def __init__(self, policy, mean, var, epsilon, clip_obs):
        super().__init__()
        self.policy = policy
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('inv_std', torch.tensor(1/np.sqrt(var + epsilon), dtype=torch.float32))
        self.clip_obs = float(clip_obs)

    def forward(self, x):
        obs = torch.clamp((x-self.mean)*self.inv_std, -self.clip_obs, self.clip_obs)
        return self.policy._predict(obs, deterministic=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obs-dim', type=int, choices=[45, 46], default=45)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--vecnormalize', required=True)
    ap.add_argument('--output', default='policy/go1_policy.onnx')
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = PPO.load(args.checkpoint, device='cpu')
    venv = DummyVecEnv([lambda: EmptyEnv(args.obs_dim)])
    norm = VecNormalize.load(args.vecnormalize, venv)
    if not norm.norm_obs or norm.obs_rms.mean.shape != (args.obs_dim,):
        raise RuntimeError('Checkpoint normalization dimension mismatch')
    wrapped = ExportPolicy(model.policy.eval(), norm.obs_rms.mean, norm.obs_rms.var,
                           norm.epsilon, norm.clip_obs).eval()
    x = torch.zeros(1, args.obs_dim, dtype=torch.float32)
    with torch.no_grad():
        expected = wrapped(x).detach().numpy()
    if expected.shape != (1, 12) or not np.isfinite(expected).all():
        raise RuntimeError('Unexpected policy output')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapped, x, str(output), input_names=['observation'],
                      output_names=['action'], opset_version=13, dynamo=False,
                      dynamic_axes={'observation': {0:'batch'}, 'action': {0:'batch'}})
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    samples = rng.standard_normal((16, args.obs_dim)).astype(np.float32)
    with torch.no_grad():
        expected_batch = wrapped(torch.from_numpy(samples)).numpy()
    actual_batch = session.run(None, {'observation': samples})[0]
    err = float(np.max(np.abs(expected_batch-actual_batch)))
    if not np.isfinite(err) or err > 1e-4:
        raise RuntimeError(f'ONNX / PyTorch export mismatch: {err}')
    print('Verified ONNX/PyTorch parity, max abs error:', err)
    print('Saved', output)
    print('Check with ONNX Runtime and compare random observations before submission')


if __name__ == '__main__':
    main()
