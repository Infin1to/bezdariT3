




import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '.source_quadruped_rl'
if not (SOURCE / 'env/go1_env.py').is_file():
    raise RuntimeError(f'Missing source Go1 environment: {SOURCE}')
sys.path.insert(0, str(SOURCE))
from env.go1_env import Go1WalkEnv, CTRL_DT, PHYSICS_STEPS_PER_CTRL, ACTION_SCALE, OBS_NOISE_SIGMA  


class T3PDEnv(Go1WalkEnv):






    def __init__(self, *, seed=None, fixed_speed=None, speed_min=0.1, speed_max=0.6,
                 kp=60.0, kd=1.0, torque_limit=20.0, slew_rate=4.0,
                 obs_noise_scale=0.3, random_pushes=False, max_steps=1500):
        self.fixed_speed = fixed_speed
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)
        self.target_speed = float(fixed_speed) if fixed_speed is not None else 0.2
        self.pd_kp, self.pd_kd = float(kp), float(kd)
        self.torque_limit = float(torque_limit)
        self.slew_rate = float(slew_rate)
        self.max_steps = int(max_steps)
        self._v_est = 0.0
        self._last_tau = np.zeros(12, dtype=np.float64)
        self._last_safety_target = np.zeros(12, dtype=np.float64)
        if not 0 < self.speed_min <= self.speed_max <= 0.6:
            raise ValueError('Speed range must lie inside (0, 0.6]')
        if self.max_steps < 1 or self.torque_limit <= 0 or self.slew_rate <= 0:
            raise ValueError('Invalid environment control limits')
        super().__init__(seed=seed, obs_noise_scale=obs_noise_scale, random_pushes=random_pushes)
        if self.model.nu != 12 or self.model.nq != 19 or self.model.nv != 18:
            raise RuntimeError('Unsupported Go1 MJCF shape')
        if abs(CTRL_DT - self.model.opt.timestep * PHYSICS_STEPS_PER_CTRL) > 1e-9:
            raise RuntimeError('Physics and control time steps disagree')
        self.home = self._home_ctrl.copy()
        self.low = np.asarray([-1.0, -0.9, -2.8]*4, dtype=np.float64)
        self.high = np.asarray([1.0, 2.5, -0.5]*4, dtype=np.float64)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (46,), np.float32)
        
        self.model.actuator_gainprm[:, 0] = 0.0
        self.model.actuator_biasprm[:, :] = 0.0
        self.data.ctrl[:] = 0
        self._last_safety_target = self.home.copy()

    def _estimate_vx(self, q, dq):
        
        contacts = self._foot_contacts()
        guesses = []
        for j, is_contact in enumerate(contacts):
            if not is_contact:
                continue
            k = 3*j
            th, knee = q[k+1], q[k+2]
            thd, kne_d = dq[k+1], dq[k+2]
            foot_vx = (-0.213*np.cos(th)*thd
                       -0.213*np.cos(th+knee)*(thd+kne_d))
            guesses.append(-foot_vx)
        if not guesses:
            self._v_est *= 0.98
        else:
            self._v_est = np.clip(0.7*self._v_est + 0.3*np.median(guesses), -3.0, 3.0)
        return float(self._v_est)

    def _get_obs(self):
        g, _, gyro = self._body_frame()
        q = np.asarray(self.data.qpos[7:19], dtype=np.float64)
        dq = np.asarray(self.data.qvel[6:18], dtype=np.float64)
        obs45 = np.concatenate([
            g,
            [self._estimate_vx(q, dq), 0.0, 0.0],
            gyro,
            q - self._home_qpos[7:19], dq, self._prev_action,
        ])
        if self.obs_noise_scale:
            obs45 += self._rng.normal(0.0, OBS_NOISE_SIGMA*self.obs_noise_scale)
        return np.concatenate([obs45, [self.target_speed/0.6]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.target_speed = (float(self.fixed_speed) if self.fixed_speed is not None
                             else float(self._rng.uniform(self.speed_min, self.speed_max)))
        self._v_est = 0.0
        obs, info = super().reset(seed=seed, options=options)
        self._last_safety_target = self.home.copy()
        self._last_tau.fill(0.0)
        return obs, info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('Expected finite 12-dimensional action')
        target = np.clip(self.home + ACTION_SCALE*action, self.low, self.high)
        before_x = float(self.data.qpos[0])
        energy = 0.0
        
        safety_at = (0, 3, 5, 8)
        safe_target = self._last_safety_target.copy()
        safe_kp = np.full(12, self.pd_kp)
        safe_kd = np.full(12, self.pd_kd)
        for substep in range(PHYSICS_STEPS_PER_CTRL):
            q = np.asarray(self.data.qpos[7:19], dtype=np.float64)
            dq = np.asarray(self.data.qvel[6:18], dtype=np.float64)
            if substep in safety_at:
                max_step = self.slew_rate * 0.005
                safe_target = np.clip(target, self._last_safety_target-max_step,
                                     self._last_safety_target+max_step)
                safe_target = np.clip(safe_target, np.maximum(q-0.5, -np.pi),
                                     np.minimum(q+0.5, np.pi))
                self._last_safety_target = safe_target.copy()
                demand = self.pd_kp*(safe_target-q) - self.pd_kd*dq
                attenuation = np.minimum(1.0, self.torque_limit/np.maximum(np.abs(demand), 1e-8))
                safe_kp = self.pd_kp * attenuation
                safe_kd = self.pd_kd * attenuation
            tau = np.clip(safe_kp*(safe_target-q)-safe_kd*dq,
                          -self.torque_limit, self.torque_limit)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[6:18] = tau
            energy += float(np.sum(tau*tau))
            self._last_tau[:] = tau
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        gravity, body_vel, gyro = self._body_frame()
        world_vx = float(self.data.qvel[0])
        z = float(self.data.qpos[2])
        contacts = self._foot_contacts()
        air_bonus = self._air_time_reward(contacts)
        balance_penalty = self._contact_balance_penalty(contacts)
        fallen = self._is_fallen()
        
        
        tracking = 5.0*np.exp(-((world_vx-self.target_speed)/0.16)**2)
        progress = 1.0*np.clip((float(self.data.qpos[0])-before_x)/CTRL_DT, -0.5, 1.0)
        reward = (
            tracking + progress + (0.0 if fallen else 0.5)
            - 30.0*(z-0.27)**2
            - 2.0*(gravity[0]**2 + gravity[1]**2)
            - 1.0*body_vel[1]**2 - 0.5*gyro[2]**2
            - 0.3*sum(float(self.data.qpos[j])**2 for j in (7,10,13,16))
            + 2.0*air_bonus - 5.0*balance_penalty
            - 1e-4*(energy/PHYSICS_STEPS_PER_CTRL)
            - 0.01*float(np.sum((action-self._prev_action)**2))
        )
        self._prev_action = action.copy()
        truncated = self._step_count >= self.max_steps
        obs = self._get_obs()
        info = {
            'target_speed': self.target_speed,
            'vx_world': world_vx,
            'x_world': float(self.data.qpos[0]),
            'trunk_height': z,
            'fallen': bool(fallen),
            'tracking_reward': float(tracking),
            'torque_rms': float(np.sqrt(energy/(12*PHYSICS_STEPS_PER_CTRL))),
        }
        return obs, float(reward), bool(fallen), bool(truncated), info
