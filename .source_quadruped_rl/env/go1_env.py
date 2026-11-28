

























from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

SCENE_XML = Path(__file__).parent / "assets" / "unitree_go1" / "scene.xml"

PHYSICS_STEPS_PER_CTRL = 10  
CTRL_DT = 0.02               
EPISODE_LENGTH = 1000        
ACTION_SCALE = 0.3           
TARGET_HEIGHT = 0.27         
MIN_HEIGHT = 0.18            
MAX_TILT_GZ = -0.6           
AIR_TIME_TARGET = 0.2        




OBS_NOISE_SIGMA = np.concatenate([
    np.full(3, 0.02), np.full(3, 0.05), np.full(3, 0.10),
    np.full(12, 0.005), np.full(12, 0.75), np.full(12, 0.0),
])


PUSH_INTERVAL_STEPS = (150, 300)   
PUSH_FORCE_RANGE_N = (20.0, 80.0)  
DUTY_EMA_ALPHA = 0.02              





REWARD_WEIGHTS = {
    "forward_velocity": 2.0,   
    "alive": 0.5,              
    "height": -30.0,           
    "orientation": -2.0,       
    "lateral_velocity": -1.0,  
    "yaw_rate": -0.5,          
    "abduction_posture": -0.3, 
    "air_time": 2.0,           
                               
                               
    "torque": -1e-4,           
    "action_rate": -0.01,      
    "contact_balance": -5.0,   
                               
                               
                               
                               
}

FOOT_GEOM_NAMES = ("FR", "FL", "RR", "RL")
ABDUCTION_QPOS_IDX = np.array([7, 10, 13, 16])  


class Go1WalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        seed: int | None = None,
        obs_noise_scale: float = 0.0,
        random_pushes: bool = False,
    ):
        self.obs_noise_scale = obs_noise_scale
        self.random_pushes = random_pushes
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self._renderer = None

        self._home_qpos = self.model.key_qpos[0].copy()
        self._home_ctrl = self.model.key_ctrl[0].copy()
        self._ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()
        self._trunk_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk"
        )
        self._floor_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self._foot_geoms = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in FOOT_GEOM_NAMES
            ]
        )
        self._foot_air = np.zeros(4)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(45,), dtype=np.float64
        )

        self._rng = np.random.default_rng(seed)
        self._prev_action = np.zeros(12)
        self._step_count = 0
        self._push_force = np.zeros(3)
        self._push_steps_left = 0

    

    def _body_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        quat = self.data.qpos[3:7]
        neg_quat = np.empty(4)
        mujoco.mju_negQuat(neg_quat, quat)

        gravity = np.empty(3)
        mujoco.mju_rotVecQuat(gravity, np.array([0.0, 0.0, -1.0]), neg_quat)

        lin_vel = np.empty(3)
        mujoco.mju_rotVecQuat(lin_vel, self.data.qvel[0:3], neg_quat)

        ang_vel = self.data.qvel[3:6].copy()  
        return gravity, lin_vel, ang_vel

    def _get_obs(self) -> np.ndarray:
        gravity, lin_vel, ang_vel = self._body_frame()
        joint_pos = self.data.qpos[7:] - self._home_qpos[7:]
        joint_vel = self.data.qvel[6:]
        obs = np.concatenate(
            [gravity, lin_vel, ang_vel, joint_pos, joint_vel, self._prev_action]
        )
        if self.obs_noise_scale > 0.0:
            obs = obs + self._rng.normal(0.0, OBS_NOISE_SIGMA * self.obs_noise_scale)
        return obs

    def _is_fallen(self) -> bool:
        gravity, _, _ = self._body_frame()
        return self.data.qpos[2] < MIN_HEIGHT or gravity[2] > MAX_TILT_GZ

    def _foot_contacts(self) -> np.ndarray:

        contacts = np.zeros(4, dtype=bool)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = (c.geom1, c.geom2)
            if self._floor_geom in pair:
                other = pair[1] if pair[0] == self._floor_geom else pair[0]
                hit = np.flatnonzero(self._foot_geoms == other)
                if hit.size:
                    contacts[hit[0]] = True
        return contacts

    def _air_time_reward(self, contacts: np.ndarray) -> float:

        total = 0.0
        for i in range(4):
            if contacts[i]:
                if self._foot_air[i] > 0.0:  
                    total += self._foot_air[i] - AIR_TIME_TARGET
                self._foot_air[i] = 0.0
            else:
                self._foot_air[i] += CTRL_DT
        return total

    def _contact_balance_penalty(self, contacts: np.ndarray) -> float:

        self._duty = (1 - DUTY_EMA_ALPHA) * self._duty + DUTY_EMA_ALPHA * contacts
        return float(
            (self._duty[0] - self._duty[1]) ** 2
            + (self._duty[2] - self._duty[3]) ** 2
        )

    

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[7:] += self._rng.uniform(-0.1, 0.1, size=12)
        self.data.qvel[:] = self._rng.uniform(-0.1, 0.1, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)

        self._prev_action = np.zeros(12)
        self._step_count = 0
        self._push_force = np.zeros(3)
        self._push_steps_left = 0
        self._foot_air = np.zeros(4)
        self._duty = np.full(4, 0.5)
        self._next_push_step = int(self._rng.integers(*PUSH_INTERVAL_STEPS))
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = np.clip(
            self._home_ctrl + ACTION_SCALE * action, self._ctrl_lo, self._ctrl_hi
        )

        if self.random_pushes and self._step_count == self._next_push_step:
            angle = self._rng.uniform(0.0, 2.0 * np.pi)
            mag = self._rng.uniform(*PUSH_FORCE_RANGE_N)
            self.queue_push((mag * np.cos(angle), mag * np.sin(angle)), 0.2)
            self._next_push_step += int(self._rng.integers(*PUSH_INTERVAL_STEPS))

        for _ in range(PHYSICS_STEPS_PER_CTRL):
            if self._push_steps_left > 0:
                self.data.xfrc_applied[self._trunk_id, :3] = self._push_force
                self._push_steps_left -= 1
                if self._push_steps_left == 0:
                    self.data.xfrc_applied[self._trunk_id, :3] = 0.0
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        fallen = self._is_fallen()

        gravity, lin_vel, ang_vel = self._body_frame()
        vx_world = self.data.qvel[0]
        torques = self.data.actuator_force
        contacts = self._foot_contacts()
        components = {
            "forward_velocity": REWARD_WEIGHTS["forward_velocity"]
            * float(np.clip(vx_world, -1.0, 1.0)),
            "alive": REWARD_WEIGHTS["alive"] * (0.0 if fallen else 1.0),
            "height": REWARD_WEIGHTS["height"]
            * float((self.data.qpos[2] - TARGET_HEIGHT) ** 2),
            "orientation": REWARD_WEIGHTS["orientation"]
            * float(gravity[0] ** 2 + gravity[1] ** 2),
            "lateral_velocity": REWARD_WEIGHTS["lateral_velocity"]
            * float(lin_vel[1] ** 2),
            "yaw_rate": REWARD_WEIGHTS["yaw_rate"] * float(ang_vel[2] ** 2),
            "abduction_posture": REWARD_WEIGHTS["abduction_posture"]
            * float(np.sum(self.data.qpos[ABDUCTION_QPOS_IDX] ** 2)),
            "air_time": REWARD_WEIGHTS["air_time"] * self._air_time_reward(contacts),
            "torque": REWARD_WEIGHTS["torque"] * float(np.sum(torques**2)),
            "action_rate": REWARD_WEIGHTS["action_rate"]
            * float(np.sum((action - self._prev_action) ** 2)),
            "contact_balance": REWARD_WEIGHTS["contact_balance"]
            * self._contact_balance_penalty(contacts),
        }
        reward = float(sum(components.values()))
        self._prev_action = action

        terminated = fallen
        truncated = self._step_count >= EPISODE_LENGTH
        info = {
            "reward_components": components,
            "vx_world": float(vx_world),
            "trunk_height": float(self.data.qpos[2]),
        }
        return self._get_obs(), reward, terminated, truncated, info

    

    def queue_push(self, force_xy: tuple[float, float], duration_s: float = 0.2):

        self._push_force = np.array([force_xy[0], force_xy[1], 0.0])
        self._push_steps_left = max(1, round(duration_s / self.model.opt.timestep))

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="tracking")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    
    import time

    from gymnasium.utils.env_checker import check_env

    check_env(Go1WalkEnv(), skip_render_check=True)
    print("gymnasium check_env: OK")

    env = Go1WalkEnv(seed=0)
    obs, _ = env.reset(seed=0)
    print(f"obs shape: {obs.shape}, action shape: {env.action_space.shape}")

    n, ep_len, ep_lens = 5000, 0, []
    t0 = time.perf_counter()
    for _ in range(n):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ep_len += 1
        if term or trunc:
            ep_lens.append(ep_len)
            ep_len = 0
            obs, _ = env.reset()
    dt = time.perf_counter() - t0
    print(f"{n} env steps in {dt:.1f} s = {n / dt:,.0f} steps/s single env")
    print(f"random-policy episode lengths: {ep_lens[:10]} (should fall fast)")
