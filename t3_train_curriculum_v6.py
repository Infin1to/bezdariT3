#!/usr/bin/env python3
























from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from training.t3_pd_env import CTRL_DT
from training.t3_contact_env import ClosedLoopContactEnv

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Stage:
    name: str
    speed_low: float
    speed_high: float
    goal_m: float
    episode_steps: int
    eval_speeds: tuple[float, ...]
    pass_ratio: float
    learning_rate: float


STAGES = (
    Stage('balance', 0.0, 0.0, 0.0, 500, (0.0,), 0.75, 3e-4),
    Stage('crawl', 0.10, 0.16, 0.6, 1000, (0.10, 0.15), 0.625, 2e-4),
    Stage('walk', 0.12, 0.24, 1.5, 1500, (0.15, 0.20), 0.50, 1e-4),
    Stage('distance', 0.15, 0.30, 3.0, 4500, (0.20, 0.30), 0.25, 5e-5),
)


class T3V6Env(ClosedLoopContactEnv):






    def __init__(self, *, stage: Stage, seed: int, obs_noise: float):
        self.stage = stage
        self.x_start = 0.0
        self.y_start = 0.0
        self.best_frontier = 0.0
        self.goal_hold = 0
        self.stall_ema = 0.0
        super().__init__(
            contact_mode='force10', seed=seed,
            fixed_speed=0.0 if stage.name == 'balance' else None,
            speed_min=stage.speed_low if stage.speed_low > 0 else 0.1,
            speed_max=stage.speed_high if stage.speed_high > 0 else 0.1,
            obs_noise_scale=obs_noise, random_pushes=False,
            max_steps=stage.episode_steps,
            kp=60.0, kd=1.0, torque_limit=20.0, slew_rate=4.0,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.x_start = float(self.data.qpos[0])
        self.y_start = float(self.data.qpos[1])
        self.best_frontier = 0.0
        self.goal_hold = 0
        self.stall_ema = 0.0
        return obs, info

    def step(self, action):
        old_x = float(self.data.qpos[0])
        old_action = np.asarray(self._prev_action, dtype=float).copy()
        obs, _old_reward, fell, timeout, info = super().step(action)

        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        z = float(self.data.qpos[2])
        vx = float((x - old_x) / CTRL_DT)
        progress = x - self.x_start
        lateral = y - self.y_start
        g, _, gyro = self._body_frame()
        g = np.asarray(g, dtype=float)
        gyro = np.asarray(gyro, dtype=float)
        
        tilt_rad = math.acos(float(np.clip(-g[2], -1.0, 1.0)))
        tilt_deg = math.degrees(tilt_rad)
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        dq = np.asarray(self.data.qvel[6:18], dtype=float)

        
        base = (
            1.0
            - 2.5 * (tilt_rad / 0.4) ** 2
            - 7.0 * max(0.0, (0.22 - z) / 0.07) ** 2
            - 0.045 * float(np.dot(gyro[:2], gyro[:2]))
            - 0.0008 * float(info['torque_rms']) ** 2
            - 0.009 * float(np.sum((action - old_action) ** 2))
            - 0.3 * abs(lateral)
        )
        if self.stage.name == 'balance':
            
            reward = (base + 1.2
                      - 2.0 * abs(vx)
                      - 0.10 * float(np.mean(np.abs(dq)))
                      - 0.04 * float(np.mean(np.abs(action))))
            reached = False
        else:
            cmd = float(self.target_speed)
            
            
            sigma = 0.10
            tracking = 3.0 * (math.exp(-((vx - cmd) / sigma) ** 2)
                              - math.exp(-(cmd / sigma) ** 2))
            speed_progress = 2.5 * float(np.clip(vx / max(cmd, 0.1), -1.0, 1.0))
            frontier = max(0.0, progress - self.best_frontier)
            self.best_frontier = max(self.best_frontier, progress)
            
            frontier_bonus = 0.5 * float(np.clip(frontier / CTRL_DT, 0.0, 0.6))
            self.stall_ema = 0.98 * self.stall_ema + 0.02 * float(vx)
            stalled = bool(self._step_count >= 150 and self.stall_ema < 0.04)
            reward = base + tracking + speed_progress + frontier_bonus
            if stalled:
                reward -= 1.5
            if progress >= self.stage.goal_m and z >= 0.21 and tilt_deg <= 28.0:
                self.goal_hold += 1
            else:
                self.goal_hold = 0
            
            reached = self.goal_hold >= 10
            if reached:
                reward += 110.0
        if fell:
            reward -= 120.0
        if not math.isfinite(reward):
            raise FloatingPointError('Non-finite V6 reward')
        info.update({
            'v6_reached': bool(reached),
            'v6_fell': bool(fell),
            'v6_progress': float(progress),
            'v6_tilt_deg': float(tilt_deg),
            'v6_lateral': float(lateral),
        })
        return obs, float(reward), bool(fell or reached), bool(timeout), info


def factory(stage: Stage, seed: int, noise: float):
    def _create():
        return T3V6Env(stage=stage, seed=seed, obs_noise=noise)
    return _create


def make_vec(stage: Stage, envs: int, seed: int, noise: float):
    funcs = [factory(stage, seed + i, noise) for i in range(envs)]
    return (SubprocVecEnv(funcs, start_method='spawn') if envs > 1
            else DummyVecEnv(funcs))


def evaluate(model: PPO, norm_file: Path, stage: Stage,
             seeds: list[int], *, smoke: bool = False) -> dict:

    outcomes = []
    horizon = min(stage.episode_steps, 150) if smoke else stage.episode_steps
    for speed in stage.eval_speeds:
        for seed in seeds:
            def _make_eval():
                return ClosedLoopContactEnv(
                    contact_mode='force10', seed=seed, fixed_speed=speed,
                    speed_min=0.1, speed_max=0.1,
                    kp=60, kd=1, torque_limit=20, slew_rate=4,
                    obs_noise_scale=0.0, random_pushes=False, max_steps=horizon,
                )
            base = DummyVecEnv([_make_eval])
            vec = None
            try:
                vec = VecNormalize.load(str(norm_file), base)
                vec.training = False
                vec.norm_reward = False
                vec.seed(seed)
                obs = vec.reset()
                raw = base.envs[0]
                x0 = float(raw.data.qpos[0])
                y0 = float(raw.data.qpos[1])
                last_y = y0
                max_dx = 0.0
                max_tilt = 0.0
                min_z = float(raw.data.qpos[2])
                fell = False
                passed = False
                consecutive_goal = 0
                end_dx = 0.0
                used = 0
                for step in range(1, horizon + 1):
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, done, infos = vec.step(act)
                    i = infos[0]
                    used = step
                    end_dx = float(i['x_world']) - x0
                    max_dx = max(max_dx, end_dx)
                    z = float(i['trunk_height'])
                    min_z = min(min_z, z)
                    if not bool(done[0]):
                        last_y = float(raw.data.qpos[1])
                    gravity, _, _ = raw._body_frame()
                    angle = math.degrees(math.acos(float(np.clip(-gravity[2], -1., 1.))))
                    
                    
                    if bool(i['fallen']):
                        angle = max(angle, 90.0)
                    max_tilt = max(max_tilt, angle)
                    fell |= bool(i['fallen'])
                    if stage.name != 'balance':
                        if end_dx >= stage.goal_m and z >= .21 and angle <= 28:
                            consecutive_goal += 1
                        else:
                            consecutive_goal = 0
                        if consecutive_goal >= 10 and not fell:
                            passed = True
                            break
                    if bool(done[0]):
                        break
                if stage.name == 'balance':
                    passed = (not fell and used >= horizon and
                              min_z >= 0.20 and max_tilt < 30.0 and
                              abs(end_dx) <= 0.35 and
                              abs(last_y - y0) <= 0.35)
                outcomes.append({
                    'speed': speed, 'seed': seed, 'pass': bool(passed),
                    'fell': bool(fell), 'dx_m': round(end_dx, 4),
                    'peak_m': round(max_dx, 4), 'min_z_m': round(min_z, 4),
                    'max_tilt_deg': round(max_tilt, 2), 'steps': used,
                })
            finally:
                if vec is not None:
                    vec.close()
                else:
                    base.close()
    n = len(outcomes)
    passed = sum(r['pass'] for r in outcomes)
    return {
        'stage': stage.name, 'tests': n, 'passes': passed,
        'falls': sum(r['fell'] for r in outcomes),
        'mean_dx_m': round(mean(r['dx_m'] for r in outcomes), 4),
        'mean_peak_m': round(mean(r['peak_m'] for r in outcomes), 4),
        'pass_ratio': passed / n, 'rows': outcomes,
    }


def save_pair(model: PPO, vec: VecNormalize, out: Path, name: str):
    target = out / name
    model.save(str(target))
    vec.save(str(out / (name + '_vecnormalize.pkl')))


def atomic_json(path: Path, data: dict):
    
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def configure_optimizer(model: PPO, stage: Stage):
    lr = float(stage.learning_rate)
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr
    for g in model.policy.optimizer.param_groups:
        g['lr'] = lr
    model.target_kl = 0.02


def preflight(seed: int):
    print('=== PREFLIGHT: 46->12 / finite transitions / force10 contacts ===', flush=True)
    for stage in STAGES:
        env = T3V6Env(stage=stage, seed=seed, obs_noise=0.0)
        try:
            obs, _ = env.reset(seed=seed)
            if obs.shape != (46,) or not np.isfinite(obs).all():
                raise RuntimeError(f'{stage.name}: invalid observation')
            if env.action_space.shape != (12,):
                raise RuntimeError(f'{stage.name}: unexpected action shape')
            obs, reward, terminated, truncated, info = env.step(np.zeros(12))
            if obs.shape != (46,) or not np.isfinite(obs).all() or not math.isfinite(reward):
                raise RuntimeError(f'{stage.name}: invalid step')
            print(f'  {stage.name:9s} target={env.target_speed:.3f} '
                  f'reward={reward:+.4f} obs=46 act=12 OK', flush=True)
        finally:
            env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', default='runs/t3_v6_smoke')
    p.add_argument('--stage-steps', default='1024,1024,1024,1024')
    p.add_argument('--eval-every', type=int, default=1024)
    p.add_argument('--envs', type=int, default=4)
    p.add_argument('--seed', type=int, default=9200)
    p.add_argument('--eval-seeds', default='9301,9302,9303,9304')
    p.add_argument('--smoke', action='store_true', help='Run all stages without success gates; short eval')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--init', choices=('scratch', 'balanced'), default='scratch')
    p.add_argument('--balanced-source', default='runs/t3_balanced_01/block3')
    args = p.parse_args()
    try:
        budgets = [int(v) for v in args.stage_steps.split(',')]
        seeds = [int(v) for v in args.eval_seeds.split(',')]
    except ValueError as exc:
        p.error(f'Bad list: {exc}')
    if (len(budgets) != len(STAGES) or min(budgets) < 1
            or args.envs < 1 or args.eval_every < 1 or len(seeds) < 2
            or set(seeds) & {args.seed + j for j in range(args.envs)}):
        p.error('Need 4 positive budgets, >=2 independent eval seeds, positive envs and eval-every')
    out = (ROOT / args.output).resolve()
    if out == ROOT or out in (ROOT / 'policy', ROOT / 'app'):
        p.error('Choose a dedicated output under runs/')
    state_path = out / 'state.json'
    config = dict(stage_steps=budgets, eval_every=args.eval_every, envs=args.envs,
                  seed=args.seed, eval_seeds=seeds, smoke=args.smoke,
                  init=args.init, balanced_source=args.balanced_source)
    if args.resume:
        if not state_path.is_file():
            p.error(f'Cannot resume: missing {state_path}')
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['config'] != config:
            p.error('Resume config must match original run exactly')
        if state.get('finished') or state.get('blocked'):
            p.error('Run finished/blocked. Do not resume blindly; inspect results first')
    else:
        if out.exists() and any(out.iterdir()):
            p.error('Output directory is not empty; choose a new one or use --resume')
        out.mkdir(parents=True, exist_ok=True)
        state = dict(config=config, stage_idx=0, stage_done=0, total_added=0,
                     evaluations=[], finished=False, blocked=False)
        atomic_json(state_path, state)

    preflight(args.seed + 90000)
    vec = None
    model = None
    try:
        for idx in range(state['stage_idx'], len(STAGES)):
            stage = STAGES[idx]
            done = int(state['stage_done']) if idx == state['stage_idx'] else 0
            remaining = budgets[idx] - done
            print(f'=== STAGE {idx+1}/4 {stage.name}: speed={stage.speed_low:.2f}..'
                  f'{stage.speed_high:.2f} goal={stage.goal_m}m '
                  f'budget_remaining={remaining} steps ===', flush=True)
            if vec is not None:
                vec.close()
                vec = None
            base = make_vec(stage, args.envs, args.seed + 100 * idx, noise=0.15)
            if (out / 'latest.zip').exists():
                vec = VecNormalize.load(str(out / 'latest_vecnormalize.pkl'), base)
                model = PPO.load(str(out / 'latest.zip'), env=vec, device='cpu',
                                 tensorboard_log=str(out / 'tb'))
            elif args.init == 'balanced':
                source = (ROOT / args.balanced_source).resolve()
                ckpt = source.with_suffix('.zip')
                norm = source.parent / (source.name + '_vecnormalize.pkl')
                if not ckpt.is_file() or not norm.is_file():
                    raise FileNotFoundError(f'Missing balanced checkpoint pair: {ckpt}, {norm}')
                vec = VecNormalize.load(str(norm), base)
                model = PPO.load(str(ckpt), env=vec, device='cpu',
                                 tensorboard_log=str(out / 'tb'))
            else:
                vec = VecNormalize(base, norm_obs=True, norm_reward=True, clip_obs=10.0)
                model = PPO('MlpPolicy', vec, seed=args.seed, device='cpu',
                            n_steps=256, batch_size=256, n_epochs=5,
                            learning_rate=stage.learning_rate, ent_coef=0.003,
                            gamma=0.99, gae_lambda=0.95,
                            clip_range=0.2, target_kl=0.02,
                            policy_kwargs={'net_arch': [256, 256]},
                            verbose=0, tensorboard_log=str(out / 'tb'))
            if model.observation_space.shape != (46,) or model.action_space.shape != (12,):
                raise RuntimeError('Policy input/output shape not 46->12')
            vec.training = True
            vec.norm_reward = True
            
            if done == 0:
                vec.ret_rms = RunningMeanStd(shape=())
                vec.returns = np.zeros(args.envs, dtype=np.float64)
            model._last_obs = vec.reset()
            model._last_episode_starts = np.ones(args.envs, dtype=bool)
            configure_optimizer(model, stage)

            while remaining > 0:
                
                chunk = min(remaining, args.eval_every)
                before = model.num_timesteps
                model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                            tb_log_name='T3_V6', progress_bar=False)
                added = model.num_timesteps - before
                done += added
                remaining = budgets[idx] - done
                save_pair(model, vec, out, 'latest')
                state.update(stage_idx=idx, stage_done=done,
                             total_added=state['total_added'] + added)
                atomic_json(state_path, state)
                print(f'STAGE {stage.name} actual={done}/{budgets[idx]}, '
                      f'added={added}, total_added={state["total_added"]}', flush=True)

                stat = evaluate(model, out / 'latest_vecnormalize.pkl', stage,
                                seeds, smoke=args.smoke)
                stat.update(stage_training_steps=done, total_added=state['total_added'])
                print(f'EVAL {stage.name}: passes={stat["passes"]}/{stat["tests"]} '
                      f'falls={stat["falls"]}/{stat["tests"]} '
                      f'mean_dx={stat["mean_dx_m"]:.3f}m '
                      f'peak={stat["mean_peak_m"]:.3f}m', flush=True)
                state['evaluations'].append(stat)
                atomic_json(out / 'evaluations.json', {'runs': state['evaluations']})
                save_pair(model, vec, out, f'{stage.name}_latest')
                passed_gate = (not args.smoke and stat['pass_ratio'] >= stage.pass_ratio)
                
                prior = [e for e in state['evaluations']
                         if e['stage'] == stage.name and 'rank' in e]
                rank = (stat['passes'], -stat['falls'], stat['mean_dx_m'])
                best_rank = max((tuple(e['rank']) for e in prior), default=None)
                stat['rank'] = list(rank)
                if best_rank is None or rank > best_rank:
                    save_pair(model, vec, out, f'{stage.name}_best')
                    print('  BEST CHECKPOINT UPDATED:', stage.name, flush=True)
                atomic_json(out / 'evaluations.json', {'runs': state['evaluations']})
                atomic_json(state_path, state)
                if passed_gate:
                    print(f'GATE PASSED: {stage.name}; advancing.', flush=True)
                    break

            if args.smoke:
                print('SMOKE: gate bypassed, checking next stage.', flush=True)
            elif state['evaluations'][-1]['pass_ratio'] < stage.pass_ratio:
                state['blocked'] = True
                state['block_reason'] = f'Stage {stage.name} did not meet gate {stage.pass_ratio:.0%}'
                atomic_json(state_path, state)
                print('GATE FAILED:', state['block_reason'], flush=True)
                print('Do not waste further steps on the next stage without a new hypothesis.', flush=True)
                return
            state['stage_idx'] = idx+1
            state['stage_done'] = 0
            atomic_json(state_path, state)
        state['finished'] = True
        atomic_json(state_path, state)
        print('ALL STAGES FINISHED; this is NOT official success.', flush=True)
        print('Run independent full 90s eval and then official ROS+MuJoCo tests.', flush=True)
    finally:
        if vec is not None:
            vec.close()


if __name__ == '__main__':
    main()
