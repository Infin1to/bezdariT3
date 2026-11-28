
import math
import statistics
from app.config import HIGH, HOME, LOW, SET


def finite(values):
    return all(math.isfinite(float(x)) for x in values)


def clamp(x, lo, hi):
    return max(lo, min(hi, float(x)))


def quat_gravity(q):
    
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w*w + x*x + y*y + z*z)
    if n < 0.5 or not math.isfinite(n):
        raise ValueError('bad quaternion')
    w, x, y, z = w/n, x/n, y/n, z/n
    return (-2*(x*z - w*y), -2*(y*z + w*x), 2*(x*x+y*y)-1)


def estimate_body_vx(q, dq, foot_force, prev=0.0):
    
    
    guesses = []
    thigh = 0.213
    calf = 0.213
    for j in range(4):
        k = 3*j
        f = float(foot_force[j])
        if f < 10.0:
            continue
        hip_theta = float(q[k+1])
        knee_theta = float(q[k+2])
        ht = float(dq[k+1])
        kt = float(dq[k+2])
        foot_vx = (-thigh*math.cos(hip_theta)*ht
                   -calf*math.cos(hip_theta+knee_theta)*(ht+kt))
        guesses.append(-foot_vx)
    if not guesses:
        return prev * 0.98
    return clamp(0.7*prev + 0.3*statistics.median(guesses), -3.0, 3.0)


def build_observation(gravity, vx, gyro, q, dq, last_action):
    assert len(q) == len(dq) == len(last_action) == 12
    
    return [*gravity, vx, 0.0, 0.0, *gyro,
            *(q[i]-HOME[i] for i in range(12)), *dq, *last_action]


def action_targets(action, command_speed):
    if len(action) != 12 or not finite(action):
        raise ValueError('invalid policy output')
    
    
    factor = 1.0
    return [clamp(HOME[i] + factor*SET.action_scale*clamp(action[i], -1, 1), LOW[i], HIGH[i])
            for i in range(12)]


def safe_target(target, measured, prev, dt, max_delta_rate=SET.slew_rate):
    if not finite((target, measured, prev, dt)) or dt <= 0:
        raise ValueError('nonfinite safety data')
    change = max_delta_rate*dt
    return clamp(clamp(target, prev-change, prev+change),
                 max(measured-0.5, -math.pi), min(measured+0.5, math.pi))


def safe_joint(i, target, measured, vel, prev_target, dt, kp=SET.kp, kd=SET.kd, tau=0.0):
    if not 0 <= i < 12 or not finite((target, measured, vel, prev_target, dt, kp, kd, tau)):
        raise ValueError('invalid safety input')
    target = safe_target(clamp(target, LOW[i], HIGH[i]), measured, prev_target, dt)
    kp = clamp(kp, 0.0, SET.max_kp)
    kd = clamp(kd, 0.0, SET.max_kd)
    tau = clamp(tau, -SET.torque_limit, SET.torque_limit)
    demand = kp*(target-measured) - kd*vel + tau
    
    if abs(demand) > SET.torque_limit:
        factor = SET.torque_limit / abs(demand)
        kp *= factor
        kd *= factor
        tau *= factor
    return target, kp, kd, tau
