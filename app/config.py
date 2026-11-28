from dataclasses import dataclass



HOME = (0.0, 0.9, -1.8) * 4
LOW = (-1.0, -0.9, -2.8) * 4
HIGH = (1.0, 2.5, -0.5) * 4


@dataclass(frozen=True)
class Settings:
    policy_dt: float = 0.02
    safety_dt: float = 0.005
    desired_speed: float = 0.2
    action_scale: float = 0.3
    kp: float = 60.0
    kd: float = 1.0
    max_kp: float = 60.0
    max_kd: float = 3.0
    torque_limit: float = 20.0
    slew_rate: float = 4.0
    state_timeout: float = 0.25
    cmd_timeout: float = 0.20
    speed_limit: float = 0.6


SET = Settings()
