import time
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from unitree_go.msg import LowState, LowCmd
from app.config import HOME, SET
from app.control import finite, safe_joint


class SafetyNode(Node):
    def __init__(self):
        super().__init__('go1_t3_safety')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.state = None
        self.state_ns = None
        self.bare = None
        self.bare_ns = None
        self.last_q = list(HOME)
        self.last_ns = None
        self.create_subscription(LowState, '/lowstate', self.on_state, qos_profile_sensor_data)
        self.create_subscription(LowCmd, '/lowcmd_bare', self.on_bare, 10)
        self.pub = self.create_publisher(LowCmd, '/lowcmd', 10)
        self._safety_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(SET.safety_dt, self.tick, clock=self._safety_clock)

    def now_ns(self):
        return time.monotonic_ns()

    def on_state(self, message):
        self.state = message
        self.state_ns = self.now_ns()

    def on_bare(self, message):
        self.bare = message
        self.bare_ns = self.now_ns()

    def tick(self):
        now = self.now_ns()
        if self.state is None or self.state_ns is None:
            return
        if now < self.state_ns or (now-self.state_ns)*1e-9 > SET.state_timeout:
            return
        measured = [float(self.state.motor_state[i].q) for i in range(12)]
        vel = [float(self.state.motor_state[i].dq) for i in range(12)]
        if not finite(measured+vel):
            return
        dt = SET.safety_dt if self.last_ns is None or now <= self.last_ns else min(
            (now-self.last_ns)*1e-9, 0.05)
        if self.last_ns is not None and now < self.last_ns:
            self.last_q = list(HOME)
        self.last_ns = now
        active = (self.bare is not None and self.bare_ns is not None and
                  now >= self.bare_ns and (now-self.bare_ns)*1e-9 < SET.cmd_timeout)
        safe = LowCmd()
        safe.head = [0xFE, 0xEF]
        safe.level_flag = 0xFF
        for i in range(12):
            request = self.bare.motor_cmd[i] if active else None
            target = float(request.q) if request is not None else HOME[i]
            kp = float(request.kp) if request is not None else SET.kp
            kd = float(request.kd) if request is not None else SET.kd
            tau = float(request.tau) if request is not None else 0.0
            try:
                target, kp, kd, tau = safe_joint(i, target, measured[i], vel[i],
                                                 self.last_q[i], dt, kp, kd, tau)
            except ValueError:
                return
            self.last_q[i] = target
            cmd = safe.motor_cmd[i]
            cmd.mode = 0x0A
            cmd.q = float(target)
            cmd.dq = 0.0
            cmd.tau = float(tau)
            cmd.kp = float(kp)
            cmd.kd = float(kd)
        self.pub.publish(safe)


def main():
    rclpy.init()
    node = SafetyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
