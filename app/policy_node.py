import math
import os
import sys
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from unitree_go.msg import LowState, LowCmd
from app.config import HOME, SET
from app.control import (build_observation, action_targets, estimate_body_vx,
                         finite, quat_gravity, clamp)


class PolicyNode(Node):
    def __init__(self):
        super().__init__('go1_t3_policy')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.sess = ort.InferenceSession('/opt/go1/policy/go1_policy.onnx',
                                         providers=['CPUExecutionProvider'])
        inp = self.sess.get_inputs()[0]
        out = self.sess.get_outputs()[0]
        if len(inp.shape) != 2 or inp.shape[-1] not in (45, 46) or out.shape[-1] != 12:
            raise ValueError('Expected 45/46 policy inputs and 12 outputs')
        self.obs_dim = inp.shape[-1]
        self.input_name = inp.name
        self.output_name = out.name
        self.lowstate = None
        self.state_ns = None
        self.command_speed = 0.0
        self.command_ns = None
        self.last_action = [0.0]*12
        self.vx = 0.0
        self.last_step_ns = None
        self.pub = self.create_publisher(LowCmd, '/lowcmd_bare', 10)
        self.create_subscription(LowState, '/lowstate', self.on_state, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self.on_command, 10)
        self.create_timer(SET.policy_dt, self.tick)

    def now_ns(self):
        return self.get_clock().now().nanoseconds

    def on_state(self, msg):
        self.lowstate = msg
        self.state_ns = self.now_ns()

    def on_command(self, msg):
        v = float(msg.linear.x)
        if math.isfinite(v):
            self.command_speed = clamp(v, 0.0, SET.speed_limit)
            self.command_ns = self.now_ns()

    def tick(self):
        now = self.now_ns()
        if self.lowstate is None or self.state_ns is None:
            return
        if now < self.state_ns or (now-self.state_ns)*1e-9 > SET.state_timeout:
            return
        if self.last_step_ns is not None and now < self.last_step_ns:
            self.last_action = [0.0]*12
            self.vx = 0.0
        self.last_step_ns = now
        state = self.lowstate
        q = [float(state.motor_state[i].q) for i in range(12)]
        dq = [float(state.motor_state[i].dq) for i in range(12)]
        if not finite(q+dq):
            return
        speed = (
            self.command_speed
            if self.command_ns is not None
            and now >= self.command_ns
            and (now - self.command_ns) * 1e-9 <= SET.cmd_timeout
            else 0.0
        )
        if speed <= 0.0:
            targets = HOME
            self.last_action = [0.0]*12
        else:
            try:
                imu = state.imu_state
                gravity = quat_gravity(imu.quaternion)
                self.vx = estimate_body_vx(q, dq, state.foot_force, self.vx)
                observation = build_observation(gravity, self.vx, imu.gyroscope,
                                                q, dq, self.last_action)
                if self.obs_dim == 46:
                    observation.append(speed/0.6)
                if len(observation) != self.obs_dim or not finite(observation):
                    return
                output = self.sess.run([self.output_name],
                        {self.input_name: np.asarray(observation, dtype=np.float32)[None, :]})[0]
                action = np.asarray(output, dtype=np.float64).reshape(-1)
                targets = action_targets(action, speed)
                self.last_action = [clamp(x, -1.0, 1.0) for x in action]
            except (ValueError, RuntimeError) as exc:
                self.get_logger().error(str(exc))
                return
        msg = LowCmd()
        for i in range(12):
            c = msg.motor_cmd[i]
            c.mode = 0x0A
            c.q = float(targets[i])
            c.dq = 0.0
            c.tau = 0.0
            c.kp = SET.kp
            c.kd = SET.kd
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
