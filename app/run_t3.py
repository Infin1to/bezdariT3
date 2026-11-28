import os
import signal
import subprocess
import sys
import time


def main():
    policy_path = '/opt/go1/policy/go1_policy.onnx'
    if not os.path.isfile(policy_path):
        print('Не найдена RL-модель в образе', file=sys.stderr)
        return 2
    children = []
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for script in ('safety_node.py', 'policy_node.py'):
            children.append(subprocess.Popen([sys.executable, '/opt/go1/app/' + script]))
        while not stopping:
            for child in children:
                code = child.poll()
                if code is not None:
                    print('ROS-узел завершился:', code, file=sys.stderr)
                    return code or 1
            time.sleep(0.2)
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == '__main__':
    raise SystemExit(main())
