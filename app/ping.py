import json
import os
import sys


def main():
    ready = (os.path.isfile('/opt/go1/policy/go1_policy.onnx')
             and os.path.getsize('/opt/go1/policy/go1_policy.onnx') > 0
             and os.path.isfile('/opt/go1/policy/T3_READY'))
    data = {
        'protocol_version': '1.0',
        'supported_tasks': ['T3'] if ready else [],
        'self_trained_rl': True,
        'preferred_speed_mps': 0.3 if ready else None,
    }
    sys.stdout.write(json.dumps(data, separators=(',', ':')) + '\n')
    sys.stdout.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
