import math
import mujoco
import numpy as np
from training.t3_pd_env import T3PDEnv

LEG_ORDER = ('FR', 'FL', 'RR', 'RL')


class ContactParityEnv(T3PDEnv):
    def __init__(self, *args, **kwargs):
        self.shadow_vx = 0.0
        self.observation_count = 0
        self.mask_differences = 0
        self.false_negative = 0
        self.false_positive = 0
        self.any_difference = 0
        self.vx_difference_total = 0.0
        self.vx_difference_max = 0.0
        self.train_contact_count = 0
        self.official_contact_count = 0
        self.weak_contact_samples = 0
        self._organizer_calves = None
        super().__init__(*args, **kwargs)
        ids = []
        for leg in LEG_ORDER:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f'{leg}_calf')
            if bid < 0:
                raise RuntimeError(f'Missing organizer-style calf body: {leg}_calf')
            geoms = {int(g) for g in range(self.model.ngeom)
                     if int(self.model.geom_bodyid[g]) == bid}
            if not geoms:
                raise RuntimeError(f'No calf geoms for {leg}')
            ids.append(geoms)
        self._organizer_calves = ids

    def _organizer_foot_force(self) -> np.ndarray:

        result = [0, 0, 0, 0]
        f6 = np.zeros(6, dtype=float)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for leg, geoms in enumerate(self._organizer_calves):
                for a, b in ((int(c.geom1), int(c.geom2)),
                             (int(c.geom2), int(c.geom1))):
                    if a in geoms and int(self.model.geom_bodyid[b]) == 0:
                        mujoco.mj_contactForce(self.model, self.data, i, f6)
                        result[leg] += int(abs(f6[0]))
        return np.asarray(result, dtype=np.int64)

    @staticmethod
    def _update_vx(previous: float, q, dq, contacts) -> float:
        guesses = []
        for j, contact in enumerate(contacts):
            if not contact:
                continue
            k = 3*j
            th, kn = float(q[k+1]), float(q[k+2])
            dth, dkn = float(dq[k+1]), float(dq[k+2])
            foot_vx = (-0.213*math.cos(th)*dth
                       -0.213*math.cos(th+kn)*(dth+dkn))
            guesses.append(-foot_vx)
        if not guesses:
            return previous*0.98
        return float(np.clip(0.7*previous+0.3*np.median(guesses), -3.0, 3.0))

    def _estimate_vx(self, q, dq):
        
        training_vx = super()._estimate_vx(q, dq)
        if self._organizer_calves is None:
            return training_vx  
        raw_contacts = np.asarray(self._foot_contacts(), dtype=bool)
        forces = self._organizer_foot_force()
        ros_contacts = forces >= 10
        mismatch = raw_contacts ^ ros_contacts
        self.observation_count += 1
        self.mask_differences += int(np.count_nonzero(mismatch))
        self.any_difference += int(np.any(mismatch))
        self.false_negative += int(np.count_nonzero(raw_contacts & ~ros_contacts))
        self.false_positive += int(np.count_nonzero(~raw_contacts & ros_contacts))
        self.train_contact_count += int(raw_contacts.sum())
        self.official_contact_count += int(ros_contacts.sum())
        self.weak_contact_samples += int(np.count_nonzero(raw_contacts & (forces < 10)))
        self.shadow_vx = self._update_vx(self.shadow_vx, q, dq, ros_contacts)
        delta = abs(training_vx-self.shadow_vx)
        self.vx_difference_total += delta
        self.vx_difference_max = max(self.vx_difference_max, delta)
        return training_vx

    def reset(self, *args, **kwargs):
        
        
        self.shadow_vx = 0.0
        return super().reset(*args, **kwargs)


class ClosedLoopContactEnv(ContactParityEnv):
    def __init__(self, *, contact_mode: str, **kwargs):
        if contact_mode not in ('raw', 'force10'):
            raise ValueError('Expected raw or force10')
        self.contact_mode = contact_mode
        super().__init__(**kwargs)

    def _estimate_vx(self, q, dq):
        raw_velocity = super()._estimate_vx(q, dq)
        if self.contact_mode == 'force10' and self._organizer_calves is not None:
            return float(self.shadow_vx)
        return raw_velocity
