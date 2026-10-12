"""能耗计量：按 Loihi 量级 pJ/spike 建模。"""


class EnergyMeter:
    def __init__(self, pJ_ac=1.0, pJ_mem=0.1):
        self.pJ_ac, self.pJ_mem = pJ_ac, pJ_mem
        self.reset()

    def reset(self):
        self.n_sv = 0.0
        self.n_se = 0.0
        self.n_sve = 0.0
        self.ops = 0.0

    def record(self, sv, se, sve, d):
        self.n_sv += float(sv.sum())
        self.n_se += float(se.sum())
        self.n_sve += float(sve.sum())
        self.ops += float(sv.sum()) * d * 2

    def report(self):
        pj = self.n_sv * self.pJ_ac + self.n_sve * self.pJ_ac + self.ops * self.pJ_mem
        return dict(spikes_v=self.n_sv, spikes_e=self.n_se,
                    spikes_ve=self.n_sve, ops=self.ops, pJ=pj)
