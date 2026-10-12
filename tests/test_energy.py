import torch

from ssha.energy import EnergyMeter


def test_energy_meter_counts_match():
    m = EnergyMeter(pJ_ac=1.0, pJ_mem=0.1)
    sv = torch.tensor([1.0, 0.0, 1.0, 0.0])
    se = torch.tensor([1.0, 0.0])
    sve = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    m.record(sv, se, sve, 4)
    r = m.report()
    assert r["spikes_v"] == 2.0
    assert r["spikes_e"] == 1.0
    assert r["spikes_ve"] == 2.0
    assert r["ops"] == 2.0 * 4 * 2


def test_energy_monotonic_in_spikes():
    m1, m2 = EnergyMeter(), EnergyMeter()
    m1.record(torch.zeros(8), torch.zeros(4), torch.zeros(8, 4), 4)
    m2.record(torch.ones(8), torch.zeros(4), torch.zeros(8, 4), 4)
    assert m2.report()["pJ"] > m1.report()["pJ"]


def test_energy_report_is_deterministic():
    def run():
        torch.manual_seed(0)
        m = EnergyMeter()
        sv = (torch.rand(16) > 0.5).float()
        se = (torch.rand(8) > 0.5).float()
        sve = (torch.rand(16, 8) > 0.5).float()
        m.record(sv, se, sve, 8)
        return m.report()["pJ"]
    assert run() == run()


def test_energy_meter_reset():
    m = EnergyMeter()
    m.record(torch.ones(4), torch.ones(2), torch.ones(4, 2), 4)
    _ = m.report()
    m.reset()
    assert m.n_sv == m.n_se == m.n_sve == m.ops == 0
