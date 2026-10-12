import pytest
import torch

from ssha.model import SSHAModel


@pytest.fixture(autouse=True)
def set_seed():
    torch.manual_seed(0)
    yield


@pytest.fixture
def small_cfg():
    return dict(N=16, M=8, dim=12, T=4, num_classes=3)


@pytest.fixture
def model(small_cfg):
    return SSHAModel(
        dim=small_cfg["dim"], N=small_cfg["N"], M=small_cfg["M"],
        num_classes=small_cfg["num_classes"], T=small_cfg["T"],
    )


@pytest.fixture
def x_seq(small_cfg):
    return torch.randn(small_cfg["T"], small_cfg["N"], small_cfg["dim"])
