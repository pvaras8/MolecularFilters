from copy import deepcopy

import pytest

from filters.config import load_config


@pytest.fixture
def config_no_models():
    config = deepcopy(load_config())
    config["filters"]["toxicity"] = False
    config["filters"]["chemist"] = False
    config["filters"]["docking"] = False
    return config
