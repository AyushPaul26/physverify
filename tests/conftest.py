import os

import pytest

pytest_plugins = ["pytester"]


def pytest_collection_modifyitems(config, items):
    """Tests marked `slow` run only with PHYSVERIFY_SLOW=1 (the weekly workflow sets it)."""
    if os.environ.get("PHYSVERIFY_SLOW"):
        return
    skip = pytest.mark.skip(reason="slow; set PHYSVERIFY_SLOW=1 to run it")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
