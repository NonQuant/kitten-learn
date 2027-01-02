import pytest

GUARD_IDS = frozenset(f"G{number}" for number in range(1, 19))


def pytest_configure(config):
    config.addinivalue_line("markers", "guard(id): proves one of the guards G1 to G18")


def pytest_collection_modifyitems(items):
    for item in items:
        for marker in item.iter_markers("guard"):
            if len(marker.args) != 1 or marker.args[0] not in GUARD_IDS:
                raise pytest.UsageError(
                    f"{item.nodeid}: guard takes one id from G1 to G18, "
                    f"got {marker.args}"
                )
