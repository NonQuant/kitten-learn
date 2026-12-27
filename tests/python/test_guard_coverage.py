import re
from pathlib import Path

from conftest import GUARD_IDS

# Read from the sources, not the collected items, so that running a part of the
# suite does not look like missing guards.
MARKER = re.compile(r'^@pytest\.mark\.guard\("(G\d+)"\)', re.MULTILINE)


def unproven_guards(sources):
    proven = {guard for source in sources for guard in MARKER.findall(source)}
    return sorted(GUARD_IDS - proven, key=lambda guard: int(guard[1:]))


def test_every_guard_has_a_test():
    tests = Path(__file__).parent.glob("test_*.py")
    assert unproven_guards(path.read_text() for path in tests) == []


def test_a_guard_without_a_test_is_reported():
    covered = [f'@pytest.mark.guard("G{number}")' for number in range(1, 18)]
    covered[4] = '# @pytest.mark.guard("G5")'
    assert unproven_guards(["\n".join(covered)]) == ["G5"]
