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
    covered = [f'@pytest.mark.guard("G{number}")' for number in range(1, 19)]
    covered[4] = '# @pytest.mark.guard("G5")'
    assert unproven_guards(["\n".join(covered)]) == ["G5"]


def test_the_guards_reference_names_a_marked_test_for_every_guard():
    reference = (Path(__file__).parents[2] / "docs" / "GUARDS.md").read_text()
    rows = re.findall(r"^\| (G\d+) \|.*`(\w+\.py)::(\w+)` \|$", reference, re.M)
    assert {guard for guard, _, _ in rows} == GUARD_IDS
    for guard, file, name in rows:
        source = Path(__file__).with_name(file).read_text()
        marked = rf'guard\("{guard}"\)\n(?:(?!def ).*\n)*?def {name}\('
        assert re.search(marked, source), f"{guard}: {file}::{name}"
