import struct
import pytest
from windows_cpu_topology import parse_cpu_sets, select_performance_cpus


def topology() -> list[dict[str, int]]:
    return [{"group": 0, "logical_cpu": i, "physical_core": i // 2 if i < 12 else i,
             "efficiency_class": int(i < 12), "flags": int(i % 2 == 0)} for i in range(20)]


def test_cpu_parser_handles_variable_sizes_and_unknown_record_types() -> None:
    record = struct.pack("<IIIHBBBBBBIQ", 40, 0, 100, 0, 5, 4, 0, 0, 1, 0, 0, 0) + b"extended"
    parsed = parse_cpu_sets(struct.pack("<II", 8, 42) + record)
    assert len(parsed) == 1
    assert parsed[0]["logical_cpu"] == 5 and parsed[0]["physical_core"] == 4
    assert parsed[0]["efficiency_class"] == 1


@pytest.mark.parametrize("data", [b"x", struct.pack("<II", 0, 0), struct.pack("<II", 40, 0),
                                  struct.pack("<II", 8, 0)])
def test_cpu_parser_rejects_truncated_or_invalid_records(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_cpu_sets(data)


def test_six_workers_use_distinct_fast_physical_cores_and_prefer_unparked_siblings() -> None:
    selected = select_performance_cpus(topology(), list(range(20)), 6)
    assert [r["logical_cpu"] for r in selected] == [1, 3, 5, 7, 9, 11]
    assert len({(r["group"], r["physical_core"]) for r in selected}) == 6
    assert {r["efficiency_class"] for r in selected} == {1}


def test_cpu_selection_respects_process_affinity_and_external_reservations() -> None:
    records = topology()
    records[1]["flags"] = 2
    selected = select_performance_cpus(records, list(range(20)), 6)
    assert selected[0]["logical_cpu"] == 0
    with pytest.raises(ValueError, match="Only 5"):
        select_performance_cpus(records, list(range(2, 20)), 6)
    with pytest.raises(ValueError, match="Only 6"):
        select_performance_cpus(records, list(range(20)), 7)
    for record in records:
        record["efficiency_class"] = 0
    with pytest.raises(ValueError, match="do not guess"):
        select_performance_cpus(records, list(range(20)), 6)
