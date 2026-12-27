"""Edge cases for parsing and performance-core selection."""
import struct

import pytest

from windows_cpu_topology import parse_cpu_sets, select_performance_cpus


def record(logical, core, efficiency, flags=0, group=0):
    return {"cpu_set_id": logical + 1, "group": group, "logical_cpu": logical,
            "physical_core": core, "cache": 0, "numa": 0,
            "efficiency_class": efficiency, "flags": flags}


def hybrid_records():
    # Two P-cores (efficiency 1), each with an unparked and a parked logical
    # CPU, plus two E-cores (efficiency 0).
    return [record(0, 0, 1), record(1, 0, 1, flags=1),
            record(2, 1, 1), record(3, 1, 1, flags=1),
            record(4, 2, 0), record(5, 3, 0)]


def test_parse_empty_buffer():
    assert parse_cpu_sets(b"") == []


def test_parse_truncated_header():
    with pytest.raises(ValueError, match="Truncated"):
        parse_cpu_sets(b"\x01\x02\x03")


def test_parse_invalid_record_size():
    with pytest.raises(ValueError, match="Invalid CPU-set record size"):
        parse_cpu_sets(struct.pack("<II", 4, 0) + b"\x00" * 8)


def test_select_prefers_unparked_logical_per_p_core():
    selected = select_performance_cpus(hybrid_records(), [0, 1, 2, 3, 4, 5], workers=2)
    assert [r["logical_cpu"] for r in selected] == [0, 2]


def test_select_rejects_homogeneous_system():
    records = [record(0, 0, 0), record(1, 1, 0)]
    with pytest.raises(ValueError, match="does not distinguish"):
        select_performance_cpus(records, [0, 1], workers=1)


def test_select_skips_cpus_reserved_for_another_process():
    records = hybrid_records()
    records[2]["flags"] = 2  # Allocated to another process, not allocated to us.
    records[3]["flags"] = 3
    selected = select_performance_cpus(records, [0, 1, 2, 3, 4, 5], workers=1)
    assert [r["logical_cpu"] for r in selected] == [0]
    with pytest.raises(ValueError, match="Only 1 distinct"):
        select_performance_cpus(records, [0, 1, 2, 3, 4, 5], workers=2)


def test_select_respects_allowed_affinity():
    with pytest.raises(ValueError, match="Only 1 distinct"):
        select_performance_cpus(hybrid_records(), [0, 1], workers=2)
