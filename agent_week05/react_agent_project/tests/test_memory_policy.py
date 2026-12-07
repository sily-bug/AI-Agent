
import pytest

from agent.fact_memory import (
    FactMemoryStore,
    MemoryConflictError,
)


def test_memory_update_and_persistence(tmp_path):
    path = tmp_path / "facts.json"
    store = FactMemoryStore(path)

    first = store.upsert(
        "U1", "current_ticket", "T1008",
        source="user_confirmed",
        expected_version=0,
    )
    assert first["version"] == 1

    second = store.upsert(
        "U1", "current_ticket", "T2005",
        source="user_confirmed",
        expected_version=1,
    )
    assert second["version"] == 2

    # 重新创建对象，模拟从文件恢复记忆
    reloaded = FactMemoryStore(path)
    assert reloaded.get(
        "U1", "current_ticket"
    )["value"] == "T2005"


def test_stale_memory_update_rejected(tmp_path):
    store = FactMemoryStore(tmp_path / "facts.json")

    store.upsert(
        "U1", "current_ticket", "T1008",
        source="user_confirmed",
        expected_version=0,
    )

    with pytest.raises(MemoryConflictError):
        store.upsert(
            "U1", "current_ticket", "T2005",
            source="user_confirmed",
            expected_version=0,
        )

    assert store.get(
        "U1", "current_ticket"
    )["value"] == "T1008"


def test_memory_isolation(tmp_path):
    store = FactMemoryStore(tmp_path / "facts.json")

    store.upsert(
        "U1", "current_ticket", "T1008",
        source="user_confirmed",
        expected_version=0,
    )

    assert store.get(
        "U2", "current_ticket"
    ) is None


def test_unverified_memory_rejected(tmp_path):
    store = FactMemoryStore(tmp_path / "facts.json")

    with pytest.raises(ValueError):
        store.upsert(
            "U1", "current_ticket", "T1008",
            source="model_inferred",
            expected_version=0,
        )

    assert store.get(
        "U1", "current_ticket"
    ) is None


def test_duplicate_memory_update_is_idempotent(tmp_path):
    store = FactMemoryStore(tmp_path / "facts.json")

    first = store.upsert(
        "U1", "current_ticket", "T1008",
        source="user_confirmed",
        expected_version=0,
    )

    repeated = store.upsert(
        "U1", "current_ticket", "T1008",
        source="user_confirmed",
        expected_version=0,
    )

    assert first == repeated
    assert repeated["version"] == 1
