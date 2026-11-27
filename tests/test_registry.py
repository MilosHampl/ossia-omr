import json
from pathlib import Path

from omr_engine import registry


def test_every_engine_has_licences_and_flags():
    for e in registry.ENGINES:
        assert e.codeLicence and e.weightsLicence, e.id
        assert isinstance(e.commercialOk, bool) and isinstance(e.personalOnly, bool)
        assert e.sizeMB >= 0 and e.runtime
        if e.personalOnly:
            assert not e.commercialOk, f"{e.id}: personal-only engines cannot be commercialOk"
        if e.status == "skipped":
            assert e.skipReason


def test_agpl_engines_are_personal_only():
    for e in registry.ENGINES:
        if "AGPL" in e.codeLicence or "GPL" in e.weightsLicence:
            assert e.personalOnly and not e.commercialOk, e.id


def test_default_order_is_commercial_safe_and_within_budget():
    for eid in registry.DEFAULT_ORDER:
        e = registry.BY_ID[eid]
        assert e.commercialOk and not e.personalOnly
    assert sum(registry.BY_ID[i].sizeMB for i in registry.auto_order(True) if registry.BY_ID[i].status == "available") <= 2500
    assert all(registry.BY_ID[i].commercialOk for i in registry.auto_order(False))


def test_registry_json_is_in_sync():
    dump = json.loads((Path(__file__).resolve().parents[1] / "registry.json").read_text())
    assert dump["engines"] == registry.as_json()


def test_auto_order_tries_audiveris_first_then_homr():
    """The benchmark: Audiveris reads clean and scanned pages better; homr is the fallback for photos."""
    order = registry.auto_order(True)
    assert order[:2] == ["audiveris", "homr"]
    assert order[-1] == "oemer"
    assert registry.auto_order(False) == ["oemer"]
