"""Synthetic host-side candidate review across two independent kinds of changes."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from benchmarks.harnessbench.candidate_review import Context, capture, review
from rosclaw.contracts.common import fact_digest
from rosclaw.knowledge.facade import KnowledgeFacade
from tests.knowledge.conftest import make_reference_pack


@pytest.fixture
def case():
    packs = {
        str(i): make_reference_pack().model_copy(update={"reference_pack_id": str(i)})
        for i in range(3)
    }
    facade = KnowledgeFacade(SimpleNamespace(know=SimpleNamespace(get_reference_pack=packs.get)))
    context = Context(
        scope="site/A",
        subjects=("pump", "line"),
        assumptions={"time_role": "peak", "scenario": "hot"},
        checker_digest=fact_digest({"checker": "1"}),
        required={"guard": ("0", "1"), "flow": ("1", "2"), "note": ("0",)},
    )
    old = {"guard": "PASS", "flow": "FAIL", "note": "FAIL"}
    new = old | {"flow": "PASS"}
    return SimpleNamespace(packs=packs, facade=facade, context=context, old=old, new=new)


def compare(s, *, revision=b"revision", **changes):
    def record(content, checks):
        return capture(
            s.facade, s.context, content, lambda *_: checks, checked_at=10, expires_at=20
        )

    a = record(b"draft", s.old)
    b = record(revision, s.new)
    args = {
        "context": s.context,
        "original": a,
        "candidate": b,
        "trusted": (a.digest(), b.digest()),
        "original_bytes": b"draft",
        "candidate_bytes": revision,
        "clock": lambda: 11,
    }
    args.update(changes)
    return review(s.facade, **args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scope", "site/B"),
        ("assumptions", {"time_role": "mean", "scenario": "hot"}),
        ("subjects", ("line",)),
        ("checker_digest", "a" * 64),
        ("required", {"guard": ("0",), "flow": ("1", "2"), "note": ("0",)}),
    ],
)
def test_same_values_cannot_transfer_between_contexts(case, field, value):
    changed = replace(case.context, **{field: value})
    assert compare(case, context=changed).reason == "context_changed"


def test_reordering_does_not_change_meaning_and_cannot_change_candidate(case):
    other = replace(
        case.context,
        subjects=("line", "pump"),
        required=case.context.required | {"guard": ("1", "0", "1")},
        assumptions={"scenario": "hot", "time_role": "peak"},
    )
    verdict = compare(case, context=other)
    assert verdict.reason == "partial_repair" and verdict.improved == ("flow",)
    assert verdict.remaining == ("note",)
    assert compare(case, candidate_bytes=b"other").reason == "artifact_changed"
    assert compare(case, original_bytes=b"revision").reason == "artifact_changed"


@pytest.mark.parametrize("which", ["original", "candidate"])
def test_outcome_and_expiry_are_bound_to_independently_retained_snapshot(case, which):
    record = capture(
        case.facade,
        case.context,
        b"revision" if which == "candidate" else b"draft",
        lambda *_: case.new if which == "candidate" else case.old,
        checked_at=10,
        expires_at=20,
    )
    for changed in (replace(record, checks=(("guard", "PASS"),)), replace(record, expires_at=25)):
        assert compare(case, **{which: changed}).reason == "record_changed"


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "source_missing"),
        ("revision", "source_changed"),
        ("budget", "source_changed"),
        ("stale", "source_stale"),
        ("timeout", "source_unavailable"),
    ],
)
def test_recheck_only_reports_affected_checks(case, fault, reason):
    original = capture(
        case.facade, case.context, b"draft", lambda *_: case.old, checked_at=10, expires_at=20
    )
    candidate = capture(
        case.facade, case.context, b"revision", lambda *_: case.new, checked_at=10, expires_at=20
    )
    if fault == "missing":
        del case.packs["1"]
    elif fault == "budget":
        case.packs["1"].token_budget -= 1
    elif fault == "revision":
        case.packs["1"].items[0].evidence_refs[0].snapshot_id = "new"
    elif fault == "stale":
        case.packs["1"] = case.packs["1"].model_copy(update={"stale": True})
    else:

        def read(k):
            if k == "1":
                raise TimeoutError
            return case.packs[k]

        case.facade.manager.know.get_reference_pack = read
    verdict = review(
        case.facade,
        case.context,
        original,
        candidate,
        trusted=(original.digest(), candidate.digest()),
        original_bytes=b"draft",
        candidate_bytes=b"revision",
        clock=lambda: 11,
    )
    assert verdict.reason == reason and verdict.affected == ("flow", "guard")
    assert verdict.source == "1" and not verdict.improved


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"note": "PASS"}, "repaired"),
        ({"guard": "FAIL", "note": "PASS"}, "regression"),
        ({"flow": "TIMEOUT"}, "incomplete"),
        ({"flow": "UNKNOWN"}, "incomplete"),
        ({"flow": "FAIL"}, "unchanged"),
    ],
)
def test_never_promote_on_net_score_alone(case, change, reason):
    case.new.update(change)
    assert compare(case).reason == reason


def test_missing_keys_and_stale_clocks(case):
    assert compare(case, clock=lambda: 9).reason == "outside_window"
    assert compare(case, clock=lambda: 20).reason == "outside_window"
    del case.new["note"]
    assert compare(case).reason == "incomplete"


def test_draft_and_candidate_need_the_same_source_versions(case):
    a = capture(
        case.facade, case.context, b"draft", lambda *_: case.old, checked_at=10, expires_at=20
    )
    case.packs["0"].items[0].source_version = "new"
    b = capture(
        case.facade, case.context, b"revision", lambda *_: case.new, checked_at=10, expires_at=20
    )
    assert compare(case, original=a, trusted=(a.digest(), b.digest())).reason == "source_changed"
    assert "Pinned evidence" not in str(asdict(a))


def test_same_artifact_with_conflicting_results_needs_recheck(case):
    assert compare(case, revision=b"draft").reason == "inconsistent_results"


def test_revision_during_checker_cannot_be_bound_to_the_new_source(case):
    def checker(content, sources):
        assert content == b"draft" and set(sources) == {"0", "1", "2"}
        case.packs["1"].items[0].source_version = "withdrawn"
        return case.old

    with pytest.raises(ValueError, match="source_changed"):
        capture(case.facade, case.context, b"draft", checker, checked_at=10, expires_at=20)


def test_slow_source_lookup_cannot_outlive_expiry(case):
    ticks = iter((19, 20))
    assert compare(case, clock=lambda: next(ticks)).reason == "outside_window"


def test_checker_timeout_is_recorded_as_unverified(case):
    def slow(*args):
        raise TimeoutError

    failed = capture(case.facade, case.context, b"revision", slow, checked_at=10, expires_at=20)
    assert set(dict(failed.checks).values()) == {"TIMEOUT"}
    draft = capture(
        case.facade, case.context, b"draft", lambda *_: case.old, checked_at=10, expires_at=20
    )
    assert (
        compare(case, candidate=failed, trusted=(draft.digest(), failed.digest())).reason
        == "incomplete"
    )


def test_score_and_review_actual_draft_and_revision_bytes(case, tmp_path):
    import json

    limits = {"0": 3, "1": 10, "2": 7}
    for key, value in limits.items():
        case.packs[key].items[0].evidence_refs[0].excerpt = str(value)

    def checker(blob, packs):
        facts = {k: int(v.items[0].evidence_refs[0].excerpt) for k, v in packs.items()}
        proposal = json.loads(blob)
        return {
            key: "PASS" if proposal[key] == sum(facts[k] for k in ids) else "FAIL"
            for key, ids in case.context.required.items()
        }

    def write_and_check(name, **values):
        path = tmp_path / name
        path.write_text(json.dumps(values))
        return path, capture(
            case.facade, case.context, path.read_bytes(), checker, checked_at=10, expires_at=20
        )

    draft, a = write_and_check("draft", guard=13, flow=0, note=0)
    bad, b = write_and_check("bad", guard=0, flow=17, note=3)
    good, c = write_and_check("good", guard=13, flow=17, note=3)
    assert [sum(v == "PASS" for _, v in r.checks) for r in [a, b, c]] == [1, 2, 3]

    def readback(path, record):
        return review(
            case.facade,
            case.context,
            a,
            record,
            trusted=(a.digest(), record.digest()),
            original_bytes=draft.read_bytes(),
            candidate_bytes=path.read_bytes(),
            clock=lambda: 11,
        )

    assert readback(bad, b).reason == "regression"
    assert readback(good, c).reason == "repaired"
    good.write_bytes(bad.read_bytes())
    assert readback(good, c).reason == "artifact_changed"
    assert json.loads(draft.read_bytes()) == {"guard": 13, "flow": 0, "note": 0}


@pytest.mark.parametrize("change", ["budget", "stale", "replace", "drop", "inject"])
def test_checker_cannot_change_its_own_evidence_set(case, change):
    case.packs["1"].warnings.append("cached")
    case.packs["1"].cached = True

    def checker(content, sources):
        if change == "budget":
            sources["1"].token_budget += 1
        elif change == "stale":
            sources["1"].stale = True
        elif change == "replace":
            sources["1"] = sources["2"]
        elif change == "drop":
            del sources["1"]
        else:
            sources["extra"] = sources["1"]
        return case.new

    with pytest.raises(ValueError, match="source_changed"):
        capture(case.facade, case.context, b"draft", checker, checked_at=10, expires_at=20)


def test_duplicate_measurements_cannot_silently_collapse(case):
    repeated = replace(case.context, subjects=("pump", "line", "pump"))
    with pytest.raises(ValueError, match="invalid review context"):
        compare(case, context=repeated)


@pytest.mark.parametrize(
    "subjects,field,first,second",
    [
        (("left", "right"), "calibration", "v1", "v2"),
        (("pump", "line"), "option", "A", "B"),
    ],
)
def test_subject_facts_follow_identity_across_readback(case, subjects, field, first, second):
    a, b = subjects
    rows = ((a, {field: first, "value": 1}), (b, {field: second, "value": 2}))
    case.context = replace(case.context, subjects=subjects, subject_facts=rows)
    reordered = ((b, {"value": 2, field: second}), rows[0])
    assert compare(case, context=replace(case.context, subject_facts=reordered)).reason == (
        "partial_repair"
    )
    swapped = ((a, {field: second, "value": 1}), (b, {field: first, "value": 2}))
    for facts in (swapped, None):
        assert compare(case, context=replace(case.context, subject_facts=facts)).reason == (
            "context_changed"
        )
    for v in (True, 1.0, "1"):
        changed = ((a, {field: first, "value": v}), rows[1])
        assert compare(case, context=replace(case.context, subject_facts=changed)).reason == (
            "context_changed"
        )


@pytest.mark.parametrize(
    "rows",
    [
        (),
        (("pump", {"id": 1}),),
        (("pump", {"id": 1}), ("pump", {"id": 1})),
        (("line", {"id": 1}), ("other", {"id": 1})),
        (("pump", {}), ("line", {"id": 1})),
        (("pump", {1: "a"}), ("line", {"id": 1})),
        (("pump", {"value": float("nan")}), ("line", {"id": 1})),
        (("pump", {"value": [1]}), ("line", {"id": 1})),
    ],
)
def test_invalid_subject_facts_stop_before_checker(case, rows):
    with pytest.raises(ValueError):
        capture(
            case.facade,
            replace(case.context, subject_facts=rows),
            b"draft",
            lambda *_: pytest.fail("invalid scope reached checker"),
            checked_at=10,
            expires_at=20,
        )


@pytest.mark.parametrize("phase", ["capture", "review"])
@pytest.mark.parametrize(
    "event", ["identical", "unrelated", "withdraw", "replace", "restore", "evict"]
)
def test_earlier_source_changes_during_later_read(case, monkeypatch, phase, event):
    """The provider can report a change even after that key's own read finished."""
    from rosclaw.knowledge.workspace import ActiveReferenceWorkspace

    case.facade.workspace = ActiveReferenceWorkspace(max_items=2)
    know = case.facade.manager.know
    read = know.get_reference_pack
    calls = []
    expected = event not in ("identical", "unrelated")

    def delayed(key):
        if key == "2":
            calls.append(key)
            # capture has an initial and a final pass. Review follows two captures.
            if len(calls) == (2 if phase == "capture" else 5):
                original = case.packs["0"]
                if event == "unrelated":
                    assert case.facade.get_reference_pack("other") is None
                elif event == "identical":
                    assert case.facade.get_reference_pack("0") == original
                elif event == "replace":
                    case.packs["0"] = original.model_copy(update={"token_budget": 123})
                    case.facade.get_reference_pack("0")
                else:
                    del case.packs["0"]
                    assert case.facade.get_reference_pack("0") is None
                    if event != "withdraw":
                        case.packs["0"] = original
                        case.facade.get_reference_pack("0")
                    if event == "evict":
                        for i in range(3):
                            case.facade.get_reference_pack(f"other-{i}")
        return read(key)

    monkeypatch.setattr(know, "get_reference_pack", delayed)
    if phase == "capture":

        def check():
            return capture(
                case.facade, case.context, b"draft", lambda *_: case.old, checked_at=1, expires_at=2
            )

        if expected:
            with pytest.raises(ValueError, match="source_changed"):
                check()
        else:
            assert check().checks == tuple(sorted(case.old.items()))
        assert len(calls) == 2
    else:
        result = compare(case)
        assert len(calls) == 5
        if expected:
            assert (result.reason, result.source, result.affected) == (
                "source_changed",
                "0",
                ("guard", "note"),
            )
            assert not result.improved
        else:
            assert result.reason == "partial_repair"


@pytest.mark.parametrize("withdrawn", [False, True])
def test_checker_read_window_survives_workspace_rollover_and_cleans_up(case, withdrawn):
    from concurrent.futures import ThreadPoolExecutor

    for index in range(3, 52):
        key = str(index)
        case.packs[key] = make_reference_pack().model_copy(update={"reference_pack_id": key})
    case.context = replace(case.context, required={"guard": tuple(case.packs)})
    original = case.packs["0"]

    def reread():
        if withdrawn:
            del case.packs["0"]
            assert case.facade.get_reference_pack("0") is None
            case.packs["0"] = original
        assert case.facade.get_reference_pack("0") == original
        for key in case.packs:
            case.facade.get_reference_pack(key)

    def check(content, sources):
        assert len(sources) == 52
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(reread).result(timeout=5)
        return {"guard": "PASS"}

    def run():
        return capture(case.facade, case.context, b"draft", check, checked_at=1, expires_at=5)

    if withdrawn:
        with pytest.raises(ValueError, match="source_changed"):
            run()
    else:
        assert len(run().sources) == 52
    assert not case.facade.workspace._reads
    # A fresh, independent comparison may use the reissued source.
    record = capture(
        case.facade,
        case.context,
        b"revision",
        lambda *_: {"guard": "PASS"},
        checked_at=1,
        expires_at=5,
    )
    assert len(record.sources) == 52
    assert not case.facade.workspace._reads


def test_checker_exception_releases_all_temporary_dependencies(case):
    def broken(*_):
        raise RuntimeError("test error")

    with pytest.raises(RuntimeError, match="test error"):
        capture(case.facade, case.context, b"draft", broken, checked_at=1, expires_at=5)
    assert not case.facade.workspace._reads


@pytest.mark.parametrize("phase", ["capture", "review"])
@pytest.mark.parametrize(
    "change,reason",
    [
        # These were valid in this same read window. A conflicting second
        # observation invalidates the whole version, as for a notified change.
        ("withdraw", "source_changed"),
        ("revision", "source_changed"),
        ("replace_item", "source_changed"),
        ("stale", "source_changed"),
        ("outage", "source_unavailable"),
        ("same", None),
        ("other", None),
    ],
)
def test_provider_changes_earlier_pack_without_workspace_notification(
    case, monkeypatch, phase, change, reason
):
    """A second process can change the provider without calling this facade."""
    know = case.facade.manager.know
    get = know.get_reference_pack
    reads = []
    changed = False

    def read(key):
        nonlocal changed
        reads.append(key)
        if key == "2" and reads.count("2") == (2 if phase == "capture" else 5):
            changed = True
            original = case.packs["0"]
            if change == "withdraw":
                del case.packs["0"]
            elif change == "revision":
                case.packs["0"] = original.model_copy(update={"token_budget": 137})
            elif change == "replace_item":
                original.items[0].evidence_refs[0].snapshot_id = "new-source"
            elif change == "stale":
                case.packs["0"] = original.model_copy(update={"stale": True})
            elif change == "same":
                case.packs["0"] = original.model_copy(deep=True)
            elif change == "other":
                case.packs["other"] = original
        if changed and key == "0" and change == "outage":
            raise TimeoutError
        return get(key)

    monkeypatch.setattr(know, "get_reference_pack", read)
    if phase == "capture":

        def run():
            return capture(
                case.facade, case.context, b"draft", lambda *_: case.old, checked_at=1, expires_at=2
            )

        if reason:
            with pytest.raises(ValueError, match="source_changed"):
                run()
        else:
            assert run().checks == tuple(sorted(case.old.items()))
    else:
        verdict = compare(case)
        if reason:
            assert verdict.reason == reason
            assert verdict.source == "0" and verdict.affected == ("guard", "note")
            assert not verdict.improved
        else:
            assert verdict.reason == "partial_repair"
    assert changed and not case.facade.workspace._reads


@pytest.mark.parametrize("count", [1, 3, 52])
def test_final_provider_checks_are_bounded_and_deduplicate_references(case, monkeypatch, count):
    keys = [str(i) for i in range(count)]
    case.packs.update(
        (k, make_reference_pack().model_copy(update={"reference_pack_id": k}))
        for k in keys
        if k not in case.packs
    )
    case.context = replace(case.context, required={k: tuple(keys * 2) for k in case.old})
    reads = []

    def read(key):
        reads.append(key)
        return case.packs[key]

    monkeypatch.setattr(case.facade.manager.know, "get_reference_pack", read)
    assert compare(case).reason == "partial_repair"
    unique = sorted(keys)
    final = unique + unique[-2::-1]
    assert reads == (unique + final) * 2 + final
    assert not case.facade.workspace._reads
