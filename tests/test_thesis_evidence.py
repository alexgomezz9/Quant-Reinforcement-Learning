"""Fast tests for the read-only thesis evidence generator."""

from copy import deepcopy

from scripts.build_thesis_evidence import (
    SPECS,
    discover_experiments,
    manifest_digest,
)


def test_discovers_all_four_experiments_by_manifest_content() -> None:
    roots = discover_experiments()
    assert set(roots) == set(SPECS)
    assert len(set(roots.values())) == 4


def test_manifest_digest_ignores_only_digest_field() -> None:
    manifest = {"status": "FROZEN_BEFORE_OOS_TEST", "protocol": {"seeds": [20, 7, 2020]}}
    digest = manifest_digest(manifest)
    with_digest = deepcopy(manifest)
    with_digest["manifest_sha256"] = digest
    assert manifest_digest(with_digest) == digest
    with_digest["protocol"]["seeds"] = [20]
    assert manifest_digest(with_digest) != digest
