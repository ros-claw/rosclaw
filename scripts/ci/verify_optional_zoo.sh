#!/usr/bin/env bash
# Run last in the physics environment. Zoo also depends on MuJoCo.
set -euo pipefail
python_bin=$(realpath -s "${1:?installed environment Python required}")
mkdir -p "${2:?evidence directory required}"
out=$(realpath "$2")
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
revision=779b1adaf4a8d3da3e3d286b4bdffa0179ab9ad1
digest=ccd807422c4c0580bc531f602448cc7a3dd2f1d86b671fddd6b995486102a7e9
archive="$stage/e_urdf_zoo-$revision.tar.gz"
if [[ -n "${3:-}" ]]; then
  cp "$3" "$archive"
else
  curl --fail --location --silent --show-error --retry 2 --connect-timeout 8 --max-time 90 \
    "https://codeload.github.com/ros-claw/e-urdf-zoo/tar.gz/$revision" --output "$archive"
fi
printf '%s  %s\n' "$digest" "$(basename "$archive")" > "$out/zoo.sha256"
(cd "$stage" && sha256sum -c "$out/zoo.sha256")
tar -xzf "$archive" -C "$stage"
zoo="$stage/e-urdf-zoo-$revision"
uv pip install --python "$python_bin" "$zoo"
uv pip check --python "$python_bin"
uv pip freeze --python "$python_bin" > "$out/zoo-freeze.txt"
mkdir -p "$stage"/{tests/body,e-urdf-zoo}
cp -R tests/eurdf "$stage/tests/"
cp tests/body/test_body_init_from_zoo.py "$stage/tests/body/"
cp -R e-urdf-zoo/robots "$stage/e-urdf-zoo/"
cd "$stage"
export ROSCLAW_HOME="$stage/home"
"$python_bin" -I -m pytest -q -c /dev/null --junitxml="$out/zoo.xml" tests
"$python_bin" -I - "$out/zoo.xml" "$zoo/robots" > "$out/zoo-bundles.jsonl" <<'PY'
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

from rosclaw.eurdf.zoo_client import EurdfZooClient, EurdfZooClientError

cases = list(ElementTree.parse(sys.argv[1]).iter("testcase"))
assert cases and all(case.find("skipped") is None for case in cases)
root = Path(sys.argv[2])
client = EurdfZooClient(zoo_path=root)
manifests = sorted(root.rglob("manifest.yaml"))
assert len(manifests) == 25
for path in manifests:
    name = path.parent.relative_to(root).as_posix()
    report = client.validate(name)
    print(json.dumps(report), flush=True)
    if name == "dexhands/inspire_hand/right":
        # This revision contains six mismatches including safety.yaml.
        assert report["results"]["checksums.json"]["status"] == "FAIL"
        try:
            client.pull(name)
        except EurdfZooClientError as error:
            assert "checksum mismatch" in str(error) and "safety.yaml" in str(error)
        else:
            raise AssertionError("Inconsistent inventory was accepted")
        assert not (client.cache_dir / name).exists()
        continue
    assert report["overall"] in ("PASS", "PASS_WITH_WARNINGS")
    assert client.pull(name) == client.pull(name)
    model = client.get_eurdf_profile(name)
    assert model.metadata["bundle_sha256"] == report["bundle_sha256"]
    assert model.safety["environment"]["real_robot_execution_allowed"] is False
PY
