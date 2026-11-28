#!/usr/bin/env python3
"""Generate a CycloneDX 1.5 SBOM from `cargo metadata`.

The script is dependency-free (standard library only) so it can run in the
same minimal environments as the rest of the tooling. Output is written to
stdout unless ``--output`` is given.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone


def cargo_metadata(manifest_path=None):
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked"]
    if manifest_path:
        cmd += ["--manifest-path", manifest_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "cargo metadata failed")
    return json.loads(proc.stdout)


def build_sbom(metadata):
    components = []
    for pkg in metadata.get("packages", []):
        component = {
            "type": "library",
            "name": pkg["name"],
            "version": pkg["version"],
            "purl": "pkg:cargo/{}@{}".format(pkg["name"], pkg["version"]),
            "properties": [
                {"name": "cargo:manifest_path", "value": pkg.get("manifest_path", "")},
            ],
        }
        if "description" in pkg and pkg["description"]:
            component["description"] = pkg["description"]
        if "license" in pkg and pkg["license"]:
            component["license"] = {"id": pkg["license"]}
        components.append(component)

    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": "urn:uuid:quarrel-rs",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tools": [{"vendor": "quarrel-rs", "name": "scripts/sbom.py", "version": "1"}],
            "component": {
                "type": "application",
                "name": "quarrel-rs",
                "version": metadata.get("workspace_members", [""])[0].split('#')[-1]
                if metadata.get("workspace_members")
                else "0.0.0",
            },
        },
        "components": components,
    }
    return sbom


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    metadata = cargo_metadata(args.manifest_path)
    sbom = build_sbom(metadata)
    text = json.dumps(sbom, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
