"""Writes THIRD-PARTY-LICENSES.txt: the licences of the Rust crates compiled into this package's wheels.

    python tools/third_party.py            write the file
    python tools/third_party.py --check    fail if the file is not what would be written (make check runs this)

A wheel holds one compiled module, and in it the code of every crate this one depends on: tensmath, PyO3, the NumPy
bindings and the crates those use. Their licences (MIT, Apache-2.0 or BSD-2-Clause, all of which let the code be
passed on) ask that their notices go with copies, compiled ones included, so the wheels and the source archive carry
this file (pyproject.toml, license-files).

Which crates: those `cargo metadata` reaches from this one through normal dependencies, for any platform. Build
dependencies and procedural macros are left out, since they run while compiling and leave no code in the module. Of a
crate under a choice of licences the MIT text is taken where it has one (it names the copyright holders, and is
short), and a NOTICE file is added where a crate has one (tensmath's, for the tables copied from ggml).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD-PARTY-LICENSES.txt"
# The licence file of a crate, most wanted first.
NAMES = ["LICENSE-MIT", "LICENSE-MIT.md", "LICENSE-MIT.txt", "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"]
NOTICES = ["NOTICE", "NOTICE.md", "NOTICE.txt"]


def linked_crates() -> list[dict]:
    """The packages whose code is in the compiled module, but for this one, by name and version."""
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    )
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen: set[str] = set()
    todo = [root]
    while todo:
        package = todo.pop()
        if package in seen:
            continue
        seen.add(package)
        for dep in nodes[package]["deps"]:
            normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
            macro = any("proc-macro" in target["kind"] for target in packages[dep["pkg"]]["targets"])
            if normal and not macro:
                todo.append(dep["pkg"])
    seen.discard(root)
    return sorted((packages[p] for p in seen), key=lambda p: (p["name"], p["version"]))


def text() -> str:
    parts = [
        "The licences of the Rust crates compiled into tensmath's wheels (the Python package `tensmath`, from the\n"
        "repository tensmath-python). The package itself is under the MIT licence or the Apache License 2.0, at your\n"
        "option (LICENSE-MIT, LICENSE-APACHE). The Rust standard library, compiled in as well, is under the MIT\n"
        "licence or the Apache License 2.0 (https://www.rust-lang.org/policies/licenses). Written by\n"
        "tools/third_party.py.\n"
    ]
    for package in linked_crates():
        directory = Path(package["manifest_path"]).parent
        licence = next((directory / n for n in NAMES if (directory / n).is_file()), None)
        if licence is None:
            raise SystemExit(f"{package['name']} {package['version']} has no licence file in {directory}")
        rule = "=" * 100
        head = f"{rule}\n{package['name']} {package['version']}\nlicence: {package['license']}"
        if package.get("repository"):
            head += f"\n{package['repository']}"
        parts.append(f"{head}\n{rule}\n\n{licence.read_text(encoding='utf-8').strip()}\n")
        for name in NOTICES:
            if (directory / name).is_file():
                notice = (directory / name).read_text(encoding="utf-8").strip()
                parts.append(f"{'-' * 100}\n{package['name']}'s {name}\n{'-' * 100}\n\n{notice}\n")
    return "\n".join(parts)


def main() -> None:
    wanted = text()
    if sys.argv[1:] == ["--check"]:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != wanted:
            raise SystemExit(f"{OUT.name} is not what tools/third_party.py writes: run it, and commit the file")
        return
    OUT.write_text(wanted, encoding="utf-8")
    print(f"wrote {OUT.name}: {wanted.count('=' * 100) // 2} crates")


if __name__ == "__main__":
    main()
