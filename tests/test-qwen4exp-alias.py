#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# engine#4633: a day-0 model published under a new class name of a known family is an alias of the
# family's arch. `tencent/Qwen4-35B-A3B-DSpine2-b8` names `Qwen4DSpine2DraftModel`, and the day-0
# watch resolves both a converter entry, the class in the register list, and the TEXT_MODEL_MAP row
# that lets get_model_class() import the module. Neither alone is enough: register adds the name to
# ModelBase._model_classes, the map is what convert_hf_to_gguf.py looks the name up in first.
#
#   python3 tests/test-qwen4exp-alias.py
#
# Stdlib only. Exit 0 pass, 1 fail.

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLS = "Qwen4DSpine2DraftModel"
ARCH = "qwen4exp"

fails = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + what + ((": " + detail) if not ok and detail else ""))
    if not ok:
        fails.append(what)


def literal_assign(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def registered_names(path: Path, arch: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        is_arch = any(
            isinstance(st, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "model_arch" for t in st.targets)
            and isinstance(st.value, ast.Attribute) and st.value.attr == arch.upper()
            for st in node.body
        )
        if not is_arch:
            continue
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "register":
                out += [a.value for a in d.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return out


def main() -> int:
    tmap = literal_assign(ROOT / "conversion" / "__init__.py", "TEXT_MODEL_MAP")
    check(isinstance(tmap, dict), "TEXT_MODEL_MAP parses")
    check((tmap or {}).get(CLS) == ARCH, f"TEXT_MODEL_MAP maps {CLS} -> {ARCH}",
          f"got {(tmap or {}).get(CLS)!r}")

    seen = []
    for p in sorted((ROOT / "conversion").glob("*.py")):
        names = registered_names(p, ARCH)
        if CLS in names:
            seen.append(p.name)
    check(seen == ["qwen4exp.py"], f"{CLS} is registered on exactly one {ARCH} class",
          f"in {seen!r}")

    if fails:
        print(f"\nFAILED: {len(fails)} check(s)")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
