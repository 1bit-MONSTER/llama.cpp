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
#
# sync-hrx-upstream.py -- the sync remap rule for upstream llama.cpp's experimental HRX backend
# (fork #729, README "Upstream's experimental HRX backend: integration plan", points 2 and 10).
#
# Our fork's ggml-hrx lives at ggml/src/ggml-hrx and ggml/include/ggml-hrx.h; upstream
# (ggml-org/llama.cpp) has its own, unrelated experimental HRX backend at the same paths. Merging a
# release tag would put that backend in the same directory under the same C symbols, CMake target
# and registry name. This script copies upstream's files byte-identical to remapped paths instead:
#
#   ggml/src/ggml-hrx/**        -> ggml/src/ggml-hrx-upstream/**
#   ggml/include/ggml-hrx.h     -> ggml/include/ggml-hrx-upstream.h
#   docs/ops/HRX.csv            -> docs/ops/HRXU.csv
#
# and records the upstream commit in ggml/src/ggml-hrx-upstream-glue/upstream-pin.txt. No file under
# ggml-hrx-upstream/ is edited; the glue in ggml/src/ggml-hrx-upstream-glue renames the public C API
# (ggml_backend_hrxu_*) and the backend name (HRXU) at compile time.
#
# Upstream's .github/workflows/ci-self-hosted-hrx.yml is NOT remapped: its triggers, path filters and
# runner labels are upstream's and it would run against paths that do not exist here.
#
# Usage: scripts/sync-hrx-upstream.py --upstream <llama.cpp git repo> --commit <sha> [--check]
# Exit 0: files under the remapped paths are byte-identical to <commit> (and the pin matches).

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PIN = ROOT / "ggml" / "src" / "ggml-hrx-upstream-glue" / "upstream-pin.txt"
# (upstream path prefix or file, local path; directories end with /)
REMAP = [
    ("ggml/src/ggml-hrx/", "ggml/src/ggml-hrx-upstream/"),
    ("ggml/include/ggml-hrx.h", "ggml/include/ggml-hrx-upstream.h"),
    ("docs/ops/HRX.csv", "docs/ops/HRXU.csv"),
]


def git(repo, *args, binary=False):
    out = subprocess.run(["git", "-C", str(repo), *args], check=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out.stdout if binary else out.stdout.decode()


def upstream_files(repo, commit):
    """[(upstream path, local path, mode)] for the remapped set at commit."""
    rows = []
    for src, dst in REMAP:
        if src.endswith("/"):
            listing = git(repo, "ls-tree", "-r", commit, "--", src).splitlines()
            for line in listing:
                meta, path = line.split("\t", 1)
                mode = meta.split()[0]
                rows.append((path, dst + path[len(src):], mode))
        else:
            meta = git(repo, "ls-tree", commit, "--", src).strip().split("\t", 1)
            if not meta or not meta[0]:
                raise SystemExit(f"sync-hrx-upstream: {src} is not in {commit}")
            rows.append((src, dst, meta[0].split()[0]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True, help="llama.cpp git repository with the upstream commit")
    ap.add_argument("--commit", required=True, help="upstream llama.cpp commit")
    ap.add_argument("--check", action="store_true", help="verify only, do not write")
    args = ap.parse_args()
    commit = git(args.upstream, "rev-parse", "--verify", args.commit + "^{commit}").strip()

    rows = upstream_files(args.upstream, commit)
    bad = []
    written = 0
    for src, dst, mode in rows:
        data = git(args.upstream, "show", f"{commit}:{src}", binary=True)
        path = ROOT / dst
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                bad.append(dst)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
            written += 1
        if mode == "100755":
            path.chmod(0o755)

    # Delete files under the remapped directory that upstream no longer ships (never touch ours).
    keep = {dst for _, dst, _ in rows}
    for sub in ("ggml/src/ggml-hrx-upstream",):
        base = ROOT / sub
        for path in sorted(base.rglob("*")) if base.is_dir() else []:
            if path.is_file() and path.relative_to(ROOT).as_posix() not in keep:
                rel = path.relative_to(ROOT).as_posix()
                if args.check:
                    bad.append(rel + " (stale)")
                else:
                    path.unlink()
                    sys.stdout.write(f"removed stale {rel}\n")

    if args.check:
        pin_lines = PIN.read_text().splitlines()
        pin = [l for l in pin_lines if l.strip() and not l.startswith("#")][-1].strip()
        if pin != commit:
            bad.append(f"upstream-pin.txt is {pin}, expected {commit}")
        if bad:
            sys.stdout.write(f"sync-hrx-upstream: NOT in sync with {commit}\n")
            for b in bad:
                sys.stdout.write(f"  differs: {b}\n")
            return 1
        sys.stdout.write(f"sync-hrx-upstream: {len(rows)} file(s) match upstream {commit}\n")
        return 0

    pin_lines = PIN.read_text().splitlines() if PIN.is_file() else []
    comments = [l for l in pin_lines if l.startswith("#")]
    PIN.write_text("\n".join(comments + [commit]) + "\n")
    sys.stdout.write(f"sync-hrx-upstream: {len(rows)} file(s) at upstream {commit}, {written} written\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
