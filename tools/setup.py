"""Set up your copy of the module: write your organization's namespace into meta.json and config/*.json.

    python tools/setup.py --org <your organization id>

It changes only those files, replacing whatever namespace is there now (YOUR-NAMESPACE in a fresh clone), so running it
again is safe. Module code reads the namespace from meta.json, so nothing else needs it. Then it prints the
`viam module create` command that registers the module in your organization (private), or runs it with --register.

Needs the viam CLI, logged in (`viam login`).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODULE = "isaac-rl"


def viam(*args: str) -> str:
    try:
        result = subprocess.run(["viam", *args], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        sys.exit("the viam CLI is not installed: see https://docs.viam.com/dev/tools/cli/")
    if result.returncode != 0:
        sys.exit(f"`viam {' '.join(args)}` failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def organizations() -> list[tuple[str, str, str]]:
    """(name, id, namespace or "") for each organization `viam organizations list` shows."""
    rows = []
    for line in viam("organizations", "list").splitlines():
        m = re.match(r"\s+(.+?) \(id: ([^)]+)\)(?: \(namespace: ([^)]+)\))?", line)
        if m:
            rows.append((m.group(1), m.group(2), m.group(3) or ""))
    return rows


def current_namespace() -> str:
    return json.loads((REPO / "meta.json").read_text())["module_id"].split(":")[0]


def rewrite(path: Path, old: str, new: str) -> bool:
    """Replace `old:isaac-rl` with `new:isaac-rl` everywhere in the file (module id and model triplets)."""
    text = path.read_text()
    updated = text.replace(f"{old}:{MODULE}", f"{new}:{MODULE}")
    if updated == text:
        return False
    path.write_text(updated)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--org", help="your organization's id (`viam organizations list` shows it)")
    ap.add_argument("--use-org-id", action="store_true",
                    help="for an organization with no public namespace: use its id as the namespace (as Viam's courses do)")
    ap.add_argument("--register", action="store_true", help="also run `viam module create` (private) instead of printing it")
    args = ap.parse_args()

    orgs = organizations()
    if not args.org:
        print("Pass --org with one of these organization ids:\n" + "\n".join(f"  {i}  {n}" + (f" (namespace {s})" if s else " (no namespace)")
                                                                           for n, i, s in orgs))
        sys.exit(1)
    match = [o for o in orgs if o[1] == args.org]
    if not match:
        sys.exit(f"no organization with id {args.org}: `viam organizations list` shows the ids you can use")
    name, org_id, namespace = match[0]
    if not namespace and args.use_org_id:
        namespace = org_id
    if not namespace:
        sys.exit(f"{name} has no public namespace: set one in the organization's settings in app.viam.com, then run this "
                 "again (or pass --use-org-id to use the organization's id instead)")

    old = current_namespace()
    files = [REPO / "meta.json", *sorted((REPO / "config").glob("*.json"))]
    for f in files:
        changed = rewrite(f, old, namespace) if old != namespace else False
        print(f"{f.relative_to(REPO)}: " + ("now " if changed else "already ") + f"{namespace}:{MODULE}")

    command = ["module", "create", "--name", MODULE, "--org-id", org_id]
    if args.register:
        print(viam(*command).strip())
    else:
        print("\nRegister the module in your organization (it stays private) with:\n  viam " + " ".join(command))


if __name__ == "__main__":
    main()
