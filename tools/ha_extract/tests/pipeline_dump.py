"""Run discovery -> automaton -> commander search and print the result as JSON.

Used by test_names.py in a subprocess; --root points the tool at a renamed copy of the
firmware tree (the modules' REPO_ROOT is replaced in this process only).

    python tests/pipeline_dump.py FILE FUNCTION [--files F ...] [--root DIR]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ha_extract.automaton                                  # noqa: E402
import ha_extract.harness                                    # noqa: E402
import ha_extract.parse                                      # noqa: E402
import ha_extract.project                                    # noqa: E402
from ha_extract import commander as cm                       # noqa: E402
from ha_extract.automaton import automaton_for               # noqa: E402
from ha_extract.cdg import function_definitions              # noqa: E402
from ha_extract.parse import parse_file                      # noqa: E402


def use_root(root: Path) -> None:
    """Analyse the firmware tree at `root` instead of the repository (this process only)."""
    for m in (ha_extract.parse, ha_extract.project, ha_extract.harness, ha_extract.automaton, cm):
        m.REPO_ROOT = root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("function")
    ap.add_argument("--files", nargs="*", help="files for the commander search (default: derived)")
    ap.add_argument("--root", help="firmware tree to analyse (default: this repository)")
    args = ap.parse_args()
    if args.root:
        use_root(Path(args.root).resolve())
    root = ha_extract.parse.REPO_ROOT
    r = parse_file(args.file)
    def where(d):
        f = str(d.location.file)
        return f.replace(str(root) + "/", "") + f":{d.location.line}: {d.spelling}"
    errors = [where(d) for d in r.errors]
    fn = next(c for c in function_definitions(r.tu) if c.spelling == args.function)
    a, _ = automaton_for(r.tu, fn)
    dom = a.domain
    cands = dom.disc.candidates()
    ms = cm.search_for(fn, dom, files=args.files)
    ms.solve()
    errors = sorted(set(errors + [where(d) for tu in ms.prog.tus for d in tu.diagnostics if d.severity >= 3]))
    d = a.to_dict()
    out = {
        "errors": errors,
        "fields": dom.fields,
        "access": dom.c_paths(),
        "paths": [list(p) for p in dom.paths],
        "witness_branches": [sorted({w.split(" <- ")[0] for w in c.witnesses}) for c in cands],
        "decisions": [[x["id"], [arm["text"] for arm in x["arms"]]] for x in d["decisions"]],
        "components": [[c["id"], c["fields"], c["decisions"]] for c in d["components"]],
        "product": [[q["id"], q["signature"], q["invariant"]["mode"], q["invariant"]["mode_vectors"]]
                    for q in d["product"]],
        "component_locations": [[c["id"], [[q["invariant"], q["arms"]] for q in c["locations"]]]
                                for c in d["components"]],
        "event_resets": [[e["line"], e["event"]] for e in d["event_resets"]],
        "tuples": sorted(list(t) for t in ms.reachable()),
    }
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
