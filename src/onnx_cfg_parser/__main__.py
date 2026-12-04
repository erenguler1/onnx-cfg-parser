"""Command line: python -m onnx_cfg_parser model.onnx [more.onnx ...]"""
import argparse
import sys

from .parser import parse_file


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="onnx_cfg_parser", description=__doc__)
    ap.add_argument("models", nargs="+", help=".onnx files to parse")
    ap.add_argument("--no-tree", action="store_true", help="print only the verdict and violations")
    ap.add_argument("--allow-op", action="append", default=[], metavar="DOMAIN::OP",
                    help="add a custom operator to the alphabet, e.g. bdo_proje::AutomataGate")
    args = ap.parse_args(argv)

    allowed = set()
    for item in args.allow_op:
        domain, _, op = item.rpartition("::")
        allowed.add((domain, op))

    all_accepted = True
    for path in args.models:
        result = parse_file(path, allowed)
        all_accepted &= result.accepted
        print(f"== {path}")
        if not args.no_tree:
            print("\n".join(result.tree))
        if result.accepted:
            print("ACCEPTED")
        else:
            print(f"REJECTED ({len(result.violations)} violation{'s' if len(result.violations) != 1 else ''})")
            for v in result.violations:
                print(f"  {v}")
        print()
    return 0 if all_accepted else 1


if __name__ == "__main__":
    sys.exit(main())
