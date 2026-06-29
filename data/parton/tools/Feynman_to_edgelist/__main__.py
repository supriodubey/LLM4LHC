"""Command-line interface for Feynman_to_edgelist.

Usage:
    python -m Feynman_to_edgelist "e+ e- > mu+ mu-"
    python -m Feynman_to_edgelist "e+ e- > mu+ mu-" --plot
    python -m Feynman_to_edgelist "g g > t t~" --plot --save diagrams.pdf
"""

import argparse
import warnings
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Extract MadGraph Feynman diagrams as edge lists."
    )
    parser.add_argument(
        "process", type=str,
        help='MadGraph process string, e.g. "e+ e- > mu+ mu-"'
    )
    parser.add_argument(
        "--model", type=str, default="sm",
        help="Model name (default: sm)"
    )
    parser.add_argument(
        "--raw", action="store_true",
        help="Print raw edge data instead of compact strings"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Plot the Feynman diagrams"
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Save the plot to a file (e.g. diagrams.pdf, diagrams.png)"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress text output (useful with --save)"
    )
    parser.add_argument(
        "--mg-path", type=str, default=None,
        help="Path to the MadGraph directory (default: MG/ relative to this package)"
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")

    from . import get_edgelists

    results = get_edgelists(args.process, model=args.model, mg_path=args.mg_path)

    if not args.quiet:
        for r in results:
            if args.raw:
                for i, edges in enumerate(r["edgelists_raw"]):
                    print(f"Diagram {i}:")
                    for edge in edges:
                        print(f"  {edge}")
            else:
                for el in r["edgelists"]:
                    print(el)

    if args.plot or args.save:
        from .plot import plot_process
        plot_process(
            args.process,
            model_name=args.model,
            save_path=args.save,
            show=args.plot and not args.save,
            mg_path=args.mg_path,
        )


if __name__ == "__main__":
    main()
