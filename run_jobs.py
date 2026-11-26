import argparse

import grok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", nargs="?", choices=grok.GROUP_ORDER + ["all"], default="all")
    parser.add_argument("--root", default="results")
    parser.add_argument("--hours", type=float, default=None)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    groups = grok.GROUP_ORDER if args.group == "all" else [args.group]
    print("device:", grok.DEV, "| torch", grok.torch.__version__)
    for g in groups:
        if args.status:
            print(grok.group_status(g, args.root))
        else:
            grok.run_group(g, args.root, time_limit_hours=args.hours)


if __name__ == "__main__":
    main()
