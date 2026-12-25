"""The ./bench command."""

from __future__ import annotations

import argparse
import sys

from . import campaign, config, doctor, download, report
from .config import UserError


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="./bench", description="A100 micro-benchmark, adapted to test it on a Quadro RTX 6000"
    )
    commands = top.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, text: str, suite: bool = False, fake: bool = False, run: bool = False):
        command = commands.add_parser(name, help=text, description=text)
        if suite:
            command.add_argument("--suite", help="smoke, memory, control, overflow or all (default: all)")
        if run:
            command.add_argument("run", nargs="?", help="a directory in results/ (default: the newest)")
        if fake:
            command.add_argument("--fake", action="store_true", help="test the pipeline without a GPU")
        return command

    add("doctor", "check the server", suite=True)
    add("download", "fetch the checkpoints", suite=True)
    add("plan", "show what would run, the disk space and an estimate of the time", suite=True)
    smoke = add("smoke", "a few minutes on the 1B: proves that everything works", fake=True)
    run = add("run", "the full campaign", suite=True, fake=True)
    run.add_argument("--resume", nargs="?", const="", metavar="RUN", help="continue an interrupted run")
    for command in (smoke, run):
        command.add_argument(
            "--no-server-power", action="store_true", help="do not read the BMC with ipmitool"
        )
    add("report", "rebuild summary.csv and report.md from the raw data", run=True, fake=True)
    add("pack", "make one archive to send back", run=True, fake=True)
    return top


def dispatch(args: argparse.Namespace) -> int:
    if args.command == "doctor":
        return doctor.doctor(config.suite_names(args.suite))
    if args.command == "download":
        return download.download(config.suite_names(args.suite))
    if args.command == "plan":
        return campaign.show_plan(config.suite_names(args.suite))
    if args.command == "smoke":
        power = args.fake and not args.no_server_power  # the cluster has no ipmitool and no root
        return campaign.smoke_verdict(campaign.start(["smoke"], fake=args.fake, server_power=power))
    if args.command == "run":
        names = config.suite_names(args.suite)
        power = args.fake and not args.no_server_power
        done = campaign.start(names, fake=args.fake, server_power=power, resume=args.resume)
        return campaign.finish_run(done, args.fake)
    run_dir = campaign.find_run(args.run, args.fake)
    if args.command == "report":
        report.rebuild(run_dir)
        print(f"Wrote {run_dir.name}/summary.csv and report.md")
        return 0
    archive = report.pack(run_dir, args.fake)
    print(f"Packed the run {run_dir.name}")
    others = [p.name for p in campaign.all_runs(args.fake) if p != run_dir]
    if others:
        print(f"Not packed: {', '.join(others)}. To pack one of them: ./bench pack NAME")
    print(f"\n{archive}  ({archive.stat().st_size / 1e6:.1f} MB)")
    print("Send this file to the person who asked you to run the benchmark.")
    return 0


def main() -> int:
    if len(sys.argv) == 1:
        parser().print_help()
        return 1
    args = parser().parse_args()
    try:
        return dispatch(args)
    except UserError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
