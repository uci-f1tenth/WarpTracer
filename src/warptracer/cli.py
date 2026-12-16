"""Short commands for the common demo and benchmark workflows."""
import argparse
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Run a car replay, benchmark, or PPO training")
    parser.add_argument("command", choices=("demo", "benchmark", "train", "evaluate", "map", "view", "config"))
    if not args:
        parser.print_help()
        return
    if args[0] not in ("demo", "benchmark", "train", "evaluate", "map", "view", "config"):
        parser.parse_args(args)
        return
    command, rest = args[0], args[1:]
    if command == "config":
        from .settings import main as settings_file
        settings_file(rest)
        return
    if command == "view":
        from .playback import main as view
        view(rest)
        return
    if command == "map":
        from .maps import main as inspect_map
        inspect_map(rest)
        return
    if command == "demo":
        from .demo import main as run_demo
        run_demo(rest)
    elif command == "benchmark":
        from .benchmark import main as run_benchmark
        run_benchmark(rest)
    else:
        from .train import main as train, evaluate
        (train if command == "train" else evaluate)(rest)
