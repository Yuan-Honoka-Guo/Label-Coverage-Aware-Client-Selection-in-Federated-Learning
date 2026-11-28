import argparse
import json
from pathlib import Path

from .data import DATASETS, DEFAULT_DATA, ROOT
from .runner import ExperimentRunner, grid_configs, make_config, write_json
from .selectors import METHODS


def main():
    parser = argparse.ArgumentParser(description="GPU label-coverage federated experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-data")
    prepare.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    prepare.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    sub.add_parser("check-inputs")
    run, sweep = sub.add_parser("run"), sub.add_parser("sweep")
    for command in (run, sweep):
        command.add_argument("--results-root", type=Path, default=ROOT / "results")
        command.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
        command.add_argument("--rounds", type=int, default=500)
        command.add_argument("--local-steps", type=int, default=10)
        command.add_argument("--batch-size", type=int, default=50)
        command.add_argument("--eval-batch-size", type=int, default=500)
        command.add_argument("--lr", type=float, default=.01)
        command.add_argument("--mode", choices=("train", "selection"), default="train")
        command.add_argument("--backend", choices=("cuda_graph", "eager"), default="cuda_graph")
        command.add_argument("--skip-completed", action="store_true")
        command.add_argument("--restart-incomplete", action="store_true")
    run.add_argument("--dataset", choices=DATASETS, required=True)
    run.add_argument("--split", required=True)
    run.add_argument("--availability", choices=("always", "random30", "periodic", "rare_low"), default="always")
    run.add_argument("--k", type=int, default=3)
    run.add_argument("--method", choices=METHODS, default="ours")
    run.add_argument("--window", type=int, default=10)
    sweep.add_argument("--preset", choices=("core", "ablation", "full", "smoke", "selection"), default="core")
    sweep.add_argument("--dry-run", action="store_true")
    report = sub.add_parser("report")
    report.add_argument("--results-root", type=Path, default=ROOT / "results")
    report.add_argument("--target", type=float)
    report.add_argument("--mechanism-plots", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare-data":
        from .data import prepare_data
        prepare_data(args.data_root, args.datasets)
    elif args.command == "check-inputs":
        from .data import validate_inputs
        for dataset in DATASETS:
            print(dataset, validate_inputs(dataset))
    elif args.command == "report":
        from .report import generate_report
        if args.target is not None and not 0 <= args.target <= 1:
            parser.error("Target accuracy must be between 0 and 1")
        generate_report(args.results_root, args.target, args.mechanism_plots)
    else:
        options = dict(rounds=args.rounds, local_steps=args.local_steps, batch_size=args.batch_size,
                       lr=args.lr, mode=args.mode, eval_batch_size=args.eval_batch_size, backend=args.backend)
        if args.command == "sweep":
            configs = list(grid_configs(args.preset, **options))
            if args.dry_run:
                print(json.dumps({"preset": args.preset, "n_runs": len(configs), "configs": configs}, indent=2))
                return
            args.results_root.mkdir(parents=True, exist_ok=True)
            write_json(args.results_root / ("grid_" + args.preset + ".json"), {"n_runs": len(configs), "configs": configs})
        else:
            configs = [make_config(args.dataset, args.split, args.availability, args.k,
                                   args.method, args.window, **options)]
        runner = ExperimentRunner(args.results_root, args.data_root)
        for index, config in enumerate(configs, 1):
            print(f"RUN {index}/{len(configs)}", config["dataset"], config["split"], config["availability"],
                  config["k"], config["method"], flush=True)
            runner.run(config, args.skip_completed, args.restart_incomplete)
        from .report import generate_report
        generate_report(args.results_root)


if __name__ == "__main__":
    main()
