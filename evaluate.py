from Game.Models.ArgmaxMechanism import ArgmaxMechanism
from Game.Evaluation.evaluation import get_model, get_report_strategy, \
    enumerate_model
import argparse

from Game.Trainers.EmpiricalLagrangianTrainer import ReportStrategy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate model evaluation heatmaps."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to the trained .pt model file. If omitted, uses ArgmaxMechanism."
    )


    parser.add_argument(
        "--resolution",
        type=int,
        default=300,
        help="Heatmap resolution (default: 300)."
    )

    parser.add_argument(
        "--output",
        type=str,
        default="model_heatmaps.png",
        help="Path to save the generated heatmaps."
    )


    parser.add_argument(
        '--strategy',
        type=lambda s: s.upper(),
        default='SELF_REPORT',
        choices=[e.name for e in ReportStrategy],
        help="Reporting strategy to employ"
    )

    return parser.parse_args()


def main(args):
    # Load model or use ArgmaxMechanism
    report_strategy = ReportStrategy[args.strategy]
    if args.model is not None:
        model = get_model(args.model)
        print(f"Loaded model: {args.model}")
        report_strategy = get_report_strategy(args.model)

    else:
        model = ArgmaxMechanism()
        print(f"Using ArgmaxMechanism.")

    # Generate and save heatmaps
    # plot_allocation_wrapper(
    #     model=model,
    #     resolution=args.resolution,
    #     save_path=args.output,
    #     report_strategy=report_strategy
    # )

    print(f"Heatmaps saved to: {args.output}")

    results = enumerate_model(n=3, model=model)


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)
