import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

from Game import DeepSetsTrainer
from Game.Models import BaseModel, DeepSetsModel, ArgmaxMechanism, OptimalBICMechanism, GoodThreeEpicMechanism
from Game.Models.OptimalRelaxedBICPeerReviewMechanism import OptimalRelaxedBICPeerReviewMechanism
from Game.Trainers import (DSICEmpiricalLagrangianTrainer, BICEmpiricalLagrangianTrainer, EPICEmpiricalLagrangianTrainer,
                           DSICExactTrainer, BICExactTrainer, EPICExactTrainer)
from Game.game import DSICGame, BICGame, EPICGame, ContinousErrorReportGeneration, CorrectReportGeneration, \
    ConstantChanceReportGeneration, InvertValueReportGeneration
from Game.Trainers.EmpiricalLagrangianTrainer import ReportStrategy, GetRegretsMode

REPORT_GENERATORS = {
    'correct': CorrectReportGeneration,
    'constant_chance': ConstantChanceReportGeneration,
    'invert_value': InvertValueReportGeneration,
    'continuous_error': ContinousErrorReportGeneration
}

TRAINER_GENERATORS = {
    'DSIC': DSICEmpiricalLagrangianTrainer,
    'BIC': BICEmpiricalLagrangianTrainer,
    'EPIC': EPICEmpiricalLagrangianTrainer,
    'DSICExact': DSICExactTrainer,
    'BICExact': BICExactTrainer,
    'EPICExact': EPICExactTrainer,
}

GAMES = {
    'DSIC': DSICGame,
    'BIC': BICGame,
    'EPIC': EPICGame,
    # TODO HOTFIX
    'DSICExact': DSICGame,
    'BICExact': BICGame,
    'EPICExact': EPICGame,
}

TRUE_VALUES_DISTRIBUTIONS = {
    'uniform': torch.distributions.Bernoulli(probs=0.5),
    'bernoulli': torch.distributions.Uniform(low=0.0, high=1.0),
}

GET_REGRETS_MODE = {
    'gradient_descent': GetRegretsMode.GRADIENT_DESCENT,
    'sample': GetRegretsMode.SAMPLE,
    'binary': GetRegretsMode.BINARY
}

MODEL = {
    'BaseModel': BaseModel,
    'DeepSetsModel': DeepSetsModel,
    'ArgmaxMechanism': ArgmaxMechanism,
}


def parse_args():
    # First, parse only the config file argument
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path, default=None)

    config_args, remaining_args = config_parser.parse_known_args()

    # Load JSON configuration if provided
    config = {}

    if config_args.config is not None:
        with open(config_args.config, 'r') as f:
            config = json.load(f)

    parser = argparse.ArgumentParser(description="Configure the game theory / training environment.")

    # Dummy argument
    parser.add_argument('--config', type=Path, default=None)

    ### GAME PARAMETERS ###
    parser.add_argument('--players_num', type=int, default=config.get('players_num', 5), help='Number of players')
    parser.add_argument(
        '--strategy',
        type=lambda s: s,
        default=config.get('strategy', 'SELF_REPORT'),
        choices=[e.name for e in ReportStrategy],
        help="Reporting strategy to employ"
    )
    # Player suitability value distribution bounds
    parser.add_argument('--real_val_min', type=float,
                        default=config.get('real_val_min', 0.0), help='Min bound for real values distribution')
    parser.add_argument('--real_val_max', type=float,
                        default=config.get('real_val_max', 1.0), help='Max bound for real values distribution')

    # Real values distribution
    parser.add_argument('--true_value_distribution', type=str, default=config.get('true_value_distribution', 'uniform'),
                        choices=list(TRUE_VALUES_DISTRIBUTIONS.keys()),
                        help="What distribution to use for true value distribution")

    # Player report generation
    parser.add_argument('--player_report_class', type=str, default=config.get('player_report_class', 'invert_value'),
                        choices=list(REPORT_GENERATORS.keys()),
                        help="Which player report generation to use")
    parser.add_argument('--player_accuracy', type=float, default=config.get('player_accuracy', 0.9),
                        help="Player accuracy for constant_chance or invert_value strategies (0.0 to 1.0)")
    parser.add_argument('--player_err_min', type=float, default=config.get('player_err_min', -0.1))
    parser.add_argument('--player_err_max', type=float, default=config.get('player_err_max', 0.1))

    # Independent report generation arguments
    parser.add_argument('--independent_report_class', type=str,
                        default=config.get('independent_report_class', 'invert_value'),
                        choices=list(REPORT_GENERATORS.keys()),
                        help="Which independent report generation to use")
    parser.add_argument('--independent_accuracy', type=float, default=config.get('independent_accuracy', 0.6),
                        help="Player accuracy for constant_chance or invert_value strategies (0.0 to 1.0)")
    parser.add_argument('--independent_err_min', type=float, default=config.get('independent_err_min', -0.2))
    parser.add_argument('--independent_err_max', type=float, default=config.get('independent_err_max', 0.2))

    # Player report generation
    parser.add_argument('--next_player_report_class', type=str,
                        default=config.get('next_player_report_class', 'invert_value'),
                        choices=list(REPORT_GENERATORS.keys()),
                        help="Which next player report generation to use")
    parser.add_argument('--next_player_accuracy', type=float, default=config.get('next_player_accuracy', 0.9),
                        help="Next player accuracy for constant_chance or invert_value strategies (0.0 to 1.0)")
    parser.add_argument('--next_player_err_min', type=float, default=config.get('next_player_err_min', -0.1))
    parser.add_argument('--next_player_err_max', type=float, default=config.get('next_player_err_max', 0.1))

    ### NEURAL NETWORK MODEL TYPE AND PARAMETERS ###
    parser.add_argument(
        '--model',
        type=lambda s: s,
        default=config.get('model', 'BaseModel'),
        choices=list(MODEL.keys()),
        help="What kind of model to use"
    )
    parser.add_argument('--num_hidden_layers', type=int,
                        default=config.get('num_hidden_layers', 2), help='Number of hidden layers in the network')
    parser.add_argument('--hidden_dim', type=int,
                        default=config.get('hidden_dim', None), help='Dimension of the hidden layers in the network')

    ### TRAINING PARAMETERS ###
    # General parameters
    parser.add_argument('--epoch_num', type=int,
                        default=config.get('epoch_num', 10), help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float,
                        default=config.get('learning_rate', 1e-2), help='Learning Rate')
    parser.add_argument('--device', type=str,
                        default=config.get('device', 'cuda'), help='Device to run on (e.g., cpu, cuda)')
    parser.add_argument(
        "--model_path",
        type=Path,
        default=config.get('model_path', None),
        help="Path where the model checkpoint will be saved (e.g., checkpoints/model.pt)",
    )
    parser.add_argument(
        '--load_model_path',
        type=str,
        default=config.get('load_model_path', None),
        help='Path to a pretrained model checkpoint to load before training'
    )
    parser.add_argument(
        '--stop_on_zero_regret',
        action='store_true',
        default=config.get('stop_on_zero_regret', False),
        help='Stop training when maximum regret reaches zero'
    )
    # Trainer (this also determines enforced compatibility)
    parser.add_argument(
        '--trainer',
        type=lambda s: s,
        default=config.get('trainer', 'DSIC'),
        choices=list(TRAINER_GENERATORS.keys()),
        help="Which trainer to use (this also determines compatiblity)"
    )

    # How do inexact trainers calculate regrets
    parser.add_argument(
        '--get_regrets_mode',
        type=lambda s: s,
        default=config.get('get_regrets_mode', 'gradient_descent'),
        choices=list(GET_REGRETS_MODE.keys()),
        help="How to get regrets (only relevant when not using exact binary setting trainers)."
    )

    # Dataset sizes for inexact trainers
    parser.add_argument('--train_dataset_size', type=int,
                        default=config.get('train_dataset_size', 320), help='Total size of the training dataset')
    parser.add_argument('--train_batch_size', type=int,
                        default=config.get('train_batch_size', 64), help='Batch size for training')

    # Evaluation dataset sizes (only relevant when using inexact evaluation)
    parser.add_argument('--eval_dataset_size', type=int,
                        default=config.get('eval_dataset_size', 20000), help='Total size of the evaluation dataset')
    parser.add_argument('--eval_batch_size', type=int,
                        default=config.get('eval_batch_size', 16), help='Batch size for evaluation')

    # TODO Add exact evaluation

    return parser.parse_args(remaining_args)


def extract_prefixed_args(args: argparse.Namespace, prefix: str) -> dict:
    """
    Extracts all arguments starting with `prefix` into a clean dictionary,
    removing the prefix from the keys.
    """
    args_dict = vars(args)

    return {
        key[len(prefix):]: value
        for key, value in args_dict.items()
        if key.startswith(prefix)
    }


def get_generator(args):
    generator_cls = REPORT_GENERATORS[args['report_class']]
    generator_kwargs = {}

    if generator_cls in (ConstantChanceReportGeneration, InvertValueReportGeneration):
        generator_kwargs['accuracy'] = args['accuracy']

    elif generator_cls is ContinousErrorReportGeneration:
        generator_kwargs['error_dist'] = torch.distributions.Uniform(
            args['err_min'],
            args['player_err_max']
        )

    report_generator = generator_cls(**generator_kwargs)
    return report_generator


def main(args):
    ### GAME PARAMETERS ###
    players_num = args.players_num
    report_strategy = ReportStrategy[args.strategy]

    real_values_dist = TRUE_VALUES_DISTRIBUTIONS[args.true_value_distribution]

    independent_report_args = extract_prefixed_args(args, 'independent_')
    independent_report_generation = get_generator(independent_report_args)

    player_report_args = extract_prefixed_args(args, 'player_')
    for_player_report_generation = get_generator(player_report_args)

    next_player_report_args = extract_prefixed_args(args, 'next_player_')
    next_player_report_generation = get_generator(next_player_report_args)

    ### GENERAL TRAINING PARAMETERS
    epoch_num = args.epoch_num
    learning_rate = args.learning_rate
    device = torch.device(args.device)
    if device.type == 'cuda' and torch.cuda.is_available():
        print("Training on GPU")
    else:
        device = torch.device('cpu')
        print("Training on CPU")

    # Scheduler that determines how quickly lagrangian becomes important when training.
    rho_sched = lambda t: 1

    ### NEURAL NETWORK
    num_hidden_layers = args.num_hidden_layers
    hidden_dim = args.hidden_dim
    if hidden_dim is None:
        hidden_dim = players_num

    if MODEL[args.model] is BaseModel:
        model = BaseModel(players_num, num_hidden_layers, hidden_dim=hidden_dim).to(device)
    elif MODEL[args.model] is DeepSetsModel:
        # TODO Add parameters to change number of hidden layers in DeepSetsModel subnetworks
        model = DeepSetsModel(players_num, report_strategy=report_strategy, hidden_dim=hidden_dim).to(device)
    else:
        raise NotImplementedError

    if args.load_model_path is not None:
        checkpoint = torch.load(args.load_model_path, map_location=device)
        model.load_state_dict(checkpoint)
        print(f"Loaded model from {args.load_model_path}")


    # TRAINER
    trainer_cls = TRAINER_GENERATORS[args.trainer]
    if trainer_cls in [DSICExactTrainer, BICExactTrainer, EPICExactTrainer]:
        trainer = trainer_cls(
            model=model,
            rho_scheduler=rho_sched,
            device=device,
            report_strategy=report_strategy,
            players_num=players_num,
            learning_rate=learning_rate,
            stop_on_zero_regret=args.stop_on_zero_regret,
        )
    else:
        trainer = trainer_cls(
            model=model,
            rho_scheduler=rho_sched,
            device=device,
            report_strategy=report_strategy,
            players_num=players_num,
            get_regrets_mode=GET_REGRETS_MODE[args.get_regrets_mode],
            learning_rate=learning_rate,
            stop_on_zero_regret=args.stop_on_zero_regret,
        )

    if trainer_cls in [DSICExactTrainer, BICExactTrainer, EPICExactTrainer]:
        if hasattr(independent_report_generation, 'accuracy'):
            trainer.independent_report_accuracy = independent_report_generation.accuracy
        else:
            raise NotImplementedError("accuracy attribute is not implemented")
        if hasattr(for_player_report_generation, 'accuracy'):
            trainer.for_player_report_accuracy = for_player_report_generation.accuracy
        else:
            raise NotImplementedError("accuracy attribute is not implemented")
        if hasattr(next_player_report_generation, 'accuracy'):
            trainer.next_player_report_accuracy = next_player_report_generation.accuracy
        else:
            raise NotImplementedError("accuracy attribute is not implemented")

    game_cls = GAMES[args.trainer]

    ### TRAINING
    if trainer_cls in [DSICExactTrainer, BICExactTrainer, EPICExactTrainer]:
        trainer.train(model, epoch_num)
        pass
    else:
        train_dataset_size = args.train_dataset_size
        train_batch_size = args.train_batch_size
        train_dataset = game_cls(
            dataset_size=train_dataset_size,
            players_num=players_num,
            real_values_dist=real_values_dist,
            independent_report_generation=independent_report_generation,
            for_player_report_generation=for_player_report_generation,
            report_strategy=report_strategy,
            for_next_player_report_generation=next_player_report_generation
        )
        train_dl = torch.utils.data.DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
        trainer.train(model, epoch_num, train_dl)

    ### EVALUATION TODO FIX
    if trainer_cls in [DSICExactTrainer, BICExactTrainer, EPICExactTrainer]:
        print('EVAL')
        argmax_mechanism = ArgmaxMechanism(players_num=players_num)
        # trainer.evaluate(argmax_mechanism)
        optimal_bic_mechanism = OptimalBICMechanism(
            players_num=players_num,
            self_report_accuracy=for_player_report_generation.accuracy,
            independent_report_accuracy=independent_report_generation.accuracy
        )
        # trainer.evaluate(optimal_bic_mechanism)

        if report_strategy is ReportStrategy.OTHER_REPORT:
            optimal_relaxed_BIC_peer_review_mechanism = OptimalRelaxedBICPeerReviewMechanism(
                players_num=players_num,
                for_player_report_accuracy=for_player_report_generation.accuracy,
                independent_report_accuracy=independent_report_generation.accuracy,
                next_player_report_accuracy=next_player_report_generation.accuracy
            )
            trainer.evaluate_print(optimal_relaxed_BIC_peer_review_mechanism)

        print(trainer.evaluate(model))

        deep_sets_trainer = DeepSetsTrainer(
            players_num=players_num, model=model, device=device, optimal_mechanism=optimal_bic_mechanism)

        print(deep_sets_trainer.evaluate())

        if trainer_cls is EPICExactTrainer and players_num == 3:
            good_epic_mechanism = GoodThreeEpicMechanism()
            trainer.evaluate(good_epic_mechanism)
            deep_sets_trainer_2 = DeepSetsTrainer(
                players_num=players_num, model=model, device=device, optimal_mechanism=good_epic_mechanism)
            print(deep_sets_trainer_2.evaluate())


    eval_dataset_size = args.eval_dataset_size
    eval_batch_size = args.eval_batch_size

    # Datasets
    eval_dataset = game_cls(
        dataset_size=eval_dataset_size,
        players_num=players_num,
        real_values_dist=real_values_dist,
        independent_report_generation=independent_report_generation,
        for_player_report_generation=for_player_report_generation,
        report_strategy=report_strategy,
        for_next_player_report_generation=next_player_report_generation
    )
    eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=eval_batch_size, shuffle=True)

    # Evaluation on actual case
    # # model_results = evaluate_model(model, eval_dl)
    # # argmax_results = evaluate_model(ArgmaxMechanism(players_num), eval_dl)
    #
    # print("Model results:")
    # print(model_results)
    # print("Argmax results:")
    # print(argmax_results)

    ### SAVE MODEL TO FILE
    if args.model_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = (
            f"model_{timestamp}_"
            f"p{args.players_num}_"
            f"hl{args.num_hidden_layers}_"
            f"hd{hidden_dim}_"
            f"ep{args.epoch_num}_"
            f"strat-{args.strategy}_"
            f"r-{args.independent_accuracy}_"
            f"p-{args.player_accuracy}_"
            f"q-{args.next_player_accuracy}_"
            f"cls-{args.model}_"
            f"trainer-{args.trainer}.pt"
        )
        model_path = Path("checkpoints/Graph_SelfReport_3_EPIC_3") / filename
    else:
        model_path = Path(args.model_path)

    # Create output directories if they don't exist
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the checkpoint
    torch.save(model.state_dict(), model_path)


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)
