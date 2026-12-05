import csv
import os
import re
import torch
from torch import nn
import matplotlib.pyplot as plt
import pandas as pd

from Game.Evaluation.utility_functions import epic_3_own_report_utility, bic_other_report_utility, dsic_utility
from Game.Models import DeepSetsModel, BaseModel
from Game.Trainers import EPICExactTrainer, BICExactTrainer, DSICExactTrainer
from Game.Trainers.EmpiricalLagrangianTrainer import ReportStrategy


def get_model(path: str, model_cls, report_strategy) -> nn.Module:
    filename = path.split("/")[-1]
    match = re.search(r"_p(\d+)_hl(\d+)_hd(\d+)", filename)
    if not match:
        raise ValueError(f"Cannot extract model parameters from filename: {filename}")
    players_num = int(match.group(1))
    hidden_layers = int(match.group(2))
    hidden_dim = int(match.group(3))
    if model_cls is DeepSetsModel:
        model = model_cls(
            players_num=players_num,
            hidden_dim=hidden_dim,
            report_strategy=report_strategy
        )
    elif model_cls is BaseModel:
        model = model_cls(
            players_num=players_num,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim
        )
    else:
        raise ValueError(f"Unknown model class: {model_cls}")
    state_dict = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def model_utility(model: nn.Module, trainer):
    utility, regrets = trainer.evaluate(model)
    print(regrets)
    return utility


def get_model_utilities(model_folder: str, device: torch.device):
    results = []

    # Match model filenames
    pattern = re.compile(
        r"model_(\d{8}_\d{6})_"
        r"p(\d+)_hl(\d+)_hd(\d+)_ep(\d+)_"
        r"strat-(.+?)_"
        r"r-([\d.]+)_p-([\d.]+)_q-([\d.]+)_"
        r"cls-(.+?)_trainer-(.+?)\.pt$"
    )

    for filename in sorted(os.listdir(model_folder)):
        match = pattern.match(filename)

        if not match:
            continue

        (
            timestamp,
            players_num,
            hidden_layers,
            hidden_dim,
            epoch_num,
            report_strategy_read,
            r,
            p,
            q,
            model_cls_read,
            trainer_read,
        ) = match.groups()

        players_num = int(players_num)
        r = float(r)
        p = float(p)
        q = float(q)

        # Report strategy
        if report_strategy_read == 'SELF_REPORT':
            report_strategy = ReportStrategy.SELF_REPORT
        elif report_strategy_read == 'OTHER_REPORT':
            report_strategy = ReportStrategy.OTHER_REPORT
        else:
            raise ValueError(f"Unknown report strategy: {report_strategy_read}")

        # Model class
        if model_cls_read == 'DeepSetsModel':
            model_cls = DeepSetsModel
        elif model_cls_read == 'BaseModel':
            model_cls = BaseModel
        else:
            raise ValueError(f"Unknown model class: {model_cls_read}")

        # Trainer class
        if trainer_read == 'EPICExact':
            trainer_cls = EPICExactTrainer
        elif trainer_read == 'BICExact':
            trainer_cls = BICExactTrainer
        elif trainer_read == 'DSICExact':
            trainer_cls = DSICExactTrainer
        else:
            raise ValueError(f"Unknown trainer: {trainer_read}")

        # Load model
        path = os.path.join(model_folder, filename)
        model = get_model(path, model_cls, report_strategy)
        model = model.to(device)

        # Create trainer
        print(trainer_cls)
        trainer = trainer_cls(
            model=model,
            device=device,
            report_strategy=report_strategy,
            players_num=players_num,
        )

        # Set reporting accuracies
        trainer.independent_report_accuracy = r
        trainer.for_player_report_accuracy = p
        trainer.next_player_report_accuracy = q

        # Evaluate utility
        utility = model_utility(model, trainer)

        results.append((r, utility.item()))

        print(f"{filename}: r={r}, utility={utility}")

    # Sort results by r
    results.sort(key=lambda x: x[0])

    # Save results to CSV
    output_path = os.path.join(model_folder, "model_utilities.csv")

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["r", "utility"])
        writer.writerows(results)

    print(f"\nSaved {len(results)} results to {output_path}")

    return results


def read_model_utilities(utilities_path: str):
    df = pd.read_csv(utilities_path)

    # Sort by independent report accuracy
    df = df.sort_values(by="r")

    r = df["r"].to_list()
    y = df["utility"].to_list()

    return r, y


def utility_graph(
        _r1, _y1, _label1,
        _r2, _y2, _label2,
        description,
        save_path=None,
        end_r: float = 1.
):
    plt.figure(figsize=(8, 5))

    plt.plot(_r2, _y2, label=_label2, linewidth=2, marker='.', markersize=1)
    plt.plot(_r1, _y1, label=_label1, linewidth=2, marker='o', linestyle='None')

    plt.xlabel('Independent report accuracy')
    plt.ylabel('Utility')
    plt.title(description)
    plt.grid(True)
    plt.legend()
    plt.xlim(0.5, end_r)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    plt.show()
    plt.close()


def utility_graph_2(
        _r1, _y1, _label1,
        _r2, _y2, _label2,
        _r3, _y3, _label3,
        description,
        save_path=None,
        end_r: float = 1.
):
    plt.figure(figsize=(8, 5))

    plt.plot(_r2, _y2, label=_label2, linewidth=2, marker='.', markersize=1)
    plt.plot(_r1, _y1, label=_label1, linewidth=2, marker='o', linestyle='None')
    plt.plot(_r3, _y3, label=_label3, linewidth=2, marker='o', linestyle='None')

    plt.xlabel('Independent report accuracy')
    plt.ylabel('Utility')
    plt.title(description)
    plt.grid(True)
    plt.legend()
    plt.xlim(0.5, end_r)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    plt.show()
    plt.close()


def utility_graph_3(
        _r1, _y1, _label1,
        _r2, _y2, _label2,
        _r3, _y3, _label3,
        _r4, _y4, _label4,
        description,
        save_path=None,
        end_r=1.
):
    plt.figure(figsize=(8, 5))

    plt.plot(_r1, _y1, label=_label1, linewidth=5, marker='s', linestyle='None')
    plt.plot(_r2, _y2, label=_label2, linewidth=2, marker='d', linestyle='None')
    plt.plot(_r3, _y3, label=_label3, linewidth=2, marker='.', markersize=1)
    plt.plot(_r4, _y4, label=_label4, linewidth=2, marker='.', markersize=1)

    plt.xlabel('Independent report accuracy')
    plt.ylabel('Utility')
    plt.title(description)
    plt.grid(True)
    plt.legend()
    plt.xlim(0.5, end_r)

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    plt.show()
    plt.close()


def get_theoretical_utilites(utility_function, players_num, p, q, resolution, end_r=1.):
    r = torch.arange(start=0.5, end=end_r, step=0.5 / resolution)

    y = [utility_function(players_num, p, q, _r) for _r in r]
    y = torch.stack(y)

    return r, y


if __name__ == "__main__":
    models_path_bic = 'checkpoints/Graph_SelfReport_3_EPIC_2'
    models_path_epic = 'checkpoints/Graph_PeerReport_3_EPIC'
    device = torch.device('cuda:0')

    get_model_utilities(models_path_bic, device)
    get_model_utilities(models_path_epic, device)

    utilites_path = 'checkpoints/Graph_SelfReport_3_EPIC_2/model_utilities.csv'
    r1, y1 = read_model_utilities(utilites_path)
    label1 = 'Utility of trained EPIC models'
    print(r1, y1)

    # utilites_path = 'checkpoints/Graph_PeerReport_3_EPIC/model_utilities.csv'
    # r2, y2 = read_model_utilities(utilites_path)
    # label2 = 'Trained EPIC models'

    r2, y2 = get_theoretical_utilites(epic_3_own_report_utility, 3, 1., 0.8, 1000, 1)
    label2 = 'Utility achieved by the example mechanism from [2]'

    # r4, y4 = get_theoretical_utilites(dsic_utility, 3, 0.9, 0.8, 1000, 0.8)
    # label4 = 'Utility achieved by the DSIC mechanism'

    utility_graph(
        r1, y1, label1,
        r2, y2, label2,
        'Comparison of utilities achieved by trained models and the mechanism from [2]',
        'images/EPIC_comparison.png',
    )
