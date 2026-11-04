import torch
from torch import nn

from Game import Model

import re
import torch
from torch import nn
import matplotlib.pyplot as plt

from Game.trainer import ReportStrategy


def get_model(path: str) -> nn.Module:
    filename = path.split("/")[-1]
    match = re.search(r"_p(\d+)_hl(\d+)_hd(\d+)", filename)
    if not match:
        raise ValueError(f"Cannot extract model parameters from filename: {filename}")
    players_num = int(match.group(1))
    hidden_layers = int(match.group(2))
    hidden_dim = int(match.group(3))
    model = Model(
        players_num=players_num,
        hidden_layers=hidden_layers,
        hidden_dim=hidden_dim
    )
    state_dict = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_report_strategy(filename: str) -> ReportStrategy:
    match = re.search(r"_strat-([A-Z_]+)_", filename)

    if not match:
        raise ValueError(f"Could not extract report strategy from {filename}")

    strategy_name = match.group(1)

    try:
        return ReportStrategy[strategy_name]
    except KeyError:
        raise ValueError(f"Unknown report strategy: {strategy_name}")


def plot_allocation_wrapper(
        model,
        resolution=200,
        save_path="heatmaps.png",
        report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT
):
    x = torch.linspace(0, 1, resolution)
    y = torch.linspace(0, 1, resolution)
    X, Y = torch.meshgrid(x, y, indexing="xy")

    if report_strategy == ReportStrategy.SELF_REPORT:
        input_combinations = [
            (X, Y, X, Y),
            (X, Y, X, 1 - Y),
            (X, Y, 1 - X, Y),
            (X, Y, 1 - X, 1 - Y)
        ]
    else:
        input_combinations = [
            (X, Y, Y, X),
            (X, Y, 1-Y, X),
            (X, Y, Y, 1-X),
            (X, Y, 1 - Y, 1 - X)
        ]
    plot_allocation_heatmaps(model, resolution, save_path, input_combinations)


def plot_allocation_heatmaps(
        model,
        resolution=200,
        save_path="heatmaps.png",
        input_combinations=None
):
    if input_combinations is None:
        input_combinations = []
    model.eval()

    titles = [
        "Independent reports agree \n with player reports.",
        "Independent report agrees \n with first player report.",
        "Independent report agrees \n with second player report",
        "Independent reports disagree \n with player reports."
    ]

    device = next(model.parameters(), torch.empty(0)).device

    # Evaluate model for all four combinations
    results = []

    with torch.no_grad():
        for combination in input_combinations:
            inputs = torch.stack(
                [v.flatten() for v in combination],
                dim=1
            ).to(device)

            outputs = model(inputs)

            Z = outputs[:, 0].cpu().numpy().reshape(
                resolution, resolution
            )

            results.append(Z)

    # Use the same color scale for all heatmaps
    vmin = min(z.min() for z in results)
    vmax = max(z.max() for z in results)

    # Create combined figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    for ax, Z, title in zip(axes.flat, results, titles):
        im = ax.imshow(
            Z,
            extent=[0, 1, 0, 1],
            origin="lower",
            aspect="equal",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax
        )

        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.subplots_adjust(
        wspace=0.4,  # Horizontal spacing
        hspace=0.4  # Vertical spacing
    )

    # Shared colorbar
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        label="Probability of choosing first player",
        shrink=0.85
    )

    fig.suptitle("Mechanism output heatmaps", fontsize=16)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
