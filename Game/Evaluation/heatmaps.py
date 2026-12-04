import torch
from matplotlib import pyplot as plt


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
