import os
import itertools
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset, random_split


class DeepSetsTrainer:
    """
    Supervised trainer for DeepSetsModel.

    The OptimalBICMechanism is used as a teacher.
    DeepSetsModel learns to approximate its allocation probabilities.

    Input:
        [self_report_1, ..., self_report_n,
         referee_report_1, ..., referee_report_n]

    Target:
        [allocation_probability_1, ..., allocation_probability_n]
    """

    def __init__(
        self,
        model,
        optimal_mechanism,
        players_num,
        learning_rate=1e-3,
        batch_size=256,
        epochs=500,
        validation_split=0.2,
        weight_decay=1e-6,
        patience=40,
        min_delta=1e-8,
        device=None,
        output_is_logits=False,
        seed=42,
        save_path="best_deepsets_model.pt",
        max_enumeration_profiles=100000,
        samples_per_epoch=50000
    ):

        self.model = model
        self.optimal_mechanism = optimal_mechanism
        self.n = players_num

        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        self.patience = patience
        self.min_delta = min_delta
        self.output_is_logits = output_is_logits

        self.save_path = save_path
        self.max_enumeration_profiles = max_enumeration_profiles
        self.samples_per_epoch = samples_per_epoch

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.seed = seed

        self._set_seed(seed)

        self.model = self.model.to(self.device)

        self.optimal_mechanism = (
            self.optimal_mechanism.to(self.device)
        )

        self.optimal_mechanism.eval()

        # The teacher is never trained.
        for parameter in self.optimal_mechanism.parameters():
            parameter.requires_grad = False

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=10
        )

        self.criterion = nn.MSELoss()

        self.history = {
            "train_loss": [],
            "validation_loss": [],
            "learning_rate": []
        }

    # ---------------------------------------------------------
    # Reproducibility
    # ---------------------------------------------------------

    @staticmethod
    def _set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ---------------------------------------------------------
    # Dataset generation
    # ---------------------------------------------------------

    def _generate_exhaustive_profiles(self):
        """
        Generate all possible binary report profiles.

        There are 2^(2n) possible profiles.
        """

        number_of_profiles = 2 ** (2 * self.n)

        if number_of_profiles > self.max_enumeration_profiles:
            return None

        profiles = list(
            itertools.product([0, 1], repeat=2 * self.n)
        )

        return torch.tensor(
            profiles,
            dtype=torch.float64
        )

    def _generate_random_profiles(self, number_of_samples):
        """
        Generate random binary report profiles.

        Profiles are sampled uniformly from {0,1}^(2n).
        """

        return torch.randint(
            low=0,
            high=2,
            size=(number_of_samples, 2 * self.n),
            dtype=torch.float64
        )

    def _generate_dataset(self):
        """
        Generate input profiles and teacher allocation targets.
        """

        inputs = self._generate_exhaustive_profiles()

        if inputs is None:
            print(
                "Using random sampling because exhaustive "
                "enumeration would be too large."
            )

            inputs = self._generate_random_profiles(
                self.samples_per_epoch
            )

        else:
            print(
                f"Exhaustively generated {len(inputs)} profiles."
            )

        targets = []

        self.optimal_mechanism.eval()

        with torch.no_grad():

            for batch in torch.split(inputs, self.batch_size):

                batch = batch.to(self.device)

                batch_targets = self.optimal_mechanism(batch)

                targets.append(batch_targets.cpu())

        targets = torch.cat(targets, dim=0)

        return inputs.float(), targets.float()

    # ---------------------------------------------------------
    # Model output
    # ---------------------------------------------------------

    def _predict(self, inputs):
        """
        Get allocation probabilities from DeepSetsModel.

        If output_is_logits=True, apply softmax.
        Otherwise, assume the model already returns probabilities.
        """

        outputs = self.model(inputs)

        if outputs.shape != (inputs.shape[0], self.n):
            raise ValueError(
                f"Expected model output shape "
                f"({inputs.shape[0]}, {self.n}), "
                f"received {tuple(outputs.shape)}."
            )

        if self.output_is_logits:
            outputs = torch.softmax(outputs, dim=-1)

        return outputs

    # ---------------------------------------------------------
    # Training and validation
    # ---------------------------------------------------------

    def _train_epoch(self, loader):

        self.model.train()

        total_loss = 0.0
        total_samples = 0

        for inputs, targets in loader:

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            predictions = self._predict(inputs)

            loss = self.criterion(predictions, targets)

            loss.backward()

            self.optimizer.step()

            batch_size = inputs.shape[0]

            total_loss += loss.item() * batch_size
            total_samples += batch_size

        return total_loss / total_samples

    def _validate(self, loader):

        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():

            for inputs, targets in loader:

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                predictions = self._predict(inputs)

                loss = self.criterion(predictions, targets)

                batch_size = inputs.shape[0]

                total_loss += loss.item() * batch_size
                total_samples += batch_size

        return total_loss / total_samples

    # ---------------------------------------------------------
    # Main training procedure
    # ---------------------------------------------------------

    def train(self):

        print("Generating training dataset...")

        inputs, targets = self._generate_dataset()

        dataset = TensorDataset(inputs, targets)

        validation_size = int(
            len(dataset) * self.validation_split
        )

        training_size = len(dataset) - validation_size

        if training_size == 0 or validation_size == 0:
            raise ValueError(
                "Dataset is too small for the requested "
                "validation split."
            )

        train_dataset, validation_dataset = random_split(
            dataset,
            [training_size, validation_size],
            generator=torch.Generator().manual_seed(self.seed)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        best_validation_loss = float("inf")
        epochs_without_improvement = 0

        print("\nStarting training...")
        print(f"Device: {self.device}")
        print(f"Training samples: {training_size}")
        print(f"Validation samples: {validation_size}")

        for epoch in range(self.epochs):

            train_loss = self._train_epoch(train_loader)

            validation_loss = self._validate(
                validation_loader
            )

            self.scheduler.step(validation_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_loss)
            self.history["validation_loss"].append(
                validation_loss
            )
            self.history["learning_rate"].append(current_lr)

            if validation_loss < (
                best_validation_loss - self.min_delta
            ):

                best_validation_loss = validation_loss

                epochs_without_improvement = 0

                self.save_model()

            else:
                epochs_without_improvement += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:

                print(
                    f"Epoch [{epoch + 1}/{self.epochs}] "
                    f"Train loss: {train_loss:.8f} "
                    f"Validation loss: {validation_loss:.8f} "
                    f"LR: {current_lr:.2e}"
                )

            if epochs_without_improvement >= self.patience:

                print(
                    f"\nEarly stopping at epoch {epoch + 1}."
                )

                break

        print("\nTraining completed.")
        print(
            f"Best validation loss: "
            f"{best_validation_loss:.10f}"
        )

        self.load_model()

        return self.history

    # ---------------------------------------------------------
    # Saving and loading
    # ---------------------------------------------------------

    def save_model(self):

        directory = os.path.dirname(self.save_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        torch.save(
            self.model.state_dict(),
            self.save_path
        )

    def load_model(self):

        if os.path.exists(self.save_path):

            state_dict = torch.load(
                self.save_path,
                map_location=self.device,
                weights_only=True
            )

            self.model.load_state_dict(state_dict)

            self.model.eval()

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------


    def evaluate(self, inputs=None):
        """
        Compare DeepSets predictions with the optimal mechanism.

        Args:
            inputs: Optional tensor of shape (batch_size, 2*n)
                    or (2*n,). If None, evaluates all binary
                    vectors of length 2*n.

        Returns:
            Dictionary of evaluation metrics.
        """

        self.model.eval()
        self.optimal_mechanism.eval()

        # Generate all binary input profiles if none are provided
        if inputs is None:
            inputs = torch.tensor(
                list(itertools.product([0.0, 1.0], repeat=2 * self.n)),
                dtype=torch.float32
            )

        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)

        inputs = inputs.to(
            device=self.device,
            dtype=torch.float32
        )

        with torch.no_grad():
            predictions = self._predict(inputs)

            targets = self.optimal_mechanism(
                inputs.to(dtype=torch.float64)
            ).float()

            mse = torch.mean((predictions - targets) ** 2)
            mae = torch.mean(torch.abs(predictions - targets))
            max_error = torch.max(torch.abs(predictions - targets))

            probability_sum_error = torch.mean(
                torch.abs(predictions.sum(dim=-1) - 1.0)
            )

        return {
            "mse": mse.item(),
            "mae": mae.item(),
            "max_error": max_error.item(),
            "probability_sum_error": probability_sum_error.item()
        }
