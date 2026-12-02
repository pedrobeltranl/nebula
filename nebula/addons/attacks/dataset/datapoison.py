"""
This module provides classes for data poisoning attacks in datasets, allowing for the simulation of
data poisoning by adding noise or modifying specific data points.

Classes:
- SamplePoisoningAttack: Main attack class that implements the DatasetAttack interface
- DataPoisoningStrategy: Abstract base class for poisoning strategies
- TargetedSamplePoisoningStrategy: Implementation for targeted poisoning (X pattern)
- NonTargetedSamplePoisoningStrategy: Implementation for non-targeted poisoning (noise-based)
"""

import copy
import logging
import random
from abc import ABC, abstractmethod
from typing import Dict, TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from skimage.util import random_noise

from nebula.addons.attacks.dataset.datasetattack import DatasetAttack

if TYPE_CHECKING:
    from torch.utils.data import Dataset


class DataPoisoningStrategy(ABC):
    """Abstract base class for poisoning strategies."""

    @abstractmethod
    def poison_data(
        self,
        dataset,
        indices: list[int],
        poisoned_percent: float,
        poisoned_noise_percent: float,
    ) -> "Dataset":
        """
        Abstract method to poison data in the dataset.

        Args:
            dataset: The dataset to modify
            indices: List of indices to consider for poisoning
            poisoned_percent: Percentage of data to poison (0-100)
            poisoned_noise_percent: Percentage of noise to apply (0-100)

        Returns:
            Modified dataset with poisoned data
        """
        pass

    def _convert_to_tensor(self, data: torch.Tensor | Image.Image | tuple) -> torch.Tensor:
        """
        Convert input data to tensor format.

        Args:
            data: Input data that can be a tensor, PIL Image, or tuple

        Returns:
            Tensor representation of the input data
        """
        if isinstance(data, tuple):
            data = data[0]

        if isinstance(data, Image.Image):
            return torch.tensor(np.array(data))
        elif isinstance(data, torch.Tensor):
            return data
        else:
            return torch.tensor(data)

    def _handle_single_point(self, tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """
        Handle single point tensors by reshaping them.

        Args:
            tensor: Input tensor

        Returns:
            Tuple of (reshaped tensor, is_single_point flag)
        """
        is_single_point = False
        if len(tensor.shape) == 0:
            tensor = tensor.view(-1)
            is_single_point = True
        return tensor, is_single_point


class NonTargetedSamplePoisoningStrategy(DataPoisoningStrategy):
    """Implementation of non-targeted poisoning strategy using noise."""

    def __init__(self, noise_type: str):
        """
        Initialize non-targeted poisoning strategy.

        Args:
            noise_type: Type of noise to apply (salt, gaussian, s&p, nlp_rawdata)
        """
        self.noise_type = noise_type.lower()

    def apply_noise(self, t: torch.Tensor | Image.Image, poisoned_noise_percent: float) -> torch.Tensor:
        """
        Applies noise to a tensor based on the specified noise type and poisoning percentage.

        Args:
            t: The input tensor or PIL Image to which noise will be applied
            poisoned_noise_percent: The percentage of noise to be applied (0-100)

        Returns:
            The tensor with noise applied
        """
        t = self._convert_to_tensor(t)
        t, is_single_point = self._handle_single_point(t)

        arr = t.detach().cpu().numpy()
        poisoned_ratio = poisoned_noise_percent / 100.0

        logging.info(
            f"[{self.__class__.__name__}] Applying noise to data with noise type: {self.noise_type} and amount: {poisoned_ratio} (float)"
        )

        if self.noise_type == "salt":
            poisoned = torch.tensor(random_noise(arr, mode=self.noise_type, amount=poisoned_ratio))
        elif self.noise_type == "gaussian":
            poisoned = torch.tensor(random_noise(arr, mode=self.noise_type, mean=0, var=poisoned_ratio, clip=True))
        elif self.noise_type == "s&p":
            poisoned = torch.tensor(random_noise(arr, mode=self.noise_type, amount=poisoned_ratio))
        elif self.noise_type == "nlp_rawdata":
            poisoned = self.poison_to_nlp_rawdata(arr, poisoned_ratio)
        else:
            logging.info(f"ERROR: noise_type '{self.noise_type}' not supported in data poison attack.")
            return t

        if is_single_point:
            poisoned = poisoned[0]

        return poisoned

    def poison_to_nlp_rawdata(self, text_data: list, poisoned_ratio: float) -> list:
        """
        Poisons NLP data by setting word vectors to zero with a given probability.

        Args:
            text_data: List of word vectors
            poisoned_ratio: Fraction of non-zero vectors to set to zero

        Returns:
            Modified text data with some word vectors set to zero
        """
        non_zero_vector_indice = [i for i in range(0, len(text_data)) if text_data[i][0] != 0]
        non_zero_vector_len = len(non_zero_vector_indice)

        num_poisoned_token = int(poisoned_ratio * non_zero_vector_len)
        if num_poisoned_token == 0 or num_poisoned_token > non_zero_vector_len:
            return text_data

        poisoned_token_indice = random.sample(non_zero_vector_indice, num_poisoned_token)
        zero_vector = torch.Tensor(np.zeros(len(text_data[0][0])))
        for i in poisoned_token_indice:
            text_data[i] = zero_vector
        return text_data

    def poison_data(
        self,
        dataset,
        indices: list[int],
        poisoned_percent: float,
        poisoned_noise_percent: float,
    ) -> "Dataset":
        """
        Applies noise-based poisoning to the dataset.

        Args:
            dataset: The dataset to modify
            indices: List of indices to consider for poisoning
            poisoned_percent: Percentage of data to poison (0-100)
            poisoned_noise_percent: Percentage of noise to apply (0-100)

        Returns:
            Modified dataset with poisoned data
        """
        logging.info(f"[{self.__class__.__name__}] Poisoning data with noise type: {self.noise_type}")
        new_dataset = copy.deepcopy(dataset)
        if not isinstance(new_dataset.targets, np.ndarray):
            new_dataset.targets = np.array(new_dataset.targets)
        else:
            new_dataset.targets = new_dataset.targets.copy()

        num_indices = len(indices)
        num_poisoned = int(poisoned_percent * num_indices / 100.0)

        if num_indices == 0 or num_poisoned > num_indices:
            return new_dataset

        poisoned_indices = random.sample(indices, num_poisoned)
        logging.info(f"Number of poisoned samples: {num_poisoned}")

        for i in poisoned_indices:
            t = new_dataset.data[i]
            poisoned = self.apply_noise(t, poisoned_noise_percent)

            if isinstance(poisoned, torch.Tensor):
                poisoned = poisoned.detach().cpu().numpy()

            if isinstance(t, tuple):
                poisoned = (poisoned, t[1])

            new_dataset.data[i] = poisoned

        return new_dataset


class TargetedSamplePoisoningStrategy(DataPoisoningStrategy):
    """Implementation of targeted poisoning strategy using X pattern."""

    BLEND_ALPHA = 0.2  # opacity of the "blend" trigger (Chen et al. 2017 use 0.1-0.2)

    def __init__(self, target_label: int, trigger_type: str = "x"):
        """
        Initialize targeted poisoning strategy.

        Args:
            target_label: The label to target for poisoning
            trigger_type: "x" (10x10 X, top-left; default), "square" (4x4 solid patch, bottom-right) or
                "blend" (fixed random pattern blended over the whole image)
        """
        self.target_label = target_label
        self.trigger_type = (trigger_type or "x").lower()
        if self.trigger_type not in ("x", "square", "blend"):
            raise ValueError(f"Unknown trigger_type {trigger_type!r}")

    @staticmethod
    def _blend_pattern(shape, pattern_value):
        """Fixed (seeded) uniform-noise pattern of shape (C, H, W), identical for every node and evaluation."""
        g = torch.Generator().manual_seed(12345)
        return torch.rand(tuple(shape), generator=g) * pattern_value

    def apply_trigger(self, img: torch.Tensor | Image.Image) -> torch.Tensor:
        return self.add_x_to_image(img)

    def add_x_to_image(self, img: torch.Tensor | Image.Image) -> torch.Tensor:
        """
        Adds a 10x10 pixel 'X' mark to the top-left corner of an image.

        Args:
            img: Input image tensor or PIL Image

        Returns:
            Modified image with X pattern
        """
        logging.info(f"[{self.__class__.__name__}] Adding X pattern to image")
        img = self._convert_to_tensor(img)
        img, is_single_point = self._handle_single_point(img)

        # Handle batch dimension if present
        if len(img.shape) > 3:
            batch_size = img.shape[0]
            img = img.view(-1, *img.shape[-3:])
        else:
            batch_size = 1

        # FIX: Handle HWC (32, 32, 3) vs CHW (3, 32, 32) mismatch
        was_hwc = False
        if img.shape[-1] in [1, 3] and img.shape[-2] >= 10:
             # Likely HWC
             was_hwc = True
             # Permute last 3 dims from (H, W, C) to (C, H, W)
             # Handle batch dim if present (N, H, W, C) -> (N, C, H, W)
             dims = list(range(img.ndim))
             new_dims = dims[:-3] + [dims[-1], dims[-3], dims[-2]]
             img = img.permute(*new_dims)

        # Ensure image is large enough (Now safely CHW)
        if img.shape[-2] < 10 or img.shape[-1] < 10:
             # Only log ONCE per round/batch to avoid spam
             # logging.warning(f"Image too small for X pattern: {img.shape}")
             # Return original shape
             if was_hwc:
                 dims = list(range(img.ndim))
                 # (N, C, H, W) -> (N, H, W, C)
                 inv_dims = dims[:-3] + [dims[-2], dims[-1], dims[-3]]
                 img = img.permute(*inv_dims)
             return img

        # Determine if image is normalized (0-1) or not (0-255)
        is_normalized = img.max() <= 1.0
        pattern_value = 1.0 if is_normalized else 255.0

        if self.trigger_type == "square":
            img[..., -4:, -4:] = pattern_value
        elif self.trigger_type == "blend":
            pat = self._blend_pattern(img.shape[-3:], pattern_value)
            img = (img.float() * (1 - self.BLEND_ALPHA) + pat * self.BLEND_ALPHA).to(img.dtype)
        else:
            # Create X pattern
            for i in range(0, 10):
                for j in range(0, 10):
                    if i + j == 9 or i == j:
                        # Last two dims are H, W (CHW, or HW for grayscale datasets stored without a
                        # channel dim: the former ">= 3" check silently skipped MNIST/FMNIST/EMNIST)
                        if len(img.shape) >= 2:
                            img[..., i, j] = pattern_value

        # Restore batch dimension if it was present
        if batch_size > 1:
            img = img.view(batch_size, *img.shape[1:])

        # Restore HWC if needed
        if was_hwc:
             dims = list(range(img.ndim))
             inv_dims = dims[:-3] + [dims[-2], dims[-1], dims[-3]]
             img = img.permute(*inv_dims)

        if is_single_point:
            img = img[0]

        return img

    def poison_data(
        self,
        dataset,
        indices: list[int],
        poisoned_percent: float,
        poisoned_noise_percent: float,
    ) -> "Dataset":
        """
        Applies X-pattern poisoning to targeted samples.
        It takes a percentage (poisoned_percent) of ALL samples, adds the X pattern,
        and forces their label to target_label.
        """
        logging.info(f"[{self.__class__.__name__}] Poisoning {poisoned_percent}% of data with X pattern for target label: {self.target_label}")
        new_dataset = copy.deepcopy(dataset)
        if not isinstance(new_dataset.targets, np.ndarray):
            new_dataset.targets = np.array(new_dataset.targets)
        else:
            new_dataset.targets = new_dataset.targets.copy()

        num_indices = len(indices)
        num_poisoned = int(poisoned_percent * num_indices / 100.0)

        if num_indices == 0 or num_poisoned == 0:
            return new_dataset

        # Select random indices to poison from the provided pool
        poisoned_indices = random.sample(indices, num_poisoned)
        logging.info(f"[{self.__class__.__name__}] Number of samples poisoned (pattern + label flip): {num_poisoned}")

        for i in poisoned_indices:
            t = new_dataset.data[i]
            # Add the trigger pattern
            poisoned = self.add_x_to_image(t)

            if isinstance(poisoned, torch.Tensor):
                poisoned = poisoned.detach().cpu().numpy()

            if isinstance(t, tuple):
                poisoned = (poisoned, t[1])

            # Force the label to the malicious target
            new_dataset.data[i] = poisoned
            new_dataset.targets[i] = self.target_label

        return new_dataset


class SamplePoisoningAttack(DatasetAttack):
    """
    Implements a data poisoning attack on a training dataset.
    """

    def __init__(self, engine, attack_params: Dict):
        """
        Initialize the sample poisoning attack.

        Args:
            engine: The engine managing the attack context
            attack_params: Dictionary containing attack parameters
        """
        try:
            round_start = int(attack_params["round_start_attack"])
            round_stop = int(attack_params["round_stop_attack"])
            attack_interval = int(attack_params["attack_interval"])
        except KeyError as e:
            raise ValueError(f"Missing required attack parameter: {e}")
        except ValueError:
            raise ValueError("Invalid value in attack_params. Ensure all values are integers.")

        super().__init__(engine, round_start, round_stop, attack_interval)
        self.datamodule = engine._trainer.datamodule
        self.poisoned_percent = float(attack_params["poisoned_sample_percent"])
        self.poisoned_noise_percent = float(attack_params["poisoned_noise_percent"])

        # Create the appropriate strategy based on whether the attack is targeted
        if attack_params.get("targeted", False):
            target_label = int(attack_params.get("target_label") or attack_params.get("targetLabel", 4))
            self.strategy = TargetedSamplePoisoningStrategy(target_label, attack_params.get("trigger_type", "x"))
        else:
            noise_type = (attack_params.get("noise_type") or attack_params.get("noiseType", "Gaussian")).lower()
            self.strategy = NonTargetedSamplePoisoningStrategy(noise_type)

    def get_malicious_dataset(self):
        """
        Creates a malicious dataset by poisoning selected data points.

        Returns:
            Dataset: The modified dataset with poisoned data
        """
        return self.strategy.poison_data(
            self.datamodule.train_set,
            self.datamodule.train_set_indices,
            self.poisoned_percent,
            self.poisoned_noise_percent,
        )
