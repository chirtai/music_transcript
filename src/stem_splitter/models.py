"""Download, check and build the separation networks."""

import hashlib
import logging
import shutil
import sys
import urllib.request
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from stem_splitter.config import (
    HYPERACE_CODE,
    HYPERACE_CONFIG,
    HYPERACE_WEIGHTS,
    SW_CONFIG,
    SW_WEIGHTS,
    ModelFile,
    Settings,
)

logger = logging.getLogger(__name__)

# The order in which each network returns its stems.
SW_STEMS = ("bass", "drums", "other", "vocals", "guitar", "piano")
HYPERACE_STEMS = ("vocals",)

DOWNLOAD_TIMEOUT_SECONDS = 60
# Attention scores computed at once. Tuned on a GPU with 4 GB of memory.
INITIAL_ATTENTION_BUDGET = 70e6
MINIMUM_ATTENTION_BUDGET = 10e6


class ModelFileError(Exception):
    """A model file does not have the expected content."""


def select_device() -> torch.device:
    """Return the Intel GPU if there is one, otherwise the CPU."""
    if torch.xpu.is_available():
        return torch.device("xpu")
    logger.warning("No supported GPU found. Using the CPU, which is much slower.")
    return torch.device("cpu")


class Attend(nn.Module):
    """Standard attention with the arguments that the networks pass.

    It replaces the class of audio-separator, which leaves out the PyTorch
    kernel for Intel GPUs.
    """

    def __init__(
        self, dropout: float = 0.0, flash: bool = False, scale: float | None = None
    ) -> None:
        super().__init__()
        if scale is not None:
            raise ValueError("A custom attention scale is not supported.")

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(query, key, value)


class MemoryLimits:
    """How much GPU memory a network may use. Lowered when the GPU is full."""

    def __init__(self) -> None:
        self.attention_budget = INITIAL_ATTENTION_BUDGET
        self.keep_layers_in_ram = False

    def lower(self) -> bool:
        """Take the next step to save memory. Return False if none is left."""
        if self.attention_budget > MINIMUM_ATTENTION_BUDGET:
            self.attention_budget /= 2
            logger.warning(
                "GPU full: attention budget lowered to %.0f", self.attention_budget
            )
            return True
        if not self.keep_layers_in_ram:
            self.keep_layers_in_ram = True
            logger.warning("GPU full: data between layers moved to RAM")
            return True
        return False


class GroupedTransformer(nn.Module):
    """Run a transformer on a few rows at a time to save memory.

    Rows do not affect each other, so the result stays the same.
    """

    def __init__(
        self, transformer: nn.Module, limits: MemoryLimits, is_last: bool
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.limits = limits
        self.is_last = is_last
        self.heads = transformer.layers[0][0].heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = next(self.transformer.parameters()).device
        rows, length, _ = x.shape
        scores_per_row = self.heads * length**2
        group = max(1, int(self.limits.attention_budget // scores_per_row))

        output_device = "cpu" if self.limits.keep_layers_in_ram else device
        output = torch.empty_like(x, device=output_device)
        for start in range(0, rows, group):
            rows_in_group = x[start : start + group].to(device)
            output[start : start + group] = self.transformer(rows_in_group)
        # The rest of the network expects its input on the GPU.
        return output.to(device) if self.is_last else output


class WindowModel:
    """Run a network on one window, using less GPU memory if it is full."""

    def __init__(
        self, network: nn.Module, limits: MemoryLimits, device: torch.device
    ) -> None:
        self._network = network.eval().to(device)
        self._limits = limits
        self._device = device

    @torch.no_grad()
    def __call__(self, window: torch.Tensor) -> torch.Tensor:
        """Map [2, samples] to [stems, 2, samples]. Both are in RAM."""
        while True:
            try:
                return self._run(window, self._device)
            except torch.OutOfMemoryError:
                pass
            # Outside the except block, because the exception keeps the tensors
            # of the failed attempt alive.
            if self._device.type == "xpu":
                torch.xpu.empty_cache()
            if not self._limits.lower():
                break

        logger.warning("GPU full: this window runs on the CPU")
        self._network.to("cpu")
        try:
            return self._run(window, torch.device("cpu"))
        finally:
            self._network.to(self._device)

    def _run(self, window: torch.Tensor, device: torch.device) -> torch.Tensor:
        output = self._network(window[None].to(device)).float().cpu()
        # Networks with a single stem leave out the stem dimension.
        return output.reshape(-1, *window.shape)


def load_sw(settings: Settings, device: torch.device) -> WindowModel:
    """Load BS-RoFormer-SW, which separates all stems in SW_STEMS."""
    # Imported here because it takes seconds.
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer

    bs_roformer.Attend = Attend
    return _load(
        bs_roformer.BSRoformer,
        fetch_model_file(SW_CONFIG, settings.model_dir),
        fetch_model_file(SW_WEIGHTS, settings.model_dir),
        device,
    )


def load_hyperace(settings: Settings, device: torch.device) -> WindowModel:
    """Load BS-RoFormer HyperACE v2, which separates only the vocals."""
    # Check every file before running the downloaded code.
    code_path = fetch_model_file(HYPERACE_CODE, settings.model_dir)
    config_path = fetch_model_file(HYPERACE_CONFIG, settings.model_dir)
    weights_path = fetch_model_file(HYPERACE_WEIGHTS, settings.model_dir)
    module = _run_hyperace_code(code_path)
    return _load(module.BSRoformer, config_path, weights_path, device)


def fetch_model_file(file: ModelFile, directory: Path) -> Path:
    """Return the path of a model file, downloading it if it is missing.

    Raise ModelFileError if the checksum is wrong.
    """
    path = directory / file.filename
    if path.exists():
        _verify(path, file)
        return path

    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    logger.info("Downloading %s", file.url)
    try:
        with (
            urllib.request.urlopen(
                file.url, timeout=DOWNLOAD_TIMEOUT_SECONDS
            ) as response,
            partial.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        _verify(partial, file)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def _verify(path: Path, file: ModelFile) -> None:
    with path.open("rb") as content:
        digest = hashlib.file_digest(content, "sha256").hexdigest()
    if digest != file.sha256:
        raise ModelFileError(f"{path} does not have the expected checksum.")


def _run_hyperace_code(path: Path) -> ModuleType:
    # The file imports Attend from a package of the project it was written for.
    for name in ("models", "models.bs_roformer", "models.bs_roformer.attend"):
        sys.modules[name] = ModuleType(name)
    sys.modules["models.bs_roformer.attend"].Attend = Attend

    module = ModuleType("hyperace_v2_voc")
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


class _ConfigLoader(yaml.SafeLoader):
    """A safe YAML loader that also accepts the tuples in the model configs."""


_ConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def _load(
    network_class: type[nn.Module],
    config_path: Path,
    weights_path: Path,
    device: torch.device,
) -> WindowModel:
    config = yaml.load(config_path.read_text(), _ConfigLoader)["model"]
    # Checkpointing saves memory only while training.
    config["use_torch_checkpoint"] = False
    network = network_class(**config)
    # weights_only stops the file from running code.
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    network.load_state_dict(weights.get("state_dict", weights))

    limits = MemoryLimits()
    for block_index, block in enumerate(network.layers):
        for index, transformer in enumerate(block):
            is_last = (
                block_index == len(network.layers) - 1 and index == len(block) - 1
            )
            block[index] = GroupedTransformer(transformer, limits, is_last)
    return WindowModel(network, limits, device)
