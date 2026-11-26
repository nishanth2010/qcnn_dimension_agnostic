"""
Configuration for Dimension-Agnostic QCNN experiments.

All experimental knobs live here so that runs are reproducible and
so that a resource/accuracy sweep can be scripted without touching
model code.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json


@dataclass
class DataConfig:
    # MedMNIST subset flag, e.g. "pneumoniamnist", "bloodmnist",
    # "organamnist", "retinamnist"
    flag: str = "pneumoniamnist"
    # Image side length. MedMNIST v2 native is 28. MedMNIST+ also
    # offers 64 / 128 / 224.
    size: int = 28
    # Cap on samples per split. None = use everything.
    # Quantum simulation is slow; start small, scale up.
    n_train: Optional[int] = 2000
    n_val: Optional[int] = 500
    n_test: Optional[int] = 1000
    # Downsample the image before encoding. This is the thing the paper
    # argues AGAINST, so the default is None (no reduction). Set to an
    # int (e.g. 8) only to reproduce the downsampling baseline.
    downsample_to: Optional[int] = None
    normalize: bool = True
    seed: int = 42
    root: str = "./data"


@dataclass
class ModelConfig:
    # "amplitude"  -> exact loading of d features into ceil(log2 d) qubits
    # "angle"      -> one feature per qubit, needs feature reduction
    # "hybrid"     -> amplitude load + trainable re-upload blocks
    encoding: str = "amplitude"
    # Number of trainable encoding blocks interleaved with data loading.
    # This is the "trainable quantum encoding" contribution.
    n_encoding_layers: int = 2
    # Convolution ansatz repetitions per QCNN layer.
    n_conv_reps: int = 1
    # Pooling strategy across a non-power-of-two qubit register.
    #   "carry"  -> odd qubit out is carried to the next layer untouched
    #   "wrap"   -> odd qubit out is paired with the first qubit
    pooling: str = "carry"
    # Stop pooling when this many qubits remain; these are measured.
    n_readout_qubits: int = 1
    # Trainable per-feature scaling applied before embedding.
    trainable_scaling: bool = True
    seed: int = 42


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 0.05
    optimizer: str = "adam"          # "adam" | "nesterov" | "sgd"
    early_stopping_patience: Optional[int] = 8
    shots: Optional[int] = None      # None = analytic; int = shot noise
    # Depolarising noise probability for the noise-robustness sweep.
    # None = noiseless simulator.
    noise_p: Optional[float] = None
    seed: int = 42
    # Record accuracy on every minibatch, not just every epoch. Needed for
    # the dense-scatter dynamics figure; costs one extra forward pass per
    # batch (~6% more training time).
    log_per_batch: bool = False


@dataclass
class ExperimentConfig:
    name: str = "dim_agnostic_qcnn"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    out_dir: str = "./results"
    # Feature dimensions used for the dimension-agnostic scaling study.
    # Deliberately includes non-powers-of-two.
    scaling_dims: List[int] = field(
        default_factory=lambda: [16, 25, 49, 64, 100, 144, 196, 256, 400, 784]
    )
    # Qubit budgets for the resource/accuracy Pareto figure.
    qubit_budgets: List[int] = field(default_factory=lambda: [4, 5, 6, 7, 8, 9, 10])
    # Noise levels for the robustness figure.
    noise_levels: List[float] = field(
        default_factory=lambda: [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
    )
    # Density-matrix simulation costs 4^n. Cap the register used for the
    # noise sweep; set to None to force the full size (very slow).
    noise_max_qubits: Optional[int] = 8

    def to_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    def summary(self) -> str:
        return (
            f"{self.name} | {self.data.flag} @ {self.data.size}px | "
            f"encoding={self.model.encoding} | "
            f"enc_layers={self.model.n_encoding_layers} | "
            f"pooling={self.model.pooling} | epochs={self.train.epochs}"
        )
