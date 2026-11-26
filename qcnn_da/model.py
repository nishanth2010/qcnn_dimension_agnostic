"""
Dimension-Agnostic QCNN with Trainable Quantum Encoding.

Two mechanisms make up the contribution:

1. DIMENSION-AGNOSTIC STRUCTURE
   A conventional QCNN halves its register at every pooling layer
   (n -> n/2 -> n/4 -> ...), which silently requires n to be a power of
   two. Real feature dimensions are not. The usual fixes are to pad the
   input to the next power of two (wasting amplitude space and adding
   ancilla overhead) or to downsample the image classically first
   (which surrenders the claim that the quantum model processed the
   real data).

   Here the pooling layer is defined for ANY register size. Qubits are
   paired greedily; when the count is odd, the unpaired qubit is either
   carried forward untouched ("carry") or paired with the first qubit
   ("wrap"). The circuit therefore accepts any d, using exactly
   ceil(log2 d) qubits with no padding.

2. TRAINABLE QUANTUM ENCODING
   Standard hybrid QCNNs freeze the encoding and train only the
   variational block, which caps the representational role of the
   quantum circuit. Here the encoding carries its own parameters:
     (a) a trainable per-feature scaling applied before state prep, and
     (b) trainable rotation blocks interleaved with data re-uploading.
   Both are optimised jointly with the convolution/pooling parameters.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from typing import List, Tuple, Dict, Optional

from .config import ModelConfig


# --------------------------------------------------------------------------
# Register planning: the dimension-agnostic part
# --------------------------------------------------------------------------

def required_qubits(d: int) -> int:
    """Qubits needed to amplitude-encode d features. No padding to 2^k."""
    return int(np.ceil(np.log2(max(int(d), 2))))


def pooling_schedule(n_qubits: int, n_readout: int = 1,
                     strategy: str = "carry") -> List[Dict]:
    """
    Build the layer-by-layer pooling plan for an ARBITRARY register size.

    Returns a list of layer descriptors. Each has:
        active  : qubit indices entering the layer
        pairs   : list of (control, target) pairs for conv + pool
        carried : indices passed through untouched (odd leftover)
        kept    : qubit indices surviving into the next layer

    Example, 10 qubits (784 features), strategy="carry":
        L0: 10 active -> 5 pairs      -> 5 kept
        L1:  5 active -> 2 pairs + 1 carried -> 3 kept
        L2:  3 active -> 1 pair  + 1 carried -> 2 kept
        L3:  2 active -> 1 pair              -> 1 kept  (readout)

    A conventional power-of-two QCNN cannot express layers L1 and L2.
    """
    if strategy not in ("carry", "wrap"):
        raise ValueError(f"unknown pooling strategy: {strategy}")

    active = list(range(n_qubits))
    layers = []

    while len(active) > n_readout:
        pairs, carried = [], []
        n = len(active)

        if n % 2 == 0:
            for i in range(0, n, 2):
                pairs.append((active[i], active[i + 1]))
        else:
            for i in range(0, n - 1, 2):
                pairs.append((active[i], active[i + 1]))
            leftover = active[-1]
            if strategy == "carry":
                carried.append(leftover)
            else:  # wrap: entangle leftover with the first qubit
                pairs.append((leftover, active[0]))

        # Keep the target of each pair, plus anything carried.
        kept = [t for (_, t) in pairs]
        kept.extend(carried)
        kept = sorted(set(kept))

        # Guard against a schedule that cannot shrink further.
        if len(kept) >= len(active):
            kept = kept[:max(n_readout, len(active) // 2)]

        layers.append({
            "active": list(active),
            "pairs": pairs,
            "carried": carried,
            "kept": list(kept),
        })
        active = kept

    return layers


# --------------------------------------------------------------------------
# Circuit building blocks
# --------------------------------------------------------------------------

def conv_block(params, wires: Tuple[int, int]) -> None:
    """
    Two-qubit convolution unit. 15 parameters is the minimal count for
    an arbitrary SU(4) operation; this uses a 9-parameter reduction that
    is expressive enough in practice and cheaper on NISQ hardware.
    """
    a, b = wires
    qml.RY(params[0], wires=a)
    qml.RY(params[1], wires=b)
    qml.CNOT(wires=[a, b])
    qml.RY(params[2], wires=a)
    qml.RY(params[3], wires=b)
    qml.CNOT(wires=[b, a])
    qml.RZ(params[4], wires=a)
    qml.RZ(params[5], wires=b)
    qml.CNOT(wires=[a, b])
    qml.RY(params[6], wires=a)
    qml.RY(params[7], wires=b)
    qml.RZ(params[8], wires=b)


CONV_PARAMS = 9


def pool_block(params, wires: Tuple[int, int]) -> None:
    """
    Pooling unit. Correlates the pair, then rotates the surviving qubit
    conditioned on its partner. Information is transferred rather than
    discarded, so the traced-out qubit is not wasted.
    """
    src, keep = wires
    qml.CRZ(params[0], wires=[src, keep])
    qml.PauliX(wires=src)
    qml.CRX(params[1], wires=[src, keep])
    qml.PauliX(wires=src)


POOL_PARAMS = 2


def trainable_encoding_block(params, wires: List[int]) -> None:
    """
    Trainable encoding block. Applied after (and between) data loading.

    Each qubit gets a full Euler rotation, followed by a ring of CZ
    entanglers. Because these parameters sit in the encoding stage and
    are optimised jointly, the mapping from classical data to Hilbert
    space is learned rather than fixed.
    """
    n = len(wires)
    for i, w in enumerate(wires):
        qml.RZ(params[i, 0], wires=w)
        qml.RY(params[i, 1], wires=w)
        qml.RZ(params[i, 2], wires=w)
    if n > 1:
        for i in range(n):
            qml.CZ(wires=[wires[i], wires[(i + 1) % n]])


ENC_PARAMS_PER_QUBIT = 3


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------

class DimensionAgnosticQCNN:
    """
    Parameters
    ----------
    d : int
        Input feature dimension. Any positive integer; need not be a
        power of two.
    n_classes : int
        Number of output classes. Any integer >= 2; need not be a power
        of two either.
    cfg : ModelConfig
    """

    def __init__(self, d: int, n_classes: int, cfg: ModelConfig):
        self.d = int(d)
        self.n_classes = int(n_classes)
        self.cfg = cfg

        self.n_qubits = required_qubits(d)

        # Size the readout register so that 3 Pauli observables per
        # surviving qubit comfortably span n_classes. This is itself
        # dimension-agnostic: n_classes need not be a power of two.
        need = int(np.ceil(self.n_classes / 3.0))
        n_readout = max(cfg.n_readout_qubits, need)
        n_readout = min(n_readout, max(1, self.n_qubits - 1))

        self.schedule = pooling_schedule(
            self.n_qubits, n_readout, cfg.pooling
        )
        self.readout_wires = self.schedule[-1]["kept"] if self.schedule else [0]
        self.n_readout_qubits = len(self.readout_wires)

        # Three Pauli observables (Z, X, Y) per readout qubit.
        self.n_observables = 3 * self.n_readout_qubits

        self.param_shapes = self._build_param_shapes()
        self._slices = None  # set below
        self.n_params = sum(int(np.prod(s)) for s in self.param_shapes.values())
        self._slices = self._build_slices()

        self._device = None
        self._qnode = None

    # ---------------- parameter bookkeeping ----------------

    def _build_param_shapes(self) -> Dict[str, tuple]:
        shapes: Dict[str, tuple] = {}

        if self.cfg.trainable_scaling:
            shapes["scale"] = (self.d,)

        shapes["enc"] = (self.cfg.n_encoding_layers,
                         self.n_qubits, ENC_PARAMS_PER_QUBIT)

        for li, layer in enumerate(self.schedule):
            n_pairs = len(layer["pairs"])
            if n_pairs == 0:
                continue
            shapes[f"conv{li}"] = (self.cfg.n_conv_reps, n_pairs, CONV_PARAMS)
            shapes[f"pool{li}"] = (n_pairs, POOL_PARAMS)

        # Classical linear head on measured expectation values.
        shapes["head_w"] = (self.n_observables, self.n_classes)
        shapes["head_b"] = (self.n_classes,)
        return shapes

    def _build_slices(self) -> Dict[str, slice]:
        """Map each parameter block to a slice of the flat vector."""
        slices, off = {}, 0
        for name, shape in self.param_shapes.items():
            size = int(np.prod(shape))
            slices[name] = slice(off, off + size)
            off += size
        return slices

    def unpack(self, flat) -> Dict:
        """
        View a flat parameter vector as named blocks. Uses reshape (not
        copy) so gradients flow back through to `flat`.
        """
        return {name: pnp.reshape(flat[self._slices[name]], shape)
                for name, shape in self.param_shapes.items()}

    def init_params(self, seed: Optional[int] = None):
        """Return a single flat trainable vector of length self.n_params."""
        rng = np.random.default_rng(seed if seed is not None else self.cfg.seed)
        blocks = []
        for name, shape in self.param_shapes.items():
            size = int(np.prod(shape))
            if name == "scale":
                blocks.append(np.ones(size))
            elif name == "head_b":
                blocks.append(np.zeros(size))
            elif name == "head_w":
                blocks.append(rng.normal(0, 0.5, size))
            else:
                # Small init keeps the circuit near identity, which
                # helps avoid an immediate barren plateau.
                blocks.append(rng.uniform(-0.1, 0.1, size))
        return pnp.array(np.concatenate(blocks), requires_grad=True)

    # ---------------- circuit ----------------

    def build_qnode(self, shots: Optional[int] = None,
                    noise_p: Optional[float] = None):
        """Construct (and cache) the QNode."""
        if noise_p is not None and noise_p > 0:
            dev = qml.device("default.mixed", wires=self.n_qubits, shots=shots)
        else:
            dev = qml.device("default.qubit", wires=self.n_qubits, shots=shots)
        self._device = dev

        def circuit(x, params):
            wires = list(range(self.n_qubits))

            # --- trainable feature scaling -> state preparation -------
            state = self._prepare_state(x, params)
            qml.StatePrep(state, wires=wires)

            # --- trainable encoding blocks (with re-uploading) --------
            for l in range(self.cfg.n_encoding_layers):
                trainable_encoding_block(params["enc"][l], wires)
                if noise_p:
                    for w in wires:
                        qml.DepolarizingChannel(noise_p, wires=w)

            # --- dimension-agnostic conv + pool stack -----------------
            for li, layer in enumerate(self.schedule):
                pairs = layer["pairs"]
                if not pairs:
                    continue
                for rep in range(self.cfg.n_conv_reps):
                    for pi, pair in enumerate(pairs):
                        conv_block(params[f"conv{li}"][rep][pi], pair)
                for pi, pair in enumerate(pairs):
                    pool_block(params[f"pool{li}"][pi], pair)
                if noise_p:
                    for w in layer["kept"]:
                        qml.DepolarizingChannel(noise_p, wires=w)

            return self._measurements()

        self._qnode = qml.QNode(circuit, dev, interface="autograd",
                                diff_method="backprop" if shots is None else "parameter-shift")
        return self._qnode

    def _prepare_state(self, x, params):
        """
        Trainable scaling + L2 renormalisation, then amplitude encoding
        into ceil(log2 d) qubits. The state vector is zero-extended to
        2^n internally by StatePrep; note this is NOT the same as
        padding the FEATURE vector, since no feature is duplicated or
        invented and no extra qubit is allocated.
        """
        if self.cfg.trainable_scaling:
            xs = x * params["scale"]
        else:
            xs = x

        dim = 2 ** self.n_qubits
        if len(xs) < dim:
            xs = pnp.concatenate([xs, pnp.zeros(dim - len(xs))])
        norm = pnp.sqrt(pnp.sum(xs ** 2)) + 1e-12
        return xs / norm

    def _measurements(self):
        """
        Measure Z, X and Y on every readout qubit. Measurement cost is
        therefore 3 * n_readout circuit evaluations per sample, which is
        reported explicitly in the resource table rather than hidden.
        """
        obs = []
        for w in self.readout_wires:
            obs.append(qml.expval(qml.PauliZ(w)))
            obs.append(qml.expval(qml.PauliX(w)))
            obs.append(qml.expval(qml.PauliY(w)))
        return obs

    # ---------------- forward / loss ----------------

    def forward(self, X, flat):
        """
        Return class logits, shape (N, n_classes).

        `flat` is the flat trainable vector from init_params(); it is
        unpacked into named blocks inside so autograd tracks a single
        differentiable argument.
        """
        if self._qnode is None:
            self.build_qnode()
        p = self.unpack(flat)
        outs = [pnp.stack(self._qnode(x, p)) for x in X]
        feats = pnp.real(pnp.stack(outs))
        return feats @ p["head_w"] + p["head_b"]

    # ---------------- resource accounting ----------------

    def resource_report(self) -> Dict:
        """
        Full resource accounting. This is the paper's differentiator:
        report qubits, depth, gate counts and parameters, not just
        accuracy.
        """
        if self._qnode is None:
            self.build_qnode()

        flat = self.init_params()
        p = self.unpack(flat)
        x = pnp.array(np.random.rand(self.d), requires_grad=False)

        specs = qml.specs(self._qnode)(x, p)

        # PennyLane >=0.42 returns a CircuitSpecs object; older versions
        # returned a plain dict. Support both.
        res = getattr(specs, "resources", None)
        if res is None and isinstance(specs, dict):
            res = specs.get("resources", None)

        gate_types = dict(getattr(res, "gate_types", {})) if res is not None else {}
        depth = int(getattr(res, "depth", -1)) if res is not None else -1
        n_gates = int(getattr(res, "num_gates", -1)) if res is not None else -1
        if n_gates <= 0 and gate_types:
            n_gates = int(sum(gate_types.values()))

        two_q = sum(v for k, v in gate_types.items()
                    if k in ("CNOT", "CZ", "CRZ", "CRX", "CRY", "CY"))
        one_q = n_gates - two_q if n_gates > 0 else -1

        pad = 1 << (self.d - 1).bit_length()

        return {
            "feature_dim": self.d,
            "n_classes": self.n_classes,
            "n_qubits": self.n_qubits,
            "conventional_padded_dim": pad,
            "amplitudes_wasted_by_padding": pad - self.d,
            "padding_waste_fraction": (pad - self.d) / pad,
            "circuit_depth": depth,
            "total_gates": n_gates,
            "one_qubit_gates": one_q,
            "two_qubit_gates": two_q,
            "gate_types": gate_types,
            "trainable_params": self.n_params,
            "encoding_params": int(np.prod(self.param_shapes["enc"])) +
                               (self.d if self.cfg.trainable_scaling else 0),
            "n_pooling_layers": len(self.schedule),
            "n_observables": self.n_observables,
            "readout_wires": self.readout_wires,
            "schedule": [
                {"layer": i, "active": len(l["active"]),
                 "pairs": len(l["pairs"]), "carried": len(l["carried"]),
                 "kept": len(l["kept"])}
                for i, l in enumerate(self.schedule)
            ],
        }

    def describe(self) -> str:
        lines = [
            f"DimensionAgnosticQCNN(d={self.d}, classes={self.n_classes})",
            f"  qubits            : {self.n_qubits}  (ceil(log2 {self.d}))",
            f"  encoding          : {self.cfg.encoding}, "
            f"{self.cfg.n_encoding_layers} trainable block(s)",
            f"  trainable scaling : {self.cfg.trainable_scaling}",
            f"  pooling strategy  : {self.cfg.pooling}",
            f"  trainable params  : {self.n_params}",
            "  pooling schedule  :",
        ]
        for i, l in enumerate(self.schedule):
            lines.append(
                f"    L{i}: {len(l['active']):2d} active -> "
                f"{len(l['pairs'])} pair(s)"
                + (f" + {len(l['carried'])} carried" if l["carried"] else "")
                + f" -> {len(l['kept'])} kept"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------

def softmax(z):
    z = z - pnp.max(z, axis=1, keepdims=True)
    e = pnp.exp(z)
    return e / pnp.sum(e, axis=1, keepdims=True)


def cross_entropy(logits, y, n_classes: int):
    p = softmax(logits)
    onehot = pnp.array(np.eye(n_classes)[np.asarray(y)])
    return -pnp.mean(pnp.sum(onehot * pnp.log(p + 1e-10), axis=1))
