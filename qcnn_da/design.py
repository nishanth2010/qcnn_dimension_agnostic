"""
Resource mapping R(d, C) and a budget-aware design generator for the
dimension- and class-agnostic QCNN.

    R(d, C, L_e, R)  -> qubits, schedule, readout, layers, parameters,
                        one- and two-qubit gates, measurements (closed form,
                        cross-checked against the built circuit when asked)

    design(d, C, budget, objective="two_qubit", topology="chain")
                     -> the (L_e, R) configuration with the largest
                        parameter count whose cost stays within the budget,
                        plus the full resource vector

Both functions are pure arithmetic on top of pooling_schedule(); no circuit
is built unless verify=True.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from math import ceil, log2
from typing import Dict, List, Optional, Tuple

from .model import pooling_schedule, required_qubits


def readout_target(C: int, n: int) -> int:
    """r = max(1, ceil(C/3)), capped at n-1 so at least one layer is built."""
    return min(max(1, ceil(C / 3)), max(1, n - 1))


@dataclass
class ResourceVector:
    d: int
    C: int
    n: int
    waste: float
    r_target: int
    r_final: int
    schedule: List[int]
    layers: int
    pairs: int
    enc_layers: int
    conv_reps: int
    params: int
    two_qubit: int
    one_qubit: int
    measurements: int
    readout_features: int

    def as_dict(self) -> Dict:
        return asdict(self)


def resources(d: int, C: int, enc_layers: int = 2, conv_reps: int = 1,
              pooling: str = "carry") -> ResourceVector:
    """Closed-form resource vector, Eqs. (params)/(twoq)/(oneq) of the paper."""
    n = required_qubits(d)
    r = readout_target(C, n)
    sched = pooling_schedule(n, r, pooling) if pooling != "carry" else pooling_schedule(n, r)
    sizes = [len(l["active"]) for l in sched] + [len(sched[-1]["kept"]) if sched else n]
    r_final = sizes[-1]
    pairs = sum(len(l["pairs"]) for l in sched)
    L = len(sched)
    Le, R = enc_layers, conv_reps
    params = 3 * n * Le + pairs * (9 * R + 2) + 3 * r_final * C + C
    two_q = n * Le + pairs * (3 * R + 2)
    one_q = 3 * n * Le + pairs * (8 * R + 2)
    return ResourceVector(d=d, C=C, n=n, waste=1 - d / 2 ** n, r_target=r, r_final=r_final,
                          schedule=sizes, layers=L, pairs=pairs, enc_layers=Le, conv_reps=R,
                          params=params, two_qubit=two_q, one_qubit=one_q,
                          measurements=3 * r_final, readout_features=3 * r_final)


def design(d: int, C: int, budget: int, objective: str = "two_qubit",
           max_enc: int = 4, max_reps: int = 3, topology: str = "chain") -> Optional[ResourceVector]:
    """
    Largest-capacity configuration within a resource budget.

    objective: "two_qubit" (default), "params" or "one_qubit" -- the quantity
               that must not exceed `budget`.
    topology:  "chain" assumes nearest-neighbour pairs on a line, which the
               carry schedule produces and which embeds in heavy-hex without
               SWAPs (Table transpile); any other value is rejected for now.
    Returns None when even (L_e=1, R=1) exceeds the budget.
    """
    if topology != "chain":
        raise ValueError("only the chain topology is modelled")
    best = None
    for Le in range(1, max_enc + 1):
        for R in range(1, max_reps + 1):
            rv = resources(d, C, Le, R)
            if getattr(rv, objective) <= budget:
                if best is None or rv.params > best.params:
                    best = rv
    return best


def verify(rv: ResourceVector) -> Dict:
    """Build the circuit and compare the closed form with qml.specs."""
    from .config import ModelConfig
    from .model import DimensionAgnosticQCNN
    m = DimensionAgnosticQCNN(rv.d, rv.C, ModelConfig(n_encoding_layers=rv.enc_layers,
                                                         n_conv_reps=rv.conv_reps,
                                                         trainable_scaling=False))
    m.build_qnode(); rr = m.resource_report()
    return dict(params_closed=rv.params, params_built=m.n_params,
                two_q_closed=rv.two_qubit, two_q_built=rr["two_qubit_gates"],
                depth_built=rr["circuit_depth"], match=(rv.params == m.n_params and rv.two_qubit == rr["two_qubit_gates"]))


if __name__ == "__main__":
    import sys
    d, C = int(sys.argv[1]), int(sys.argv[2])
    rv = resources(d, C)
    print(rv.as_dict())
    print(verify(rv))
