"""Analytic resource accounting for the dimension-agnostic QCNN.
Reproduces register size, padding overhead, pooling schedule, parameter count
and two-qubit gate count (Eqs. 4, 7-10, 16 of the manuscript)."""
import math

def schedule(n, r=1):
    sizes = [n]
    while sizes[-1] > r:
        sizes.append(math.ceil(sizes[-1] / 2))   # carry rule: unpaired qubit survives
    return sizes

def account(d, L=2, R=1, C=2):
    n = math.ceil(math.log2(d))
    r = min(max(1, math.ceil(C / 3)), n - 1)
    s = schedule(n, r)
    pairs = sum(a // 2 for a in s[:-1])           # equals n - r
    assert pairs == n - r
    padded = 2 ** n
    params = d + 3 * n * L + pairs * (9 * R + 2) + 3 * r * C + C
    two_q = pairs * (3 * R + 2) + n * L            # CNOTs + controlled rotations + CZ ring
    odd = any(a % 2 == 1 for a in s[:-1])
    return dict(d=d, qubits=n, padded=padded, wasted=padded - d,
                w=100 * (padded - d) / padded, schedule=s, params=params,
                two_qubit_gates=two_q, odd_register=odd,
                halving_ok=(n & (n - 1)) == 0)

if __name__ == "__main__":
    for d in [16, 25, 49, 64, 100, 144, 196, 256, 400, 784, 2352]:
        a = account(d)
        print(f"d={a['d']:5d} n={a['qubits']:2d} pad={a['padded']:5d} waste={a['wasted']:5d} "
              f"w={a['w']:5.1f}% params={a['params']:5d} 2q={a['two_qubit_gates']:3d} "
              f"odd={a['odd_register']!s:5} halving_ok={a['halving_ok']!s:5} sched={'->'.join(map(str, a['schedule']))}")
    # expected padding waste
    lu = 1 - 1 / (2 * math.log(2))
    print(f"E[w] uniform within octave = 0.250 ; log-uniform = {lu:.4f}")
    N = 200000; import random; random.seed(0)
    sim = sum((lambda d: (2**math.ceil(math.log2(d)) - d) / 2**math.ceil(math.log2(d)))(2 ** (10 + random.random())) for _ in range(N)) / N
    print(f"Monte-Carlo log-uniform check = {sim:.4f}")
    for n in [4, 5, 6, 7, 8, 9, 10]:
        print(n, 'qubits, d=2^n:', account(2 ** n)['params'], 'params')
