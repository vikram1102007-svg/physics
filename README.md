# quantum sumalitor
#"Interactive 2-qubit quantum computing simulator"
"""
quantum_brackets_blocks.py

Simple educational Python toolkit to teach basic quantum computing using
bra-ket notation and block/brick-style visualizations. Designed to produce
terminal (ASCII) and lightweight HTML visualizations you can embed on a website.

Usage examples at the bottom show typical teaching sequences:
 - single-qubit superposition with Hadamard
 - two-qubit entanglement with CNOT

No heavy dependencies (uses numpy if available; falls back to a tiny pure-Python
vector implementation if not).
"""

from math import sqrt, pi, cos, sin, atan2
import random
try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:
    _HAS_NUMPY = False

# --- Linear algebra helpers (use numpy when available) --- #
if _HAS_NUMPY:
    def vec(x): return np.array(x, dtype=complex)
    def kron(a, b): return np.kron(a, b)
    def matmul(a, b): return a.dot(b)
    def conj(x): return np.conjugate(x)
    def norm2(x): return float((conj(x) * x).sum().real)
else:
    # Minimal pure-Python vector/matrix helpers for small sizes
    def vec(x): return [complex(v) for v in x]
    def kron(a, b):
        return [ai * bj for ai in a for bj in b]
    def matmul(mat, v):
        # mat as list of rows, v as list
        return [sum(row[i] * v[i] for i in range(len(v))) for row in mat]
    def conj(x):
        return [complex(z.real, -z.imag) for z in x] if isinstance(x, list) else complex(x.real, -x.imag)
    def norm2(v):
        return sum((z.conjugate() * z).real for z in v)


# --- Common basis states --- #
zero = vec([1, 0])
one  = vec([0, 1])

def basis_state(n_qubits, index):
    """Return computational basis state |index> for n_qubits (as vector)."""
    dim = 2 ** n_qubits
    if _HAS_NUMPY:
        v = np.zeros(dim, dtype=complex)
        v[index] = 1
        return v
    else:
        v = [0+0j] * dim
        v[index] = 1+0j
        return v

# --- Single- and multi-qubit gates --- #
H = (1 / sqrt(2.0)) * (vec([1, 1])[:, None] * vec([1, 1])[None, :])  # placeholder when using numpy below

# We'll define as functions returning matrices for clarity.
def hadamard():
    if _HAS_NUMPY:
        return (1 / sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=complex)
    else:
        return [[1/sqrt(2), 1/sqrt(2)], [1/sqrt(2), -1/sqrt(2)]]

def pauli_x():
    if _HAS_NUMPY:
        return np.array([[0, 1], [1, 0]], dtype=complex)
    else:
        return [[0, 1], [1, 0]]

def identity(n=1):
    if _HAS_NUMPY:
        return np.eye(2**n, dtype=complex)
    else:
        dim = 2**n
        return [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]

def tensor_product(mats):
    """Tensor (Kronecker) product of a list of 2x2 gates (or matrices)."""
    if _HAS_NUMPY:
        out = np.array([[1]], dtype=complex)
        for m in mats:
            out = np.kron(out, m)
        return out
    else:
        out = mats[0]
        for m in mats[1:]:
            # mat*mat2 kron: each element multiplied as block
            rows_out = len(out) * len(m)
            cols_out = len(out[0]) * len(m[0])
            new = [[0+0j] * cols_out for _ in range(rows_out)]
            for i in range(len(out)):
                for j in range(len(out[0])):
                    for p in range(len(m)):
                        for q in range(len(m[0])):
                            new[i*len(m)+p][j*len(m[0])+q] += out[i][j] * m[p][q]
            out = new
        return out

def controlled_x(n_qubits, control, target):
    """Return matrix for CNOT on n_qubits with control and target indices (0 is MSB)."""
    dim = 2 ** n_qubits
    mat = [[0+0j] * dim for _ in range(dim)] if not _HAS_NUMPY else np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bit_control = (i >> (n_qubits - 1 - control)) & 1
        bit_target  = (i >> (n_qubits - 1 - target)) & 1
        j = i
        if bit_control == 1:
            # flip target bit
            j = i ^ (1 << (n_qubits - 1 - target))
        if _HAS_NUMPY:
            mat[j, i] = 1
        else:
            mat[j][i] = 1
    return mat

def apply_gate(state, gate):
    """Apply matrix gate to state vector."""
    if _HAS_NUMPY:
        return gate.dot(state)
    else:
        return matmul(gate, state)

# --- Measurement and probabilities --- #
def probabilities(state):
    """Return list of probabilities for each computational basis state."""
    if _HAS_NUMPY:
        amps = state
        probs = (np.abs(amps) ** 2).real
        return probs.tolist()
    else:
        return [abs(z) ** 2 for z in state]

def measure(state):
    """Sample one basis outcome based on probabilities and return index and post-measurement state."""
    probs = probabilities(state)
    r = random.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += p
        if r <= cum:
            # collapsed state is |i>
            new_state = basis_state(int(round(math_log2(len(state)))), i) if not _HAS_NUMPY else basis_state(int(round(math_log2(len(state)))), i)
            return i, new_state
    return len(probs) - 1, basis_state(int(round(math_log2(len(state)))), len(probs) - 1)

def math_log2(x):
    from math import log2
    return log2(x)

# --- Bra-ket pretty print --- #
def bra_ket_from_index(n_qubits, index):
    """Return string like '|01>' for given index with n_qubits bits."""
    bits = ''.join('1' if (index >> (n_qubits - 1 - b)) & 1 else '0' for b in range(n_qubits))
    return f"|{bits}>"

def pretty_bra_ket(state, cutoff=1e-6):
    """Return a human-readable superposition using bra-ket notation, showing amplitudes."""
    if _HAS_NUMPY:
        amps = state.tolist()
        n = int(round(np.log2(len(amps))))
    else:
        amps = state
        n = int(round(math_log2(len(amps))))
    terms = []
    for i, a in enumerate(amps):
        if abs(a) < cutoff:
            continue
        mag = abs(a)
        phase = atan2(a.imag, a.real)  # between -pi and pi
        amp_str = f"{mag:.3f}"
        # show phase if significant
        if abs(phase) > 1e-6:
            amp_str += f" e^{phase:.2f}i"
        terms.append(f"{amp_str} {bra_ket_from_index(n, i)}")
    if not terms:
        return "0"
    return " + ".join(terms)


# --- ASCII/block visualization for terminal/teaching --- #
def ascii_block_visual(state, width=30):
    """Return a multiline string showing probabilities with bracket + blocks.

    Each computational basis |...> is shown as:
    |01> [██████      ] 0.750

    Blocks fill proportionally to probability.
    """
    probs = probabilities(state)
    if _HAS_NUMPY:
        n = int(round(np.log2(len(state))))
    else:
        n = int(round(math_log2(len(state))))
    lines = []
    for i, p in enumerate(probs):
        bar_fill = int(round(p * width))
        bar = "█" * bar_fill + " " * (width - bar_fill)
        lines.append(f"{bra_ket_from_index(n, i)} [{bar}] {p:.3f}")
    return "\n".join(lines)


# --- HTML visualization generator --- #
def state_to_html(state, title="Quantum state visualization"):
    """Return a small HTML string with colored blocks representing magnitude and phase.

    Magnitude -> width of block, Phase -> hue.
    """
    probs = probabilities(state)
    if _HAS_NUMPY:
        n = int(round(np.log2(len(state))))
    else:
        n = int(round(math_log2(len(state))))

    def amp_phase(a):
        if _HAS_NUMPY:
            mag = abs(a)
            ph = np.angle(a)
            ph = float(ph)
        else:
            mag = abs(a)
            ph = atan2(a.imag, a.real)
        # convert phase (-pi..pi) to 0..1
        hue = (ph + pi) / (2 * pi)
        return mag, hue

    rows = []
    for i, a in enumerate(state):
        mag, hue = amp_phase(a)
        width_pct = f"{mag * 100:.2f}%"
        color = f"hsl({int(hue*360)},70%,50%)"
        rows.append(f"""
        <div style="display:flex;align-items:center;margin:6px 0;">
          <div style="width:80px;font-family:monospace">{bra_ket_from_index(n, i)}</div>
          <div style="flex:1;background:#eee;height:28px;border-radius:4px;overflow:hidden;position:relative;">
            <div style="width:{width_pct};background:{color};height:100%;"></div>
            <div style="position:absolute;right:6px;top:3px;font-size:12px;color:#000;">{mag:.3f}</div>
          </div>
        </div>
        """)
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
</head>
<body style="font-family:Arial,sans-serif;padding:18px;">
<h2>{title}</h2>
<p><em>Bra-ket notation and blocks: each row shows basis state, a block proportional to amplitude magnitude, and the numeric magnitude.</em></p>
<div>
{''.join(rows)}
</div>
</body>
</html>"""
    return html

# --- Example sequences (teaching pieces) --- #
def single_qubit_demo():
    # Start with |0>
    state = basis_state(1, 0)
    H = hadamard()
    # Apply Hadamard -> (|0> + |1>)/sqrt(2)
    state_super = apply_gate(state, H)
    print("Single-qubit superposition (Hadamard on |0>):")
    print(pretty_bra_ket(state_super))
    print()
    print(ascii_block_visual(state_super))
    # Write an HTML file to view visually on a website
    with open("single_qubit_superposition.html", "w", encoding="utf-8") as f:
        f.write(state_to_html(state_super, title="Single-qubit superposition"))

def two_qubit_entangle_demo():
    # Start with |00>
    state = kron(zero, zero) if _HAS_NUMPY else kron(zero, zero)
    # Apply H on qubit 0 (left / MSB) then CNOT control 0 target 1
    H = hadamard()
    if _HAS_NUMPY:
        gate = np.kron(H, np.eye(2))
        cnot = controlled_x(2, control=0, target=1)
        after = gate.dot(state)
        ent = cnot.dot(after)
    else:
        gate = tensor_product([H, identity(1)])
        cnot = controlled_x(2, control=0, target=1)
        after = apply_gate(state, gate)
        ent = apply_gate(after, cnot)
    print("Two-qubit entanglement (create Bell state):")
    print(pretty_bra_ket(ent))
    print()
    print(ascii_block_visual(ent))
    with open("bell_state.html", "w", encoding="utf-8") as f:
        f.write(state_to_html(ent, title="Bell state (|00> + |11>) / sqrt(2)"))

# --- Utilities for teaching pages --- #
def export_html_for_state(state, filename="quantum_state.html", title="Quantum state"):
    html = state_to_html(state, title=title)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {filename} (open in a browser to view)")

# --- If run as a script, show demos --- #
if __name__ == "__main__":
    print("=== Quantum Bracket + Blocks Teaching Toolkit ===\n")
    single_qubit_demo()
    print("\n---\n")
    two_qubit_entangle_demo()
