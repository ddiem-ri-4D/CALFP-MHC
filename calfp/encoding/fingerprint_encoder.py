"""
fingerprint_encoder.py
----------------------
Amino-acid-level cheminformatics fingerprint encoding for CALFP-MHC.

Each of the 20 standard amino acids (plus padding token X) is represented as a
concatenated vector of four molecular fingerprint descriptors computed from
its side-chain SMILES:
    - MACCS keys          (167-bit as returned by RDKit: 166 informative
                           keys + unused bit 0)
    - ECFP radius-2       (1024-bit, Morgan r=2)
    - ECFP radius-3       (2048-bit, Morgan r=3)
    - RDKit path          (1024-bit)

Concatenated fingerprint dimension per residue:
    167 + 1024 + 2048 + 1024 = 4263
NOTE: RDKit's MACCSkeys.GenMACCSKeys() returns 167 bits (bit 0 is unused and
always 0), not 166.  FP_DIM must therefore be 4263, which is what the rest of
the pipeline and the manuscript report.

The padding token X receives an all-zero fingerprint vector.

Positional encoding follows Vaswani et al. (2017), ADDED element-wise to
the fingerprint vector at each position p (NOT a scalar multiplicative
envelope — every one of the 4,263 fingerprint dimensions gets its own
sin/cos frequency, exactly as in the original Transformer):
    PE(p, 2i)   = sin(p / 10000^(2i/d))
    PE(p, 2i+1) = cos(p / 10000^(2i/d))
    x_encoded(p) = x_fingerprint(p) + PE(p)
where p is the residue position and d = FP_DIM = 4263.

After the additive encoding, each residue's fingerprint row is normalized
by dividing by its own max value, scaling into [0,1] (matches the
"division by the maximum value" normalization step described in Methods
— applied per-residue here so the (L, D) matrix shape is preserved for
the downstream interaction/attention layers, rather than collapsed into
a single compact vector).

Reference for the fingerprint repurposing idea:
    Lee & Min, AmorProt, Biochemistry 2023.
    Adamczyk et al., Bioinformatics 2025.
"""

import math
import torch
import torch.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Precomputed fingerprint table (shape: 21 x 4263)
# Generated once at import time via RDKit; stored as a float32 numpy array.
# ---------------------------------------------------------------------------

# Side-chain SMILES for the 20 standard amino acids.
# Source: PubChem / standard biochemistry references.
_AA_SMILES = {
    'A': 'CC(N)C(=O)O',
    'R': 'NC(CCCNC(=N)N)C(=O)O',
    'N': 'NC(CC(=O)N)C(=O)O',
    'D': 'NC(CC(=O)O)C(=O)O',
    'C': 'NC(CS)C(=O)O',
    'E': 'NC(CCC(=O)O)C(=O)O',
    'Q': 'NC(CCC(=O)N)C(=O)O',
    'G': 'NCC(=O)O',
    'H': 'NC(Cc1cnc[nH]1)C(=O)O',
    'I': 'CC[C@H](C)[C@@H](N)C(=O)O',
    'L': 'CC(C)C[C@@H](N)C(=O)O',
    'K': 'NCCCCC(N)C(=O)O',
    'M': 'CSCCC(N)C(=O)O',
    'F': 'NC(Cc1ccccc1)C(=O)O',
    'P': 'OC(=O)[C@@H]1CCCN1',
    'S': 'NC(CO)C(=O)O',
    'T': 'CC(O)[C@@H](N)C(=O)O',
    'W': 'NC(Cc1c[nH]c2ccccc12)C(=O)O',
    'Y': 'NC(Cc1ccc(O)cc1)C(=O)O',
    'V': 'CC(C)[C@@H](N)C(=O)O',
    'X': None,   # padding token → zero vector
}

# Ordered token list (must match aa_to_idx below)
_TOKENS = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L',
           'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'X']

AA_TO_IDX = {aa: i for i, aa in enumerate(_TOKENS)}

MACCS_NBITS = 167   # RDKit returns 167 bits (bit 0 unused), not 166
FP_DIM = MACCS_NBITS + 1024 + 2048 + 1024   # = 4263


def _build_fingerprint_table() -> np.ndarray:
    """
    Build the (21, 4263) fingerprint lookup table.

    RDKit is a hard requirement: if it is missing we raise instead of
    silently substituting random vectors, which would produce meaningless
    predictions with no visible error.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import MACCSkeys, RDKFingerprint
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    except ImportError as exc:                      # pragma: no cover
        raise ImportError(
            "RDKit is required to build the CALFP-MHC fingerprint table "
            "(conda install -c conda-forge rdkit). Refusing to continue: "
            "earlier versions silently fell back to random vectors, which "
            "produces meaningless predictions."
        ) from exc

    mg2 = GetMorganGenerator(radius=2, fpSize=1024)
    mg3 = GetMorganGenerator(radius=3, fpSize=2048)

    table = np.zeros((21, FP_DIM), dtype=np.float32)
    for aa, smi in _AA_SMILES.items():
        if smi is None:
            continue                                # X -> zero row
        idx = AA_TO_IDX[aa]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES for residue {aa!r}: {smi}")
        maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
        ecfp4 = np.array(mg2.GetFingerprintAsNumPy(mol), dtype=np.float32)
        ecfp6 = np.array(mg3.GetFingerprintAsNumPy(mol), dtype=np.float32)
        rdk = np.array(RDKFingerprint(mol, fpSize=1024), dtype=np.float32)
        vec = np.concatenate([maccs, ecfp4, ecfp6, rdk])
        if vec.shape[0] != FP_DIM:                  # fail loudly, never broadcast
            raise ValueError(
                f"Fingerprint length mismatch for {aa!r}: got {vec.shape[0]}, "
                f"expected FP_DIM={FP_DIM} "
                f"(MACCS={maccs.shape[0]}, ECFP4={ecfp4.shape[0]}, "
                f"ECFP6={ecfp6.shape[0]}, RDKit={rdk.shape[0]})."
            )
        table[idx] = vec
    return table


# Module-level constant: built once, shared across all instances
_FP_TABLE = torch.from_numpy(_build_fingerprint_table())   # (21, 4263)


# ---------------------------------------------------------------------------
# Positional modulation
# ---------------------------------------------------------------------------

def _build_sinusoidal_table(max_len: int, dim: int) -> torch.Tensor:
    """Standard Vaswani et al. sinusoidal table, shape (max_len, dim)."""
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)      # (max_len,1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class SinusoidalPositionalEncoding(nn.Module):
    """
    Additive Vaswani-style sinusoidal positional encoding, added
    element-wise to each residue's fingerprint vector (Methods:
    "each fingerprint vector at position p was combined with a
    sinusoidal positional encoding via element-wise addition").

    Every fingerprint dimension gets its own frequency — this is NOT a
    single scalar applied uniformly across all 4,263 dimensions.
    """

    def __init__(self, dim: int, max_len: int = 64):
        super().__init__()
        self.register_buffer('pe_table', _build_sinusoidal_table(max_len, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, fp_dim)
        Returns:
            x + PE: (batch, seq_len, fp_dim)
        """
        B, L, D = x.shape
        return x + self.pe_table[:L].unsqueeze(0)


# ---------------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------------

class FingerprintResidueEncoder(nn.Module):
    """
    Converts a batch of integer-encoded sequences to fingerprint embeddings
    with trigonometric positional modulation.

    Input:  (batch, seq_len)  — integer token indices in [0, 20]
    Output: (batch, seq_len, FP_DIM)
    """

    def __init__(self, project_dim: int = 0, max_len: int = 64,
                 use_positional: bool = True):
        """
        Args:
            project_dim: if > 0, add a linear projection from FP_DIM to
                         project_dim after modulation (reduces memory for
                         very deep stacks).  Default 0 = no projection.
            max_len:     longest sequence (peptide or MHC pseudo-seq) the
                         sinusoidal table needs to cover.
            use_positional: if False, skip the additive sinusoidal encoding
                         — ABLATION knob.
        """
        super().__init__()
        self.use_positional = use_positional

        self.register_buffer('fp_table', _FP_TABLE)   # (21, 4263)
        in_dim = FP_DIM
        self.in_dim = in_dim

        self.positional_enc = (
            SinusoidalPositionalEncoding(in_dim, max_len)
            if use_positional else nn.Identity()
        )
        self.project = (
            nn.Linear(in_dim, project_dim, bias=False)
            if project_dim > 0 else nn.Identity()
        )
        self.out_dim = project_dim if project_dim > 0 else in_dim

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, seq_len)  LongTensor
        Returns:
            encoded:   (batch, seq_len, out_dim)
        """
        # Lookup: (batch, seq_len, 4263)
        x = self.fp_table[token_ids]
        # Additive sinusoidal positional encoding
        x = self.positional_enc(x)
        # Row-wise max normalization → scales each residue's vector to [0,1]
        row_max = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        x = x / row_max
        # Optional projection
        x = self.project(x)
        return x