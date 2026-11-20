"""Merkle Tree Construction and Cryptographic Proof Verification.

Constructs binary Merkle trees from leaf payloads and validates
cryptographic authentication paths using SHA-256 digests.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def sha256_hash(data: str) -> str:
    """Compute deterministic SHA-256 hex digest of UTF-8 encoded string."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProofStep:
    """Single step in a Merkle verification path indicating sibling position."""

    sibling_hash: str
    is_left: bool


@dataclass(frozen=True)
class MerkleProof:
    """Audit proof comprising ordered sibling hashes from leaf to root."""

    leaf_hash: str
    steps: list[ProofStep]


class MerkleTree:
    """Binary Merkle Tree generating root hashes and inclusion proofs."""

    def __init__(self, raw_leaves: list[str]) -> None:
        if not raw_leaves:
            raise ValueError("Leaf data list cannot be empty")
        self.raw_leaves: list[str] = list(raw_leaves)
        self.levels: list[list[str]] = []
        self._build_tree()

    def _build_tree(self) -> None:
        """Construct balanced Merkle tree levels bottom-up."""
        # Level 0: hashed raw leaves
        current_level = [sha256_hash(leaf) for leaf in self.raw_leaves]
        self.levels.append(current_level)

        while len(current_level) > 1:
            next_level: list[str] = []
            for i in range(0, len(current_level), 2):
                left = current_level[i]
                # If odd number of nodes, duplicate the last node
                right = current_level[i + 1] if i + 1 < len(current_level) else left
                combined = sha256_hash(left + right)
                next_level.append(combined)
            self.levels.append(next_level)
            current_level = next_level

    def get_root_hash(self) -> str:
        """Return the top-level Merkle root hash."""
        return self.levels[-1][0]

    def generate_proof(self, leaf_index: int) -> MerkleProof:
        """Generate audit path steps from leaf at leaf_index to root."""
        if not (0 <= leaf_index < len(self.raw_leaves)):
            raise IndexError("Leaf index out of bounds")

        leaf_hash = self.levels[0][leaf_index]
        steps: list[ProofStep] = []
        idx = leaf_index

        for level in self.levels[:-1]:
            is_odd = (idx % 2 == 1)
            sibling_idx = (idx - 1) if is_odd else (idx + 1)
            if sibling_idx >= len(level):
                sibling_idx = idx  # Duplicate if odd count at level boundary

            steps.append(ProofStep(sibling_hash=level[sibling_idx], is_left=is_odd))
            idx //= 2

        return MerkleProof(leaf_hash=leaf_hash, steps=steps)

    @staticmethod
    def verify_proof(leaf_data: str, proof: MerkleProof, expected_root: str) -> bool:
        """Verify that leaf_data and audit proof reconstruct expected_root."""
        curr_hash = sha256_hash(leaf_data)
        if curr_hash != proof.leaf_hash:
            return False

        for step in proof.steps:
            if step.is_left:
                curr_hash = sha256_hash(step.sibling_hash + curr_hash)
            else:
                curr_hash = sha256_hash(curr_hash + step.sibling_hash)

        return curr_hash == expected_root


def execute_merkle_test() -> tuple[str, bool, bool]:
    """Test Merkle root computation and proof verification."""
    leaves = ["tx_001", "tx_002", "tx_003", "tx_004"]
    tree = MerkleTree(leaves)
    root = tree.get_root_hash()

    # Valid proof verification
    proof_2 = tree.generate_proof(2)
    is_valid = MerkleTree.verify_proof("tx_003", proof_2, root)
    assert is_valid, "Valid proof failed verification"

    # Tampered leaf verification must fail
    tampered_valid = MerkleTree.verify_proof("tx_tampered", proof_2, root)
    assert not tampered_valid, "Tampered proof unexpectedly verified"

    return root[:16], is_valid, tampered_valid


if __name__ == "__main__":
    prefix, valid, tampered = execute_merkle_test()
    print(f"MERKLE_ROOT_PREFIX:{prefix};VALID:{valid};TAMPERED:{tampered}")

# [END_LOGIC_BLOCK]
