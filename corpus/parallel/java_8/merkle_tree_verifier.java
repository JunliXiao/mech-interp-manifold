import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.List;

/**
 * Merkle Tree Construction and Cryptographic Proof Verification.
 * Computes binary Merkle tree root hashes and validates authentication paths using SHA-256.
 */
class merkle_tree_verifier {

    public static String sha256(String data) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hashBytes = digest.digest(data.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < hashBytes.length; i++) {
                sb.append(String.format("%02x", hashBytes[i]));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new RuntimeException("SHA-256 algorithm missing", e);
        }
    }

    public static class ProofStep {
        private final String siblingHash;
        private final boolean isLeft;

        public ProofStep(String siblingHash, boolean isLeft) {
            this.siblingHash = siblingHash;
            this.isLeft = isLeft;
        }

        public String getSiblingHash() { return siblingHash; }
        public boolean isLeft() { return isLeft; }
    }

    public static class MerkleProof {
        private final String leafHash;
        private final List<ProofStep> steps;

        public MerkleProof(String leafHash, List<ProofStep> steps) {
            this.leafHash = leafHash;
            this.steps = steps;
        }

        public String getLeafHash() { return leafHash; }
        public List<ProofStep> getSteps() { return steps; }
    }

    public static class MerkleTreeEngine {
        private final List<String> rawLeaves;
        private final List<List<String>> levels;

        public MerkleTreeEngine(List<String> rawLeaves) {
            if (rawLeaves == null || rawLeaves.isEmpty()) {
                throw new IllegalArgumentException("Leaf data list cannot be empty");
            }
            this.rawLeaves = new ArrayList<>(rawLeaves);
            this.levels = new ArrayList<>();
            buildTree();
        }

        private void buildTree() {
            List<String> currentLevel = new ArrayList<>();
            for (int i = 0; i < rawLeaves.size(); i++) {
                currentLevel.add(sha256(rawLeaves.get(i)));
            }
            levels.add(currentLevel);

            while (currentLevel.size() > 1) {
                List<String> nextLevel = new ArrayList<>();
                for (int i = 0; i < currentLevel.size(); i += 2) {
                    String left = currentLevel.get(i);
                    String right = (i + 1 < currentLevel.size()) ? currentLevel.get(i + 1) : left;
                    nextLevel.add(sha256(left + right));
                }
                levels.add(nextLevel);
                currentLevel = nextLevel;
            }
        }

        public String getRootHash() {
            return levels.get(levels.size() - 1).get(0);
        }

        public MerkleProof generateProof(int leafIndex) {
            if (leafIndex < 0 || leafIndex >= rawLeaves.size()) {
                throw new IndexOutOfBoundsException("Leaf index out of bounds: " + leafIndex);
            }
            String leafHash = levels.get(0).get(leafIndex);
            List<ProofStep> steps = new ArrayList<>();
            int idx = leafIndex;

            for (int l = 0; l < levels.size() - 1; l++) {
                List<String> level = levels.get(l);
                boolean isOdd = (idx % 2 == 1);
                int siblingIdx = isOdd ? (idx - 1) : (idx + 1);
                if (siblingIdx >= level.size()) {
                    siblingIdx = idx;
                }
                steps.add(new ProofStep(level.get(siblingIdx), isOdd));
                idx /= 2;
            }

            return new MerkleProof(leafHash, steps);
        }

        public static boolean verifyProof(String leafData, MerkleProof proof, String expectedRoot) {
            String currHash = sha256(leafData);
            if (!currHash.equals(proof.getLeafHash())) {
                return false;
            }
            for (int i = 0; i < proof.getSteps().size(); i++) {
                ProofStep step = proof.getSteps().get(i);
                if (step.isLeft()) {
                    currHash = sha256(step.getSiblingHash() + currHash);
                } else {
                    currHash = sha256(currHash + step.getSiblingHash());
                }
            }
            return currHash.equals(expectedRoot);
        }
    }

    public static void main(String[] args) {
        List<String> leaves = new ArrayList<>();
        leaves.add("tx_001");
        leaves.add("tx_002");
        leaves.add("tx_003");
        leaves.add("tx_004");

        MerkleTreeEngine tree = new MerkleTreeEngine(leaves);
        String root = tree.getRootHash();

        MerkleProof proof = tree.generateProof(2);
        boolean isValid = MerkleTreeEngine.verifyProof("tx_003", proof, root);
        if (!isValid) {
            throw new IllegalStateException("Valid proof failed verification");
        }

        boolean tamperedValid = MerkleTreeEngine.verifyProof("tx_tampered", proof, root);
        if (tamperedValid) {
            throw new IllegalStateException("Tampered proof unexpectedly verified");
        }

        System.out.println("MERKLE_ROOT_PREFIX:" + root.substring(0, 16) + ";VALID:" + isValid + ";TAMPERED:" + tamperedValid);
    }
}
// [END_LOGIC_BLOCK]
