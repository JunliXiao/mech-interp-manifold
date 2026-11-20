import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Trie (Prefix Tree) Data Structure.
 * Supports exact match lookup, prefix queries, and deterministic lexicographical retrieval.
 */
class trie_prefix_tree {

    public static class TrieNode {
        Map<Character, TrieNode> children;
        boolean isTerminal;
        Integer payload;

        public TrieNode() {
            this.children = new HashMap<>();
            this.isTerminal = false;
            this.payload = null;
        }
    }

    public static class PrefixTree {
        private final TrieNode root;
        private int wordCount;

        public PrefixTree() {
            this.root = new TrieNode();
            this.wordCount = 0;
        }

        public void insert(String word, int payload) {
            if (word == null || word.isEmpty()) {
                throw new IllegalArgumentException("Word cannot be empty");
            }
            TrieNode curr = root;
            for (int i = 0; i < word.length(); i++) {
                char ch = word.charAt(i);
                if (!curr.children.containsKey(ch)) {
                    curr.children.put(ch, new TrieNode());
                }
                curr = curr.children.get(ch);
            }
            if (!curr.isTerminal) {
                wordCount++;
            }
            curr.isTerminal = true;
            curr.payload = payload;
        }

        public Integer search(String word) {
            if (word == null) return null;
            TrieNode curr = root;
            for (int i = 0; i < word.length(); i++) {
                char ch = word.charAt(i);
                if (!curr.children.containsKey(ch)) {
                    return null;
                }
                curr = curr.children.get(ch);
            }
            return curr.isTerminal ? curr.payload : null;
        }

        public boolean startsWith(String prefix) {
            if (prefix == null) return false;
            TrieNode curr = root;
            for (int i = 0; i < prefix.length(); i++) {
                char ch = prefix.charAt(i);
                if (!curr.children.containsKey(ch)) {
                    return false;
                }
                curr = curr.children.get(ch);
            }
            return true;
        }

        private void collectWords(TrieNode node, String currentPrefix, List<String> results) {
            if (node.isTerminal) {
                results.add(currentPrefix);
            }
            List<Character> sortedChars = new ArrayList<>(node.children.keySet());
            Collections.sort(sortedChars);
            for (Character ch : sortedChars) {
                collectWords(node.children.get(ch), currentPrefix + ch, results);
            }
        }

        public List<String> findWordsWithPrefix(String prefix) {
            if (prefix == null) return Collections.emptyList();
            TrieNode curr = root;
            for (int i = 0; i < prefix.length(); i++) {
                char ch = prefix.charAt(i);
                if (!curr.children.containsKey(ch)) {
                    return Collections.emptyList();
                }
                curr = curr.children.get(ch);
            }
            List<String> results = new ArrayList<>();
            collectWords(curr, prefix, results);
            return results;
        }
    }

    public static void main(String[] args) {
        PrefixTree trie = new PrefixTree();
        trie.insert("manifold", 101);
        trie.insert("manifest", 102);
        trie.insert("manipulate", 103);
        trie.insert("mechanism", 201);
        trie.insert("mechanic", 202);
        trie.insert("model", 301);

        Integer scoreManifest = trie.search("manifest");
        if (scoreManifest == null || scoreManifest != 102) {
            throw new IllegalStateException("Expected manifest score 102");
        }
        if (trie.search("man") != null) {
            throw new IllegalStateException("Prefix man should not be exact word");
        }

        boolean hasMech = trie.startsWith("mech");
        if (!hasMech || trie.startsWith("zoo")) {
            throw new IllegalStateException("Prefix check failed");
        }

        List<String> words = trie.findWordsWithPrefix("mani");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < words.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(words.get(i));
        }
        System.out.println("WORDS:" + sb.toString() + ";SCORE:" + scoreManifest + ";EXISTS:" + hasMech);
    }
}
// [END_LOGIC_BLOCK]
