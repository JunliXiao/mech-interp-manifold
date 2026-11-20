import java.util.ArrayList;
import java.util.List;

/**
 * Recursive Descent JSON Lexer and AST Tokenizer.
 * Scans JSON text streams into strongly typed token records and validates syntax.
 */
class json_ast_tokenizer {

    public enum TokenType {
        LBRACE,
        RBRACE,
        LBRACKET,
        RBRACKET,
        COLON,
        COMMA,
        STRING,
        NUMBER,
        BOOLEAN,
        NULL
    }

    public static class Token {
        private final TokenType type;
        private final String lexeme;
        private final int position;

        public Token(TokenType type, String lexeme, int position) {
            this.type = type;
            this.lexeme = lexeme;
            this.position = position;
        }

        public TokenType getType() { return type; }
        public String getLexeme() { return lexeme; }
        public int getPosition() { return position; }
    }

    public static class JsonTokenizerEngine {
        private final String source;
        private int pos;
        private final int length;

        public JsonTokenizerEngine(String source) {
            this.source = source != null ? source : "";
            this.pos = 0;
            this.length = this.source.length();
        }

        public List<Token> tokenize() {
            List<Token> tokens = new ArrayList<>();
            while (pos < length) {
                char ch = source.charAt(pos);
                if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                    pos++;
                } else if (ch == '{') {
                    tokens.add(new Token(TokenType.LBRACE, "{", pos++));
                } else if (ch == '}') {
                    tokens.add(new Token(TokenType.RBRACE, "}", pos++));
                } else if (ch == '[') {
                    tokens.add(new Token(TokenType.LBRACKET, "[", pos++));
                } else if (ch == ']') {
                    tokens.add(new Token(TokenType.RBRACKET, "]", pos++));
                } else if (ch == ':') {
                    tokens.add(new Token(TokenType.COLON, ":", pos++));
                } else if (ch == ',') {
                    tokens.add(new Token(TokenType.COMMA, ",", pos++));
                } else if (ch == '"') {
                    tokens.add(scanString());
                } else if (ch == '-' || (ch >= '0' && ch <= '9')) {
                    tokens.add(scanNumber());
                } else if (Character.isLetter(ch)) {
                    tokens.add(scanKeyword());
                } else {
                    throw new IllegalArgumentException("Unexpected character at " + pos + ": '" + ch + "'");
                }
            }
            return tokens;
        }

        private Token scanString() {
            int start = pos;
            pos++; // skip open quote
            StringBuilder sb = new StringBuilder();
            while (pos < length && source.charAt(pos) != '"') {
                if (source.charAt(pos) == '\\') {
                    pos++;
                }
                sb.append(source.charAt(pos));
                pos++;
            }
            if (pos >= length) {
                throw new IllegalArgumentException("Unterminated string");
            }
            pos++; // skip close quote
            return new Token(TokenType.STRING, sb.toString(), start);
        }

        private Token scanNumber() {
            int start = pos;
            if (source.charAt(pos) == '-') {
                pos++;
            }
            while (pos < length && (Character.isDigit(source.charAt(pos)) || source.charAt(pos) == '.')) {
                pos++;
            }
            return new Token(TokenType.NUMBER, source.substring(start, pos), start);
        }

        private Token scanKeyword() {
            int start = pos;
            while (pos < length && Character.isLetter(source.charAt(pos))) {
                pos++;
            }
            String word = source.substring(start, pos);
            if ("true".equals(word) || "false".equals(word)) {
                return new Token(TokenType.BOOLEAN, word, start);
            } else if ("null".equals(word)) {
                return new Token(TokenType.NULL, word, start);
            }
            throw new IllegalArgumentException("Unrecognized keyword at " + start + ": " + word);
        }
    }

    public static void main(String[] args) {
        String jsonText = "{\"model\": \"qwen\", \"layers\": 36, \"active\": true, \"extra\": null}";
        JsonTokenizerEngine tokenizer = new JsonTokenizerEngine(jsonText);
        List<Token> tokens = tokenizer.tokenize();

        if (tokens.size() != 17) {
            throw new IllegalStateException("Expected 17 tokens, got " + tokens.size());
        }

        int stringCount = 0;
        for (int i = 0; i < tokens.size(); i++) {
            if (tokens.get(i).getType() == TokenType.STRING) {
                stringCount++;
            }
        }

        System.out.println("TOKENS:" + tokens.size() + ";STRINGS:" + stringCount);
    }
}
// [END_LOGIC_BLOCK]
