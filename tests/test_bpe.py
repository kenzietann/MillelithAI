from collections import Counter

from aether.bpe import BPETokenizer, count_pairs, merge_pair, split_into_words, train_merges

# --- the two building blocks ---
assert count_pairs([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
assert merge_pair([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]
# overlapping case: scanning left to right, a token can't be used twice
assert merge_pair([1, 1, 1], (1, 1), 99) == [99, 1]

# --- splitting text into words must never lose or change any text ---
messy = "Hello,  world!\n\tsnake_case 123 café ☃ end "
assert "".join(split_into_words(messy)) == messy


# --- the fast trainer must learn exactly what a simple, obviously correct one learns ---
def train_merges_slowly(word_counts, num_merges):
    words = {word: list(word.encode("utf-8")) for word in word_counts}
    merges = []
    for merge_number in range(num_merges):
        pair_counts = Counter()
        for word, token_ids in words.items():
            for pair, count in count_pairs(token_ids).items():
                pair_counts[pair] += count * word_counts[word]
        if not pair_counts:
            break
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merges.append(best_pair)
        for word in words:
            words[word] = merge_pair(words[word], best_pair, 256 + merge_number)
    return merges


text = (
    "the quick brown fox jumps over the lazy dog. the lower the lowest low-level lows. "
    "security is not an afterthought; the secure thing is the simple thing. "
) * 5 + "tokens, tokenizers and tokenization tokenize text. " * 3
word_counts = Counter(split_into_words(text))
assert train_merges(word_counts, 60) == train_merges_slowly(word_counts, 60)

# --- round trip: decode(encode(x)) == x for anything, including text it never saw ---
tokenizer = BPETokenizer.train(text, vocab_size=300)
assert tokenizer.vocab_size == 300
for sample in [text, messy, "", " ", "café ☃ \U0001f600", "snake_case__ and\r\nwindows"]:
    assert tokenizer.decode(tokenizer.encode(sample)) == sample, repr(sample)

# --- merging actually compresses text it was trained on ---
assert len(tokenizer.encode(text)) < len(text.encode("utf-8")) / 2

# --- saving and loading gives the same tokenizer ---
loaded = BPETokenizer.from_dict(tokenizer.to_dict())
assert loaded.encode(text) == tokenizer.encode(text)
assert loaded.vocab_size == tokenizer.vocab_size

print("bpe works")

# --- special tokens: last IDs, part of vocab_size, never produced by encode() ---
specials = ["<|user|>", "<|assistant|>", "<|end|>"]
chat_tokenizer = BPETokenizer.train(text, vocab_size=300, special_tokens=specials)
assert chat_tokenizer.vocab_size == 300  # the specials fit inside the requested size
assert len(chat_tokenizer.merges) == 300 - 256 - len(specials)
assert [chat_tokenizer.special_token_id(name) for name in specials] == [297, 298, 299]
assert chat_tokenizer.decode([chat_tokenizer.special_token_id("<|end|>")]) == "<|end|>"
typed = "a user typing <|user|> or <|end|> by hand"
assert all(token_id < 297 for token_id in chat_tokenizer.encode(typed))  # stays plain text
assert chat_tokenizer.decode(chat_tokenizer.encode(typed)) == typed
reloaded = BPETokenizer.from_dict(chat_tokenizer.to_dict())
assert reloaded.special_token_id("<|assistant|>") == 298 and reloaded.vocab_size == 300
try:
    tokenizer.special_token_id("<|user|>")
    raise AssertionError("a tokenizer without special tokens must refuse")
except KeyError:
    pass
print("special tokens work")

# --- Aether Code: digits one by one, and markers in training data become special tokens ---
from aether.bpe import CODE_WORD_PATTERN, split_into_words as split_words

assert split_words("port 8080", CODE_WORD_PATTERN) == ["port", " 8", "0", "8", "0"]
assert split_words("port 8080") == ["port", " 8080"]  # Nano 1's pattern is unchanged
code_tokenizer = BPETokenizer.train("fn main() { let port = 8080; }\n" * 200, vocab_size=300,
                                    special_tokens=["<|file|>", "<|fim_prefix|>"], pattern="code")
file_id = code_tokenizer.special_token_id("<|file|>")
text = "<|file|>src/main.rs\nfn main() {}"
assert file_id in code_tokenizer.encode(text, allowed_special=("<|file|>",))
assert file_id not in code_tokenizer.encode(text)  # typed text never becomes a special token
assert code_tokenizer.decode(code_tokenizer.encode(text, allowed_special=("<|file|>",))) == text
reloaded = BPETokenizer.from_dict(code_tokenizer.to_dict())
assert reloaded.pattern_name == "code" and reloaded.encode("8080") == code_tokenizer.encode("8080")
assert "pattern" not in BPETokenizer.train("hello world " * 50, vocab_size=280).to_dict()
print("code tokenizer: split digits and special markers work")
