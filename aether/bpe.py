import heapq
import json
import re
from collections import Counter, defaultdict

BASE_VOCAB_SIZE = 256  # every possible byte is a token, so any text can be encoded
MAX_CACHED_WORDS = 2_000_000

# Split text into word-like chunks (a word keeps its leading space, e.g. " the").
# Merges never cross chunk boundaries, which keeps tokens sensible and training fast.
WORD_PATTERN = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+")
# Aether Code (Nano 2): every digit on its own, so 1024 is 1, 0, 2, 4 and the model learns how
# numbers are built instead of memorizing thousands of number tokens
CODE_WORD_PATTERN = re.compile(r" ?[^\W\d_]+| ?\d| ?(?:[^\w\s]|_)+|\s+")
PATTERNS = {"words": WORD_PATTERN, "code": CODE_WORD_PATTERN}


def split_into_words(text, pattern=WORD_PATTERN):
    return pattern.findall(text)


def count_pairs(token_ids):
    """Count how often each pair of neighbouring tokens appears."""
    pair_counts = {}
    for pair in zip(token_ids, token_ids[1:]):
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    return pair_counts


def merge_pair(token_ids, pair, new_token_id):
    """Replace every occurrence of `pair` with `new_token_id`, scanning left to right."""
    merged = []
    position = 0
    while position < len(token_ids):
        is_match = (
            position < len(token_ids) - 1
            and token_ids[position] == pair[0]
            and token_ids[position + 1] == pair[1]
        )
        if is_match:
            merged.append(new_token_id)
            position += 2
        else:
            merged.append(token_ids[position])
            position += 1
    return merged


def _heap_entry(pair, count):
    # heapq always pops the smallest entry, so store everything negated: the highest count
    # comes out first, and among equal counts the highest pair (the same tie-break as max())
    return (-count, (-pair[0], -pair[1]))


def train_merges(word_counts, num_merges, progress_every=None):
    """Learn which token pairs to merge, most frequent first.

    word_counts maps each distinct word to how often it appears in the text. Working on
    distinct words (instead of the whole text) and only updating the words a merge touches
    is what makes this fast enough for tens of megabytes.

    Finding the most frequent pair uses a heap instead of scanning every pair each time
    (with hundreds of thousands of pairs and 16k merges, the scan was the slow part). When a
    count changes, its new value is pushed and the old entry is left behind; old entries are
    recognised and skipped when they come out, because they no longer match the real count.
    """
    words = [list(word.encode("utf-8")) for word in word_counts]
    frequencies = list(word_counts.values())

    pair_counts = Counter()
    pair_to_word_indices = defaultdict(set)
    for index, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += frequencies[index]
            pair_to_word_indices[pair].add(index)
    heap = [_heap_entry(pair, count) for pair, count in pair_counts.items()]
    heapq.heapify(heap)

    merges = []
    for merge_number in range(num_merges):
        best_pair = None
        while heap:
            negative_count, negative_pair = heapq.heappop(heap)
            pair = (-negative_pair[0], -negative_pair[1])
            if pair_counts.get(pair) == -negative_count:  # still up to date
                best_pair = pair
                break
        if best_pair is None:
            break  # nothing left to merge
        new_token_id = BASE_VOCAB_SIZE + merge_number
        merges.append(best_pair)

        changed_pairs = set()
        for index in list(pair_to_word_indices[best_pair]):
            word = words[index]
            new_word = merge_pair(word, best_pair, new_token_id)
            if new_word == word:
                continue  # stale index: this word no longer contains the pair
            frequency = frequencies[index]
            for pair in zip(word, word[1:]):
                pair_counts[pair] -= frequency
                changed_pairs.add(pair)
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
            for pair in zip(new_word, new_word[1:]):
                pair_counts[pair] += frequency
                changed_pairs.add(pair)
                pair_to_word_indices[pair].add(index)
            words[index] = new_word
        del pair_to_word_indices[best_pair]
        for pair in changed_pairs:
            if pair in pair_counts:
                heapq.heappush(heap, _heap_entry(pair, pair_counts[pair]))

        if progress_every and (merge_number + 1) % progress_every == 0:
            print(f"  {merge_number + 1:,} / {num_merges:,} merges", flush=True)
    return merges


class BPETokenizer:
    """Byte pair encoding: frequent neighbouring tokens get fused into one bigger token.

    Special tokens (like "<|user|>" for chat) get the last IDs. encode() never produces them,
    even when the text literally contains "<|user|>": they can only be added on purpose with
    special_token_id(). That way a user can't fake a chat turn just by typing it.
    """

    def __init__(self, merges, special_tokens=(), pattern="words"):
        self.pattern_name = pattern
        self.pattern = PATTERNS[pattern]
        self.merges = [tuple(pair) for pair in merges]
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

        # the bytes each token stands for, needed to turn IDs back into text
        self.token_bytes = [bytes([byte]) for byte in range(BASE_VOCAB_SIZE)]
        for first, second in self.merges:
            self.token_bytes.append(self.token_bytes[first] + self.token_bytes[second])

        self.special_tokens = list(special_tokens)
        self.special_token_ids = {}
        for name in self.special_tokens:
            self.special_token_ids[name] = len(self.token_bytes)
            self.token_bytes.append(name.encode("utf-8"))  # decodes to its own name, easy to read
        self.vocab_size = len(self.token_bytes)
        self._word_cache = {}

    @classmethod
    def train(cls, text, vocab_size, special_tokens=(), pattern="words"):
        words = Counter(split_into_words(text, PATTERNS[pattern]))
        return cls.train_from_word_counts(words, vocab_size, special_tokens, pattern=pattern)

    @classmethod
    def train_from_word_counts(cls, word_counts, vocab_size, special_tokens=(), progress_every=None, pattern="words"):
        """Train from a Counter of word -> frequency, so a huge text can be counted piece by piece.

        vocab_size includes the special tokens, so the model's size doesn't change when they're added.
        """
        num_merges = vocab_size - BASE_VOCAB_SIZE - len(special_tokens)
        return cls(train_merges(word_counts, num_merges, progress_every), special_tokens, pattern)

    def special_token_id(self, name):
        if name not in self.special_token_ids:
            raise KeyError(f"{name!r} is not a special token of this tokenizer ({self.special_tokens})")
        return self.special_token_ids[name]

    def _encode_word(self, word):
        if word in self._word_cache:
            return self._word_cache[word]
        token_ids = list(word.encode("utf-8"))
        while len(token_ids) >= 2:
            # apply the merge that was learned first, because earlier merges are more basic
            best_pair = min(
                zip(token_ids, token_ids[1:]),
                key=lambda pair: self.merge_ranks.get(pair, float("inf")),
            )
            if best_pair not in self.merge_ranks:
                break
            new_token_id = BASE_VOCAB_SIZE + self.merge_ranks[best_pair]
            token_ids = merge_pair(token_ids, best_pair, new_token_id)
        if len(self._word_cache) >= MAX_CACHED_WORDS:
            self._word_cache.clear()  # keeps memory bounded on very large texts
        self._word_cache[word] = token_ids
        return token_ids

    def encode(self, text, allowed_special=()):
        """Text to token IDs. Special tokens written in the text stay plain text, unless they're
        listed in allowed_special: training data marks files and fill-in-the-middle gaps with
        them, but text a user types must never become a special token."""
        if not allowed_special:
            return self._encode_plain(text)
        splitter = re.compile("(" + "|".join(re.escape(token) for token in allowed_special) + ")")
        token_ids = []
        for piece in splitter.split(text):
            if piece in allowed_special:
                token_ids.append(self.special_token_id(piece))
            elif piece:
                token_ids.extend(self._encode_plain(piece))
        return token_ids

    def _encode_plain(self, text):
        token_ids = []
        for word in split_into_words(text, self.pattern):
            token_ids.extend(self._encode_word(word))
        return token_ids

    def decode(self, token_ids):
        raw_bytes = b"".join(self.token_bytes[token_id] for token_id in token_ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def to_dict(self):
        data = {"type": "bpe", "merges": [list(pair) for pair in self.merges]}
        if self.special_tokens:
            data["special_tokens"] = self.special_tokens
        if self.pattern_name != "words":
            data["pattern"] = self.pattern_name  # left out for "words", so older files stay identical
        return data

    @classmethod
    def from_dict(cls, data):
        # older tokenizer files have no special tokens
        return cls(data["merges"], data.get("special_tokens", ()), data.get("pattern", "words"))
