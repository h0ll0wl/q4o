#!/usr/bin/env python3
"""tok.py: token ids for the checks, without running the fork, and the reference for the engine's own tokenizer.
  tok.py vocab SHARD1 OUT.json            (board, gguf-py on PYTHONPATH) tokens, merges and types of the GGUF
  tok.py encode VOCAB.json TEXT > X.tok   (needs the regex module) one id per line; control tokens in the text count as such
"""
import json, sys


def byte_chars():  # GPT-2: printable bytes stand for themselves, the rest move up from 256
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(rest)}}


def encoder(vocab, control=True):  # control: control tokens in the text count as such
    import regex
    ids = {t: i for i, t in enumerate(vocab["tokens"])}
    rank = {tuple(m.split(" ")): i for i, m in enumerate(vocab["merges"])}
    special = [t for t, k in zip(vocab["tokens"], vocab["types"]) if control and k in (3, 4)] or ["\0\0"]  # control, user defined
    words = regex.compile(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                          r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    chars = byte_chars()
    split = regex.compile("(" + "|".join(map(regex.escape, sorted(special, key=len, reverse=True))) + ")")

    def encode(text):
        out = []
        for part in split.split(text):
            if part in special:
                out.append(ids[part])
                continue
            for w in words.findall(part):
                s = [chars[b] for b in w.encode()]
                if "".join(s) in ids:  # qwen4: a whole word that is a token wins over the merges
                    out.append(ids["".join(s)])
                    continue
                while len(s) > 1:
                    r, i = min((rank.get((s[i], s[i + 1]), 1 << 30), i) for i in range(len(s) - 1))
                    if r == 1 << 30:
                        break
                    s[i:i + 2] = [s[i] + s[i + 1]]
                out += [ids[t] for t in s]
        return out
    return encode


if __name__ == "__main__":
    if sys.argv[1:2] == ["vocab"] and len(sys.argv) == 4:
        import gguf
        f = gguf.GGUFReader(sys.argv[2]).fields
        json.dump({k: f["tokenizer.ggml." + n].contents() for k, n in
                   (("tokens", "tokens"), ("merges", "merges"), ("types", "token_type"))}, open(sys.argv[3], "w"))
    elif sys.argv[1:2] == ["encode"] and len(sys.argv) == 4:
        print(*encoder(json.load(open(sys.argv[2])))(open(sys.argv[3], newline="").read()), sep="\n")
    else:
        sys.exit(__doc__)
