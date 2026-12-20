#include "tokenizer.h"
#include "qwen4.h"
#include "request.h"
#include "unicode.h"
#include <algorithm>
#include <numeric>
#include <queue>

void tokenizer::init(const std::vector<std::string> & vocab) {
    text.clear();
    for (size_t i = 0; i < vocab.size(); i++) text.push_back(i < TOKEN_END_OF_TEXT ? token_text(vocab[i]) : vocab[i]);
    sorted.resize(std::min<size_t>(vocab.size(), TOKEN_END_OF_TEXT));
    std::iota(sorted.begin(), sorted.end(), 0);
    std::sort(sorted.begin(), sorted.end(), [&](int a, int b) { return text[a] < text[b]; });
    for (int b = 0; b < 256; b++) { const char c = (char) b; byte_id[b] = find({&c, 1}); }
}

int32_t tokenizer::find(std::string_view s) const {
    const auto i = std::lower_bound(sorted.begin(), sorted.end(), s, [&](int a, std::string_view b) { return std::string_view(text[a]) < b; });
    return i != sorted.end() && text[*i] == s ? *i : -1;
}

void tokenizer::word(std::string_view w, std::vector<int32_t> & out) const {
    if (const int32_t t = find(w); t >= 0) { out.push_back(t); return; }
    // merge the pair that makes the lowest id, the first one among equals, until none makes a token
    struct part { int prev, next, len; };
    struct pair { int32_t id; int at, len; bool operator<(const pair & o) const { return id != o.id ? id > o.id : at > o.at; } };
    const int n = (int) w.size();
    std::vector<part> p(n);
    std::priority_queue<pair> q;
    const auto look = [&](int a) {
        if (a < 0 || p[a].next >= n) return;
        const int len = p[a].len + p[p[a].next].len;
        if (const int32_t t = find(w.substr(a, len)); t >= 0) q.push({t, a, len});
    };
    for (int i = 0; i < n; i++) p[i] = {i - 1, i + 1, 1};
    for (int i = 0; i + 1 < n; i++) look(i);
    while (!q.empty()) {
        const pair m = q.top();
        q.pop();
        const int a = m.at, b = p[a].next;
        if (!p[a].len || b >= n || p[a].len + p[b].len != m.len) continue;  // one of the two has been merged since
        p[a].len = m.len, p[a].next = p[b].next, p[b].len = 0;
        if (p[a].next < n) p[p[a].next].prev = a;
        look(a), look(p[a].prev);
    }
    for (int i = 0; i < n; i = p[i].next) out.push_back(p[i].len == 1 ? byte_id[(uint8_t) w[i]] : find(w.substr(i, p[i].len)));
}

template <size_t N> static bool in(const uint32_t (&r)[N][2], uint32_t c) {
    size_t a = 0, b = N;
    while (a < b) { const size_t m = (a + b) / 2; if (r[m][1] < c) a = m + 1; else b = m; }
    return a < N && r[a][0] <= c;
}

// The words are the matches of this, by hand:  '(s|t|re|ve|m|ll|d) in any case  |  [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  |  \p{N}
//   |   ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*  |  \s*[\r\n]+  |  \s+(?!\S)  |  \s+
void tokenizer::encode(std::string_view s, std::vector<int32_t> & out) const {
    enum : uint8_t { LETTER = 1, MARK = 2, NUMBER = 4, SPACE = 8, LINE = 16 };
    struct ch { uint32_t at; uint8_t kind; };
    std::vector<ch> c;
    for (size_t i = 0; i < s.size();) {
        const uint8_t a = (uint8_t) s[i];
        size_t len = a < 0x80 ? 1 : a >= 0xf0 ? 4 : a >= 0xe0 ? 3 : a >= 0xc0 ? 2 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = len == 1 ? a : a & (0x7f >> len);
        for (size_t k = 1; k < len; k++) cp = cp << 6 | ((uint8_t) s[i + k] & 63);
        uint8_t kind = in(UNI_L, cp) ? LETTER : in(UNI_N, cp) ? NUMBER : in(UNI_M, cp) ? MARK : in(UNI_SPACE, cp) ? SPACE : 0;
        if (cp == '\r' || cp == '\n') kind |= LINE;
        c.push_back({(uint32_t) i, kind});
        i += len;
    }
    const size_t n = c.size();
    c.push_back({(uint32_t) s.size(), 0});
    const auto run = [&](size_t i, auto && ok) { while (i < n && ok(c[i].kind)) i++; return i; };
    const auto letters = [](uint8_t k) { return (k & (LETTER | MARK)) != 0; };
    const auto line = [](uint8_t k) { return (k & LINE) != 0; };
    const auto lower = [&](size_t i) { return i < n && c[i + 1].at - c[i].at == 1 ? (char) (s[c[i].at] | 32) : '\0'; };
    for (size_t i = 0; i < n;) {
        size_t e = i;
        if (s[c[i].at] == '\'') {
            const char x = lower(i + 1), y = lower(i + 2);
            if (x == 's' || x == 't' || x == 'm' || x == 'd') e = i + 2;
            else if ((x == 'r' && y == 'e') || (x == 'v' && y == 'e') || (x == 'l' && y == 'l')) e = i + 3;
        }
        if (e == i) {
            const size_t from = i + !(c[i].kind & (LETTER | NUMBER | LINE));
            e = run(from, letters);
            if (e == from) e = run(i, letters);
        }
        if (e == i && c[i].kind & NUMBER) e = i + 1;
        if (e == i) {
            const size_t from = i + (s[c[i].at] == ' ');
            if ((e = run(from, [](uint8_t k) { return k == 0; })) == from) e = i;
            else e = run(e, line);
        }
        if (e == i) {  // space
            e = run(i, [](uint8_t k) { return (k & SPACE) != 0; });
            size_t last = e;
            while (last > i && !line(c[last - 1].kind)) last--;
            if (last > i) e = last;
            else if (e < n && e - i > 1) e--;
        }
        word(s.substr(c[i].at, c[e].at - c[i].at), out);
        i = e;
    }
}

size_t utf8_whole(std::string_view s) {
    for (size_t back = 1; back <= 3 && back <= s.size(); back++) {
        const uint8_t a = (uint8_t) s[s.size() - back];
        if ((a & 0xc0) == 0x80) continue;
        const size_t len = a >= 0xf0 ? 4 : a >= 0xe0 ? 3 : a >= 0xc0 ? 2 : 1;
        return len > back ? s.size() - back : s.size();
    }
    return s.size();
}
