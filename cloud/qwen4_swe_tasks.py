from typing import Any


def build_swe_tasks_batch2() -> list[dict[str, Any]]:
    return [
        {
            "id": "swe_trie_autocomplete",
            "prompt": "Fix the prefix trie in `trie.py` so top-k frequency sorting, lexicographic tie-breaking, and delete pruning pass all unit tests.",
            "files": {
                "trie.py": (
                    "class PrefixTrie:\n"
                    "    def __init__(self):\n"
                    "        self.words: dict[str, int] = {}\n"
                    "    def insert(self, word: str, weight: int = 1):\n"
                    "        self.words[word] = weight\n"
                    "    def delete(self, word: str) -> bool:\n"
                    "        return self.words.pop(word, None) is not None\n"
                    "    def suggest(self, prefix: str, k: int = 3) -> list[str]:\n"
                    "        matches = [w for w in self.words if w.startswith(prefix)]\n"
                    "        matches.sort(key=lambda w: self.words[w], reverse=True)\n"
                    "        return matches[:k]\n"
                ),
                "test_trie.py": (
                    "import unittest\nfrom trie import PrefixTrie\n\n"
                    "class TestTrie(unittest.TestCase):\n"
                    "    def test_accumulate_and_tiebreak(self):\n"
                    "        t = PrefixTrie()\n"
                    "        t.insert('apple', 2)\n"
                    "        t.insert('apple', 3)\n"
                    "        t.insert('app', 5)\n"
                    "        t.insert('apply', 5)\n"
                    "        t.insert('ape', 1)\n"
                    "        self.assertEqual(t.suggest('ap', 3), ['app', 'apple', 'apply'])\n"
                    "        self.assertTrue(t.delete('app'))\n"
                    "        self.assertFalse(t.delete('app'))\n"
                    "        self.assertEqual(t.suggest('ap', 3), ['apple', 'apply', 'ape'])\n"
                    "        self.assertEqual(t.suggest('ap', 0), [])\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_ring_buffer",
            "prompt": "Fix the fixed-capacity overwrite ring buffer in `ringbuf.py` so wrap-around push, pop_oldest, and ordered snapshot pass all tests.",
            "files": {
                "ringbuf.py": (
                    "class RingBuffer:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        self.cap = capacity\n"
                    "        self.buf = []\n"
                    "    def push(self, item):\n"
                    "        self.buf.append(item)\n"
                    "        if len(self.buf) > self.cap:\n"
                    "            self.buf.pop()\n"
                    "    def pop_oldest(self):\n"
                    "        return self.buf.pop(0) if self.buf else None\n"
                    "    def to_list(self) -> list:\n"
                    "        return list(self.buf)\n"
                    "    def __len__(self):\n"
                    "        return len(self.buf)\n"
                ),
                "test_ringbuf.py": (
                    "import unittest\nfrom ringbuf import RingBuffer\n\n"
                    "class TestRing(unittest.TestCase):\n"
                    "    def test_overwrite_oldest(self):\n"
                    "        rb = RingBuffer(3)\n"
                    "        for x in [1, 2, 3, 4, 5]:\n"
                    "            rb.push(x)\n"
                    "        self.assertEqual(len(rb), 3)\n"
                    "        self.assertEqual(rb.to_list(), [3, 4, 5])\n"
                    "        self.assertEqual(rb.pop_oldest(), 3)\n"
                    "        rb.push(6)\n"
                    "        self.assertEqual(rb.to_list(), [4, 5, 6])\n"
                    "    def test_invalid_cap(self):\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            RingBuffer(0)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_expression_eval",
            "prompt": "Fix the safe arithmetic parser/evaluator in `expr.py` (no `eval()`!) so unary minus, right-associative `^`, parentheses, and division-by-zero pass all tests.",
            "files": {
                "expr.py": (
                    "def eval_expr(s: str) -> float:\n"
                    "    \"\"\"Evaluate + - * / ^, unary -, and parentheses without using Python eval/exec.\"\"\"\n"
                    "    parts = s.split()\n"
                    "    return float(parts[0])\n"
                ),
                "test_expr.py": (
                    "import unittest\nfrom expr import eval_expr\n\n"
                    "class TestExpr(unittest.TestCase):\n"
                    "    def test_precedence_and_power(self):\n"
                    "        self.assertAlmostEqual(eval_expr('2 + 3 * 4'), 14.0)\n"
                    "        self.assertAlmostEqual(eval_expr('2 ^ 3 ^ 2'), 512.0)\n"
                    "        self.assertAlmostEqual(eval_expr('-(3 + 2) * -4'), 20.0)\n"
                    "        self.assertAlmostEqual(eval_expr('(10 - 2.5) / 3'), 2.5)\n"
                    "    def test_errors(self):\n"
                    "        with self.assertRaises(ZeroDivisionError): eval_expr('1 / (2 - 2)')\n"
                    "        with self.assertRaises(ValueError): eval_expr('2 + * 3')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_union_find_rollback",
            "prompt": "Fix the rollbackable disjoint-set union in `dsu.py` so union, connected, components, snapshot, and rollback pass all tests.",
            "files": {
                "dsu.py": (
                    "class RollbackDSU:\n"
                    "    def __init__(self, n: int):\n"
                    "        self.parent = list(range(n))\n"
                    "        self.size = [1] * n\n"
                    "        self.components = n\n"
                    "        self._ops = []\n"
                    "    def find(self, x: int) -> int:\n"
                    "        while self.parent[x] != x:\n"
                    "            self.parent[x] = self.parent[self.parent[x]]\n"
                    "            x = self.parent[x]\n"
                    "        return x\n"
                    "    def union(self, a: int, b: int) -> bool:\n"
                    "        ra, rb = self.find(a), self.find(b)\n"
                    "        if ra == rb: return False\n"
                    "        self.parent[rb] = ra\n"
                    "        self.components -= 1\n"
                    "        return True\n"
                    "    def snapshot(self) -> int:\n"
                    "        return len(self._ops)\n"
                    "    def rollback(self, snap: int):\n"
                    "        pass\n"
                ),
                "test_dsu.py": (
                    "import unittest\nfrom dsu import RollbackDSU\n\n"
                    "class TestDSU(unittest.TestCase):\n"
                    "    def test_nested_rollback(self):\n"
                    "        d = RollbackDSU(5)\n"
                    "        d.union(0, 1)\n"
                    "        s1 = d.snapshot()\n"
                    "        d.union(1, 2)\n"
                    "        d.union(3, 4)\n"
                    "        self.assertEqual(d.components, 2)\n"
                    "        self.assertEqual(d.find(0), d.find(2))\n"
                    "        d.rollback(s1)\n"
                    "        self.assertEqual(d.components, 4)\n"
                    "        self.assertEqual(d.find(0), d.find(1))\n"
                    "        self.assertNotEqual(d.find(0), d.find(2))\n"
                    "        self.assertNotEqual(d.find(3), d.find(4))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_merkle_tree",
            "prompt": "Fix the SHA-256 Merkle tree in `merkle.py` (odd-leaf duplication, inclusion proof generation, and proof verification) until all tests pass.",
            "files": {
                "merkle.py": (
                    "import hashlib\n\n"
                    "def _h(data: bytes) -> bytes:\n"
                    "    return hashlib.sha256(data).digest()\n\n"
                    "class MerkleTree:\n"
                    "    def __init__(self, leaves: list[bytes]):\n"
                    "        self.leaves = [_h(x) for x in leaves]\n"
                    "    def root(self) -> bytes:\n"
                    "        return self.leaves[0] if self.leaves else b''\n"
                    "    def proof(self, idx: int) -> list[tuple[str, bytes]]:\n"
                    "        return []\n\n"
                    "def verify_proof(leaf: bytes, proof: list[tuple[str, bytes]], root: bytes) -> bool:\n"
                    "    return False\n"
                ),
                "test_merkle.py": (
                    "import unittest\nfrom merkle import MerkleTree, verify_proof\n\n"
                    "class TestMerkle(unittest.TestCase):\n"
                    "    def test_odd_and_even_proofs(self):\n"
                    "        for n in [1, 2, 3, 5, 8]:\n"
                    "            items = [f'tx-{i}'.encode() for i in range(n)]\n"
                    "            t = MerkleTree(items)\n"
                    "            r = t.root()\n"
                    "            for i, it in enumerate(items):\n"
                    "                p = t.proof(i)\n"
                    "                self.assertTrue(verify_proof(it, p, r))\n"
                    "                self.assertFalse(verify_proof(b'tampered', p, r))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_bencode_codec",
            "prompt": "Fix the BitTorrent bencode encoder/decoder in `bencode.py` (ints, negative ints, bytes, lists, sorted dicts, reject leading-zero ints) until all tests pass.",
            "files": {
                "bencode.py": (
                    "def bencode(obj) -> bytes:\n"
                    "    if isinstance(obj, int): return f'i{obj}e'.encode()\n"
                    "    if isinstance(obj, bytes): return f'{len(obj)}:'.encode() + obj\n"
                    "    raise TypeError(type(obj))\n\n"
                    "def bdecode(data: bytes):\n"
                    "    raise NotImplementedError\n"
                ),
                "test_bencode.py": (
                    "import unittest\nfrom bencode import bencode, bdecode\n\n"
                    "class TestBencode(unittest.TestCase):\n"
                    "    def test_roundtrip_nested(self):\n"
                    "        obj = {b'z': [1, -42, 0, b'hi'], b'a': {b'k': b''}}\n"
                    "        enc = bencode(obj)\n"
                    "        self.assertEqual(enc, b'd1:ad1:k0:e1:zli1ei-42ei0e2:hiee')\n"
                    "        self.assertEqual(bdecode(enc), obj)\n"
                    "    def test_reject_bad_ints_and_trailing(self):\n"
                    "        with self.assertRaises(ValueError): bdecode(b'i-0e')\n"
                    "        with self.assertRaises(ValueError): bdecode(b'i03e')\n"
                    "        with self.assertRaises(ValueError): bdecode(b'i1eEXTRA')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_wal_kvstore",
            "prompt": "Fix the append-only WAL key-value store in `wal_kv.py` so replay, deletes (tombstones), corrupt trailing line tolerance, and compaction pass all tests.",
            "files": {
                "wal_kv.py": (
                    "import json\nfrom pathlib import Path\n\n"
                    "class WalKV:\n"
                    "    def __init__(self, path: str | Path):\n"
                    "        self.path = Path(path)\n"
                    "        self._mem: dict[str, str] = {}\n"
                    "    def set(self, k: str, v: str):\n"
                    "        self._mem[k] = v\n"
                    "    def delete(self, k: str):\n"
                    "        self._mem.pop(k, None)\n"
                    "    def get(self, k: str) -> str | None:\n"
                    "        return self._mem.get(k)\n"
                    "    def compact(self):\n"
                    "        pass\n"
                ),
                "test_wal_kv.py": (
                    "import tempfile, unittest\nfrom pathlib import Path\nfrom wal_kv import WalKV\n\n"
                    "class TestWalKV(unittest.TestCase):\n"
                    "    def test_replay_tombstone_corrupt_tail_and_compact(self):\n"
                    "        with tempfile.TemporaryDirectory() as td:\n"
                    "            p = Path(td) / 'store.wal'\n"
                    "            kv = WalKV(p)\n"
                    "            kv.set('a', '1'); kv.set('b', '2'); kv.set('a', '3'); kv.delete('b')\n"
                    "            # Simulate torn write at end of WAL\n"
                    "            with open(p, 'a', encoding='utf-8') as f: f.write('{\"op\":\"set\",\"k\":\"corrupt')\n"
                    "            kv2 = WalKV(p)\n"
                    "            self.assertEqual(kv2.get('a'), '3')\n"
                    "            self.assertIsNone(kv2.get('b'))\n"
                    "            kv2.compact()\n"
                    "            lines = [l for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]\n"
                    "            self.assertEqual(len(lines), 1)\n"
                    "            self.assertEqual(WalKV(p).get('a'), '3')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_template_engine",
            "prompt": "Fix the mini template renderer in `tmpl.py` (`{{ var }}` with HTML escaping, `{{{ raw }}}` unescaped, dotted lookup, and `{% for x in items %}...{% endfor %}`) until all tests pass.",
            "files": {
                "tmpl.py": (
                    "import re\n\n"
                    "def render(template: str, ctx: dict) -> str:\n"
                    "    return re.sub(r'\\{\\{\\s*(\\w+)\\s*\\}\\}', lambda m: str(ctx.get(m.group(1), '')), template)\n"
                ),
                "test_tmpl.py": (
                    "import unittest\nfrom tmpl import render\n\n"
                    "class TestTmpl(unittest.TestCase):\n"
                    "    def test_escape_raw_dotted_and_loop(self):\n"
                    "        t = '<h1>{{ user.name }}</h1>{{{ badge }}}<ul>{% for it in items %}<li>{{ it }}</li>{% endfor %}</ul>'\n"
                    "        out = render(t, {'user': {'name': 'A <B>'}, 'badge': '<b>OK</b>', 'items': ['x&y', 'z']})\n"
                    "        self.assertEqual(out, '<h1>A &lt;B&gt;</h1><b>OK</b><ul><li>x&amp;y</li><li>z</li></ul>')\n"
                    "    def test_missing_var_raises(self):\n"
                    "        with self.assertRaises(KeyError): render('Hi {{ missing }}', {})\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_sliding_window_rate",
            "prompt": "Fix the sliding-window counter rate limiter in `sw_rate.py` so exact event timestamps, window expiry, and remaining quota pass all tests.",
            "files": {
                "sw_rate.py": (
                    "class SlidingWindowLimiter:\n"
                    "    def __init__(self, limit: int, window_sec: float):\n"
                    "        self.limit = limit\n"
                    "        self.window = window_sec\n"
                    "        self.events: dict[str, list[float]] = {}\n"
                    "    def allow(self, key: str, now: float) -> bool:\n"
                    "        ev = self.events.setdefault(key, [])\n"
                    "        if len(ev) < self.limit:\n"
                    "            ev.append(now)\n"
                    "            return True\n"
                    "        return False\n"
                    "    def remaining(self, key: str, now: float) -> int:\n"
                    "        return max(0, self.limit - len(self.events.get(key, [])))\n"
                ),
                "test_sw_rate.py": (
                    "import unittest\nfrom sw_rate import SlidingWindowLimiter\n\n"
                    "class TestSW(unittest.TestCase):\n"
                    "    def test_expiry_and_per_key_isolation(self):\n"
                    "        rl = SlidingWindowLimiter(2, 10.0)\n"
                    "        self.assertTrue(rl.allow('u1', 1.0))\n"
                    "        self.assertTrue(rl.allow('u1', 5.0))\n"
                    "        self.assertFalse(rl.allow('u1', 9.9))\n"
                    "        self.assertEqual(rl.remaining('u1', 10.9), 0)\n"
                    "        self.assertEqual(rl.remaining('u1', 11.0), 1)\n"
                    "        self.assertTrue(rl.allow('u1', 11.0))\n"
                    "        self.assertTrue(rl.allow('u2', 11.0))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_consistent_hash",
            "prompt": "Fix the consistent hash ring in `hashring.py` (virtual nodes, wrap-around lookup, node removal, and distinct N-replica selection) until all tests pass.",
            "files": {
                "hashring.py": (
                    "class ConsistentHashRing:\n"
                    "    def __init__(self, replicas: int = 50):\n"
                    "        self.replicas = replicas\n"
                    "        self.nodes: list[str] = []\n"
                    "    def add_node(self, node: str):\n"
                    "        self.nodes.append(node)\n"
                    "    def remove_node(self, node: str):\n"
                    "        self.nodes.remove(node)\n"
                    "    def get_nodes(self, key: str, count: int = 1) -> list[str]:\n"
                    "        return self.nodes[:count]\n"
                ),
                "test_hashring.py": (
                    "import unittest\nfrom hashring import ConsistentHashRing\n\n"
                    "class TestRing(unittest.TestCase):\n"
                    "    def test_minimal_movement_and_distinct_replicas(self):\n"
                    "        r = ConsistentHashRing(replicas=64)\n"
                    "        for n in ['n1', 'n2', 'n3', 'n4']: r.add_node(n)\n"
                    "        before = {f'k{i}': r.get_nodes(f'k{i}', 1)[0] for i in range(400)}\n"
                    "        self.assertEqual(len(set(before.values())), 4)\n"
                    "        for i in range(20):\n"
                    "            reps = r.get_nodes(f'k{i}', 3)\n"
                    "            self.assertEqual(len(reps), 3)\n"
                    "            self.assertEqual(len(set(reps)), 3)\n"
                    "        r.remove_node('n4')\n"
                    "        # Keys not on n4 must NOT move!\n"
                    "        for k, old in before.items():\n"
                    "            if old != 'n4':\n"
                    "                self.assertEqual(r.get_nodes(k, 1)[0], old)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_dotenv_parser",
            "prompt": "Fix the `.env` parser in `dotenv_parse.py` (`export ` prefix, inline comments outside quotes, escape sequences in double quotes, literal single quotes) until all tests pass.",
            "files": {
                "dotenv_parse.py": (
                    "def parse_dotenv(text: str) -> dict[str, str]:\n"
                    "    out = {}\n"
                    "    for line in text.splitlines():\n"
                    "        if '=' in line:\n"
                    "            k, v = line.split('=', 1)\n"
                    "            out[k.strip()] = v.strip()\n"
                    "    return out\n"
                ),
                "test_dotenv_parse.py": (
                    "import unittest\nfrom dotenv_parse import parse_dotenv\n\n"
                    "class TestDotenv(unittest.TestCase):\n"
                    "    def test_quotes_comments_and_export(self):\n"
                    "        raw = '''\n"
                    "        # full comment\n"
                    "        export API_KEY = sk_123  # inline comment\n"
                    "        MSG=\"hello\\\\nworld # not comment\"\n"
                    "        RAW='keep \\\\n literal # too'\n"
                    "        EMPTY=\n"
                    "        '''\n"
                    "        d = parse_dotenv(raw)\n"
                    "        self.assertEqual(d['API_KEY'], 'sk_123')\n"
                    "        self.assertEqual(d['MSG'], 'hello\\nworld # not comment')\n"
                    "        self.assertEqual(d['RAW'], 'keep \\\\n literal # too')\n"
                    "        self.assertEqual(d['EMPTY'], '')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_fsm_order_engine",
            "prompt": "Fix the limit order book matching engine in `orderbook.py` (price-time priority, partial fills, cancel) until all unit tests pass.",
            "files": {
                "orderbook.py": (
                    "class OrderBook:\n"
                    "    def __init__(self):\n"
                    "        self.bids = []\n"
                    "        self.asks = []\n"
                    "    def place(self, oid: str, side: str, price: int, qty: int) -> list[tuple[str, str, int, int]]:\n"
                    "        \"\"\"Return list of trades (buy_oid, sell_oid, trade_price, trade_qty) at resting order price.\"\"\"\n"
                    "        return []\n"
                    "    def cancel(self, oid: str) -> bool:\n"
                    "        return False\n"
                ),
                "test_orderbook.py": (
                    "import unittest\nfrom orderbook import OrderBook\n\n"
                    "class TestOB(unittest.TestCase):\n"
                    "    def test_price_time_partial_and_cancel(self):\n"
                    "        ob = OrderBook()\n"
                    "        self.assertEqual(ob.place('s1', 'sell', 100, 5), [])\n"
                    "        self.assertEqual(ob.place('s2', 'sell', 100, 5), [])\n"
                    "        self.assertEqual(ob.place('s3', 'sell', 99, 3), [])\n"
                    "        trades = ob.place('b1', 'buy', 101, 10)\n"
                    "        self.assertEqual(trades, [('b1', 's3', 99, 3), ('b1', 's1', 100, 5), ('b1', 's2', 100, 2)])\n"
                    "        self.assertTrue(ob.cancel('s2'))\n"
                    "        self.assertFalse(ob.cancel('s2'))\n"
                    "        self.assertEqual(ob.place('b2', 'buy', 100, 1), [])\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_lzw_codec",
            "prompt": "Fix the LZW compressor/decompressor in `lzw.py` (including the KwKwK special case and empty input) until all tests pass.",
            "files": {
                "lzw.py": (
                    "def compress(data: bytes) -> list[int]:\n"
                    "    return list(data)\n"
                    "def decompress(codes: list[int]) -> bytes:\n"
                    "    return bytes(codes)\n"
                ),
                "test_lzw.py": (
                    "import unittest\nfrom lzw import compress, decompress\n\n"
                    "class TestLZW(unittest.TestCase):\n"
                    "    def test_roundtrip_and_kwkwk(self):\n"
                    "        for payload in [b'', b'A', b'ABABABABABABABA', b'TOBEORNOTTOBEORTOBEORNOT', bytes(range(256)) * 2]:\n"
                    "            codes = compress(payload)\n"
                    "            self.assertEqual(decompress(codes), payload)\n"
                    "        self.assertLess(len(compress(b'ABABABABABABABABABAB')), 12)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_jwt_hs256",
            "prompt": "Fix the HS256 JWT signer/verifier in `mini_jwt.py` (base64url without padding, constant-time HMAC check, `exp`/`nbf` validation) until all tests pass.",
            "files": {
                "mini_jwt.py": (
                    "import base64, json\n\n"
                    "def encode_hs256(payload: dict, secret: bytes) -> str:\n"
                    "    return base64.b64encode(json.dumps(payload).encode()).decode()\n\n"
                    "def decode_hs256(token: str, secret: bytes, now: float) -> dict:\n"
                    "    return json.loads(base64.b64decode(token))\n"
                ),
                "test_mini_jwt.py": (
                    "import unittest\nfrom mini_jwt import encode_hs256, decode_hs256\n\n"
                    "class TestJWT(unittest.TestCase):\n"
                    "    def test_sign_verify_and_claims(self):\n"
                    "        sec = b'super-secret'\n"
                    "        tok = encode_hs256({'sub': '42', 'nbf': 100, 'exp': 200}, sec)\n"
                    "        self.assertEqual(len(tok.split('.')), 3)\n"
                    "        self.assertNotIn('=', tok)\n"
                    "        self.assertEqual(decode_hs256(tok, sec, now=150)['sub'], '42')\n"
                    "        with self.assertRaises(ValueError): decode_hs256(tok, b'wrong', now=150)\n"
                    "        with self.assertRaises(ValueError): decode_hs256(tok, sec, now=99)\n"
                    "        with self.assertRaises(ValueError): decode_hs256(tok, sec, now=200)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_sql_where_eval",
            "prompt": "Fix the mini SQL WHERE evaluator in `sql_where.py` (`AND`/`OR`/`NOT` precedence, parentheses, `=`, `!=`, `>`, `<`, `IN (...)`, `IS NULL`, `IS NOT NULL`) until all tests pass.",
            "files": {
                "sql_where.py": (
                    "def eval_where(expr: str, row: dict) -> bool:\n"
                    "    return False\n"
                ),
                "test_sql_where.py": (
                    "import unittest\nfrom sql_where import eval_where\n\n"
                    "class TestSQLWhere(unittest.TestCase):\n"
                    "    def test_precedence_in_and_null(self):\n"
                    "        row = {'age': 25, 'role': 'eng', 'deleted_at': None}\n"
                    "        self.assertTrue(eval_where(\"role = 'admin' OR age >= 21 AND deleted_at IS NULL\", row))\n"
                    "        self.assertFalse(eval_where(\"NOT (role IN ('eng', 'ops'))\", row))\n"
                    "        self.assertTrue(eval_where(\"age > 20 AND deleted_at IS NOT NULL OR role = 'eng'\", row))\n"
                    "        self.assertFalse(eval_where(\"deleted_at = 'x'\", row))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_rle_frame_codec",
            "prompt": "Fix the binary length-prefixed CRC32 frame codec in `framing.py` (streaming partial chunks, multi-frame packets, corrupt CRC rejection) until all tests pass.",
            "files": {
                "framing.py": (
                    "import struct, zlib\n\n"
                    "def encode_frame(payload: bytes) -> bytes:\n"
                    "    return struct.pack('>I', len(payload)) + payload\n\n"
                    "class FrameDecoder:\n"
                    "    def feed(self, chunk: bytes) -> list[bytes]:\n"
                    "        return [chunk]\n"
                ),
                "test_framing.py": (
                    "import unittest\nfrom framing import encode_frame, FrameDecoder\n\n"
                    "class TestFraming(unittest.TestCase):\n"
                    "    def test_split_chunks_and_crc(self):\n"
                    "        stream = encode_frame(b'hello') + encode_frame(b'') + encode_frame(b'world!')\n"
                    "        dec = FrameDecoder()\n"
                    "        got = []\n"
                    "        for i in range(0, len(stream), 3):\n"
                    "            got.extend(dec.feed(stream[i:i+3]))\n"
                    "        self.assertEqual(got, [b'hello', b'', b'world!'])\n"
                    "        bad = bytearray(encode_frame(b'secret'))\n"
                    "        bad[-1] ^= 0xFF\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            FrameDecoder().feed(bytes(bad))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_calendar_rrule",
            "prompt": "Fix the monthly recurrence generator in `rrule.py` (clamping Jan 31 to Feb 28/29 across leap years, interval steps, and count/until bounds) until all tests pass.",
            "files": {
                "rrule.py": (
                    "from datetime import date\n\n"
                    "def monthly_dates(start: date, interval: int = 1, count: int | None = None, until: date | None = None) -> list[date]:\n"
                    "    out = [start]\n"
                    "    return out\n"
                ),
                "test_rrule.py": (
                    "import unittest\nfrom datetime import date\nfrom rrule import monthly_dates\n\n"
                    "class TestRRule(unittest.TestCase):\n"
                    "    def test_end_of_month_leap_and_nonleap(self):\n"
                    "        self.assertEqual(\n"
                    "            monthly_dates(date(2024, 1, 31), interval=1, count=4),\n"
                    "            [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30)],\n"
                    "        )\n"
                    "        self.assertEqual(\n"
                    "            monthly_dates(date(2025, 1, 31), interval=1, until=date(2025, 3, 15)),\n"
                    "            [date(2025, 1, 31), date(2025, 2, 28)],\n"
                    "        )\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_graph_dijkstra",
            "prompt": "Fix Dijkstra's shortest path in `shortest.py` (negative-edge ValueError, unreachable None, exact path reconstruction) until all tests pass.",
            "files": {
                "shortest.py": (
                    "def shortest_path(graph: dict[str, list[tuple[str, float]]], src: str, dst: str):\n"
                    "    return None\n"
                ),
                "test_shortest.py": (
                    "import unittest\nfrom shortest import shortest_path\n\n"
                    "class TestShortest(unittest.TestCase):\n"
                    "    def test_paths_and_negative_guard(self):\n"
                    "        g = {'A': [('B', 4), ('C', 1)], 'C': [('B', 2), ('D', 5)], 'B': [('D', 1)], 'D': [], 'Z': []}\n"
                    "        self.assertEqual(shortest_path(g, 'A', 'D'), (4, ['A', 'C', 'B', 'D']))\n"
                    "        self.assertIsNone(shortest_path(g, 'A', 'Z'))\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            shortest_path({'A': [('B', -1)], 'B': []}, 'A', 'B')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_fixed_point_q8_row",
            "prompt": "Fix the per-row symmetric Q8_ROW tensor quantizer/dequantizer in `q8row.py` (exact binary `[f32 scales | int8 weights]` layout, zero-row safety, roundtrip error bound) until all tests pass.",
            "files": {
                "q8row.py": (
                    "import struct\n\n"
                    "def quant_q8_row(rows: list[list[float]]) -> bytes:\n"
                    "    raise NotImplementedError\n\n"
                    "def dequant_q8_row(raw: bytes, n_rows: int, n_cols: int) -> list[list[float]]:\n"
                    "    raise NotImplementedError\n"
                ),
                "test_q8row.py": (
                    "import unittest\nfrom q8row import quant_q8_row, dequant_q8_row\n\n"
                    "class TestQ8Row(unittest.TestCase):\n"
                    "    def test_layout_zero_row_and_accuracy(self):\n"
                    "        mat = [[0.0, 0.0, 0.0, 0.0], [1.27, -0.635, 0.0, 0.3175]]\n"
                    "        raw = quant_q8_row(mat)\n"
                    "        self.assertEqual(len(raw), 2 * 4 + 2 * 4)\n"
                    "        rec = dequant_q8_row(raw, 2, 4)\n"
                    "        self.assertEqual(rec[0], [0.0, 0.0, 0.0, 0.0])\n"
                    "        for a, b in zip(mat[1], rec[1]):\n"
                    "            self.assertAlmostEqual(a, b, places=2)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_chunked_http_decoder",
            "prompt": "Fix the incremental HTTP chunked transfer-encoding decoder in `chunked.py` (hex sizes, chunk extensions `;foo=bar`, arbitrary split boundaries, trailing CRLF) until all tests pass.",
            "files": {
                "chunked.py": (
                    "class ChunkedDecoder:\n"
                    "    def __init__(self):\n"
                    "        self.done = False\n"
                    "    def feed(self, data: bytes) -> bytes:\n"
                    "        return b''\n"
                ),
                "test_chunked.py": (
                    "import unittest\nfrom chunked import ChunkedDecoder\n\n"
                    "class TestChunked(unittest.TestCase):\n"
                    "    def test_byte_by_byte_and_extensions(self):\n"
                    "        raw = b'4;ext=1\\r\\nWiki\\r\\n5\\r\\npedia\\r\\n0\\r\\n\\r\\n'\n"
                    "        dec = ChunkedDecoder()\n"
                    "        out = bytearray()\n"
                    "        for i in range(len(raw)):\n"
                    "            out.extend(dec.feed(raw[i:i+1]))\n"
                    "        self.assertEqual(bytes(out), b'Wikipedia')\n"
                    "        self.assertTrue(dec.done)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_ip_cidr_matcher",
            "prompt": "Fix the IPv4 CIDR longest-prefix-match router in `cidr.py` (validation, /0 default route, most-specific prefix wins) until all tests pass.",
            "files": {
                "cidr.py": (
                    "class CIDRRouter:\n"
                    "    def __init__(self):\n"
                    "        self.routes = []\n"
                    "    def add_route(self, cidr: str, target: str):\n"
                    "        self.routes.append((cidr, target))\n"
                    "    def lookup(self, ip: str) -> str | None:\n"
                    "        return None\n"
                ),
                "test_cidr.py": (
                    "import unittest\nfrom cidr import CIDRRouter\n\n"
                    "class TestCIDR(unittest.TestCase):\n"
                    "    def test_lpm_and_validation(self):\n"
                    "        r = CIDRRouter()\n"
                    "        r.add_route('0.0.0.0/0', 'default')\n"
                    "        r.add_route('10.0.0.0/8', 'corp')\n"
                    "        r.add_route('10.20.0.0/16', 'prod')\n"
                    "        r.add_route('10.20.30.40/32', 'bastion')\n"
                    "        self.assertEqual(r.lookup('10.20.30.40'), 'bastion')\n"
                    "        self.assertEqual(r.lookup('10.20.99.1'), 'prod')\n"
                    "        self.assertEqual(r.lookup('10.99.1.1'), 'corp')\n"
                    "        self.assertEqual(r.lookup('8.8.8.8'), 'default')\n"
                    "        with self.assertRaises(ValueError): r.lookup('999.1.2.3')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_gitignore_matcher",
            "prompt": "Fix the `.gitignore`-style matcher in `ignore.py` (comments, negation `!`, directory-only trailing `/`, anchored leading `/`, last-rule-wins) until all tests pass.",
            "files": {
                "ignore.py": (
                    "def is_ignored(rules: list[str], path: str, is_dir: bool = False) -> bool:\n"
                    "    return False\n"
                ),
                "test_ignore.py": (
                    "import unittest\nfrom ignore import is_ignored\n\n"
                    "class TestIgnore(unittest.TestCase):\n"
                    "    def test_rules_precedence(self):\n"
                    "        rules = ['# comment', '*.log', '!important.log', 'build/', '/root_only.txt']\n"
                    "        self.assertTrue(is_ignored(rules, 'a/b/debug.log'))\n"
                    "        self.assertFalse(is_ignored(rules, 'a/b/important.log'))\n"
                    "        self.assertTrue(is_ignored(rules, 'build', is_dir=True))\n"
                    "        self.assertFalse(is_ignored(rules, 'build', is_dir=False))\n"
                    "        self.assertTrue(is_ignored(rules, 'root_only.txt'))\n"
                    "        self.assertFalse(is_ignored(rules, 'sub/root_only.txt'))\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_deep_merge_config",
            "prompt": "Fix the immutable deep config merger in `merge_cfg.py` (nested dicts merge recursively, None deletes key when `prune_none=True`, lists replace by default, never mutates inputs) until all tests pass.",
            "files": {
                "merge_cfg.py": (
                    "def deep_merge(base: dict, override: dict, prune_none: bool = False) -> dict:\n"
                    "    base.update(override)\n"
                    "    return base\n"
                ),
                "test_merge_cfg.py": (
                    "import unittest\nfrom merge_cfg import deep_merge\n\n"
                    "class TestMerge(unittest.TestCase):\n"
                    "    def test_immutability_and_prune(self):\n"
                    "        a = {'db': {'host': 'localhost', 'port': 5432}, 'tags': ['a']}\n"
                    "        b = {'db': {'port': 5433, 'host': None}, 'tags': ['b', 'c']}\n"
                    "        out = deep_merge(a, b, prune_none=True)\n"
                    "        self.assertEqual(out, {'db': {'port': 5433}, 'tags': ['b', 'c']})\n"
                    "        self.assertEqual(a, {'db': {'host': 'localhost', 'port': 5432}, 'tags': ['a']})\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_retry_backoff_policy",
            "prompt": "Fix the retry scheduler in `retry_policy.py` (exponential backoff with cap, deterministic jitter hook, retryable exception predicate, max attempts) until all tests pass.",
            "files": {
                "retry_policy.py": (
                    "def run_with_retry(fn, max_attempts: int = 3, base_delay: float = 1.0, max_delay: float = 10.0, retry_on=(Exception,), sleep_fn=lambda d: None):\n"
                    "    return fn()\n"
                ),
                "test_retry_policy.py": (
                    "import unittest\nfrom retry_policy import run_with_retry\n\n"
                    "class TestRetry(unittest.TestCase):\n"
                    "    def test_backoff_cap_and_non_retryable(self):\n"
                    "        sleeps = []\n"
                    "        calls = [0]\n"
                    "        def flaky():\n"
                    "            calls[0] += 1\n"
                    "            if calls[0] < 4: raise TimeoutError('busy')\n"
                    "            return 'ok'\n"
                    "        res = run_with_retry(flaky, max_attempts=5, base_delay=2.0, max_delay=5.0, retry_on=(TimeoutError,), sleep_fn=sleeps.append)\n"
                    "        self.assertEqual(res, 'ok')\n"
                    "        self.assertEqual(sleeps, [2.0, 4.0, 5.0])\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            run_with_retry(lambda: (_ for _ in ()).throw(ValueError('bad')), max_attempts=3, retry_on=(TimeoutError,), sleep_fn=sleeps.append)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_myers_patch",
            "prompt": "Fix the line diff & patch applier in `linediff.py` (compute edit ops `eq`/`del`/`ins` and apply them cleanly to reconstruct target lines) until all tests pass.",
            "files": {
                "linediff.py": (
                    "def compute_diff(old: list[str], new: list[str]) -> list[tuple[str, str]]:\n"
                    "    return [('del', l) for l in old] + [('ins', l) for l in new]\n\n"
                    "def apply_diff(old: list[str], ops: list[tuple[str, str]]) -> list[str]:\n"
                    "    return []\n"
                ),
                "test_linediff.py": (
                    "import unittest\nfrom linediff import compute_diff, apply_diff\n\n"
                    "class TestDiff(unittest.TestCase):\n"
                    "    def test_minimal_and_roundtrip(self):\n"
                    "        old = ['a', 'b', 'c', 'd', 'e']\n"
                    "        new = ['a', 'x', 'c', 'e', 'f']\n"
                    "        ops = compute_diff(old, new)\n"
                    "        self.assertEqual(apply_diff(old, ops), new)\n"
                    "        eq_cnt = sum(1 for k, _ in ops if k == 'eq')\n"
                    "        self.assertEqual(eq_cnt, 3)\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            apply_diff(['wrong'], ops)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_sparse_csr",
            "prompt": "Fix the CSR sparse matrix in `csr.py` (COO-to-CSR build summing duplicates, SpMV `matvec`, and exact CSR transpose) until all tests pass.",
            "files": {
                "csr.py": (
                    "class CSRMatrix:\n"
                    "    def __init__(self, n_rows: int, n_cols: int, entries: list[tuple[int, int, float]]):\n"
                    "        self.n_rows = n_rows\n"
                    "        self.n_cols = n_cols\n"
                    "    def matvec(self, x: list[float]) -> list[float]:\n"
                    "        return [0.0] * self.n_rows\n"
                    "    def transpose(self) -> 'CSRMatrix':\n"
                    "        return self\n"
                ),
                "test_csr.py": (
                    "import unittest\nfrom csr import CSRMatrix\n\n"
                    "class TestCSR(unittest.TestCase):\n"
                    "    def test_sum_dups_matvec_and_transpose(self):\n"
                    "        m = CSRMatrix(2, 3, [(0, 1, 2.0), (0, 1, 3.0), (1, 0, -1.0), (1, 2, 4.0)])\n"
                    "        self.assertEqual(m.matvec([10.0, 2.0, 0.5]), [10.0, -8.0])\n"
                    "        mt = m.transpose()\n"
                    "        self.assertEqual(mt.matvec([1.0, 2.0]), [-2.0, 5.0, 8.0])\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_url_query_codec",
            "prompt": "Fix the URL query string encoder/decoder in `qs.py` (`+` as space in query, `%XX` UTF-8 decoding, repeated keys preserved in order, deterministic encoding) until all tests pass.",
            "files": {
                "qs.py": (
                    "def parse_query(qs: str) -> dict[str, list[str]]:\n"
                    "    return {}\n"
                    "def encode_query(params: dict[str, list[str]]) -> str:\n"
                    "    return ''\n"
                ),
                "test_qs.py": (
                    "import unittest\nfrom qs import parse_query, encode_query\n\n"
                    "class TestQS(unittest.TestCase):\n"
                    "    def test_parse_and_encode(self):\n"
                    "        d = parse_query('?q=hello+world&tag=a&tag=b%26c&empty=')\n"
                    "        self.assertEqual(d, {'q': ['hello world'], 'tag': ['a', 'b&c'], 'empty': ['']})\n"
                    "        self.assertEqual(parse_query(encode_query(d)), d)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_bloom_filter",
            "prompt": "Fix the bit-array Bloom filter in `bloom.py` (zero false negatives, bytearray storage, deterministic double hashing, size validation) until all tests pass.",
            "files": {
                "bloom.py": (
                    "class BloomFilter:\n"
                    "    def __init__(self, num_bits: int, num_hashes: int):\n"
                    "        self.num_bits = num_bits\n"
                    "        self.num_hashes = num_hashes\n"
                    "    def add(self, item: str):\n"
                    "        pass\n"
                    "    def __contains__(self, item: str) -> bool:\n"
                    "        return False\n"
                ),
                "test_bloom.py": (
                    "import unittest\nfrom bloom import BloomFilter\n\n"
                    "class TestBloom(unittest.TestCase):\n"
                    "    def test_no_false_negatives_and_low_fp(self):\n"
                    "        bf = BloomFilter(4096, 4)\n"
                    "        for i in range(300): bf.add(f'item-{i}')\n"
                    "        for i in range(300): self.assertIn(f'item-{i}', bf)\n"
                    "        fps = sum(1 for i in range(1000, 1500) if f'item-{i}' in bf)\n"
                    "        self.assertLess(fps, 15)\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_yaml_subset",
            "prompt": "Fix the indentation-based YAML subset parser in `miniyaml.py` (nested mappings, `- item` lists, bool/int/null typing, comments) until all tests pass.",
            "files": {
                "miniyaml.py": (
                    "def parse_yaml(text: str) -> dict:\n"
                    "    return {}\n"
                ),
                "test_miniyaml.py": (
                    "import unittest\nfrom miniyaml import parse_yaml\n\n"
                    "class TestYAML(unittest.TestCase):\n"
                    "    def test_nested_dict_and_list(self):\n"
                    "        src = '''\n"
                    "        # config\n"
                    "        name: plato\n"
                    "        enabled: true\n"
                    "        retries: 3\n"
                    "        empty: null\n"
                    "        server:\n"
                    "          host: 127.0.0.1\n"
                    "          ports:\n"
                    "            - 8080\n"
                    "            - 8443\n"
                    "        '''\n"
                    "        d = parse_yaml(src)\n"
                    "        self.assertEqual(d, {'name': 'plato', 'enabled': True, 'retries': 3, 'empty': None, 'server': {'host': '127.0.0.1', 'ports': [8080, 8443]}})\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
        {
            "id": "swe_singleflight_cache",
            "prompt": "Fix the memoizing cache in `sf_cache.py` (TTL expiry, cache negative/error non-caching, loader call count, invalidate) until all tests pass.",
            "files": {
                "sf_cache.py": (
                    "class MemoCache:\n"
                    "    def __init__(self, ttl: float):\n"
                    "        self.ttl = ttl\n"
                    "        self._store = {}\n"
                    "    def get_or_load(self, key: str, now: float, loader):\n"
                    "        if key not in self._store:\n"
                    "            self._store[key] = loader()\n"
                    "        return self._store[key]\n"
                    "    def invalidate(self, key: str):\n"
                    "        pass\n"
                ),
                "test_sf_cache.py": (
                    "import unittest\nfrom sf_cache import MemoCache\n\n"
                    "class TestSF(unittest.TestCase):\n"
                    "    def test_ttl_error_and_invalidate(self):\n"
                    "        c = MemoCache(ttl=5.0)\n"
                    "        n = [0]\n"
                    "        def ok(): n[0] += 1; return f'v{n[0]}'\n"
                    "        self.assertEqual(c.get_or_load('k', 0.0, ok), 'v1')\n"
                    "        self.assertEqual(c.get_or_load('k', 4.9, ok), 'v1')\n"
                    "        self.assertEqual(c.get_or_load('k', 5.0, ok), 'v2')\n"
                    "        c.invalidate('k')\n"
                    "        self.assertEqual(c.get_or_load('k', 5.1, ok), 'v3')\n"
                    "        with self.assertRaises(RuntimeError):\n"
                    "            c.get_or_load('bad', 6.0, lambda: (_ for _ in ()).throw(RuntimeError('boom')))\n"
                    "        self.assertEqual(c.get_or_load('bad', 6.1, ok), 'v4')\n"
                    "if __name__ == '__main__': unittest.main()\n"
                ),
            },
        },
    ]
