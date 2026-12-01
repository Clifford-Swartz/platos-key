"""
Curated datasets for Plato's Key cross-model geometric alignment & coding transfer:
1. ANCHOR_PROMPTS: 160 diverse concept/entity/code anchors for fitting the closed-form
   orthogonal Procrustes rotation (R, s) between any Donor and Recipient LLM.
2. SWAP_TESTS: Classic Stanford entity swaps ("France" -> "Germany" => "Paris") AND
   coding concept swaps ("merge sort" -> "bubble sort" => "O(n log n)").
3. CODING_CONTRAST_PAIRS: 40 sharp contrastive (clean/rigorous vs buggy/sloppy) coding pairs
   used to extract pure coding-prowess steering vectors & bug-detector probes on the Donor.
4. CODING_EVAL_TASKS: 10 self-verifying, tricky Python coding problems with real executable
   unit tests (edge cases that trip up 9B models!) for real A/B pass@1 measurement.
"""

# ── 1. Anchor Manifold Prompts (160 diverse entities, CS concepts, math, science, code) ──
ANCHOR_PROMPTS = [
    # Countries / geography (anchors factual world manifold cleanly)
    "The country France", "The country Germany", "The country Japan", "The country Italy",
    "The country Spain", "The country Brazil", "The country Canada", "The country India",
    "The country Egypt", "The country Greece", "The country Sweden", "The country Norway",
    "The country Poland", "The country Mexico", "The country Turkey", "The country Korea",
    "The country Australia", "The country Argentina", "The country Portugal", "The country Switzerland",
    "The city Paris", "The city Berlin", "The city Tokyo", "The city Rome",
    "The city Madrid", "The city London", "The city Cairo", "The city Athens",
    "The city Stockholm", "The city Warsaw", "The city Lisbon", "The city Seoul",
    # Programming languages & ecosystems
    "The programming language Rust", "The programming language Python",
    "The programming language C++", "The programming language JavaScript",
    "The programming language TypeScript", "The programming language Go",
    "The programming language Java", "The programming language Haskell",
    "The programming language Assembly", "The programming language SQL",
    "The programming language Zig", "The programming language Swift",
    # Algorithms & data structures
    "The algorithm bubble sort", "The algorithm merge sort",
    "The algorithm quicksort", "The algorithm binary search",
    "The algorithm breadth-first search", "The algorithm depth-first search",
    "The algorithm Dijkstra's shortest path", "The algorithm dynamic programming",
    "The algorithm A* search", "The algorithm radix sort",
    "The data structure hash table", "The data structure binary search tree",
    "The data structure linked list", "The data structure min heap",
    "The data structure trie", "The data structure red-black tree",
    "The data structure ring buffer", "The data structure stack",
    "The data structure queue", "The data structure Bloom filter",
    "The data structure union-find", "The data structure segment tree",
    # Systems, networking, compilers, hardware
    "The protocol HTTP", "The protocol TCP", "The protocol UDP", "The protocol DNS",
    "The protocol TLS", "The protocol SSH", "The protocol WebSocket", "The protocol gRPC",
    "The concept memory leak", "The concept race condition", "The concept deadlock",
    "The concept buffer overflow", "The concept null pointer dereference",
    "The concept stack overflow", "The concept integer overflow", "The concept use-after-free",
    "The concept cache miss", "The concept branch misprediction", "The concept page fault",
    "The concept mutex lock", "The concept atomic compare-and-swap", "The concept garbage collection",
    "The concept borrow checker", "The concept tail recursion", "The concept memoization",
    "The concept immutability", "The concept closure", "The concept coroutine",
    "The HTTP status 200", "The HTTP status 404", "The HTTP status 500", "The HTTP status 401",
    "The HTTP status 403", "The HTTP status 301", "The HTTP status 429", "The HTTP status 503",
    # Math & physics concepts
    "The constant pi", "The number zero", "The number infinity",
    "The operation matrix multiplication", "The operation Fourier transform",
    "The operation singular value decomposition", "The operation gradient descent",
    "The operation cosine similarity", "The operation dot product", "The operation convolution",
    "The element hydrogen", "The element carbon", "The element oxygen", "The element iron",
    "The element gold", "The element silicon", "The element copper", "The element uranium",
    "The planet Mercury", "The planet Venus", "The planet Earth", "The planet Mars",
    "The planet Jupiter", "The planet Saturn", "The planet Uranus", "The planet Neptune",
    # Code syntax & idioms (anchors code token subspace directly!)
    "def binary_search(arr, target):",
    "def merge_sort(arr):",
    "def lru_cache(capacity):",
    "def topological_sort(graph):",
    "fn main() -> Result<(), Error> {",
    "impl Iterator for Range {",
    "async fn fetch_json(url: &str) {",
    "SELECT id, COUNT(*) FROM users GROUP BY",
    "for (int i = 0; i < n; ++i) {",
    "while left <= right:",
    "try:\n    data = json.loads(raw)\nexcept",
    "if len(items) == 0:\n    return",
    "return sorted(intervals, key=lambda x: x[0])",
    "dp = [[0] * (m + 1) for _ in range(n + 1)]",
    "heapq.heappush(pq, (dist, node))",
    "collections.deque([start])",
    "visited = set()",
    "mid = left + (right - left) // 2",
    "assert result == expected",
    "raise ValueError('invalid input')",
    # Software engineering qualities
    "Clean modular bug-free code with edge case handling",
    "Sloppy untested code with off-by-one errors",
    "Time complexity O(1) constant time",
    "Time complexity O(log n) logarithmic time",
    "Time complexity O(n) linear time",
    "Time complexity O(n log n) linearithmic time",
    "Time complexity O(n^2) quadratic time",
    "Time complexity O(2^n) exponential time",
    "An off-by-one loop boundary bug",
    "A missing base case in recursion",
    "An unhandled empty list edge case",
    "A thread-safe lock-free ring buffer",
    "A deterministic unit test verifying all invariants",
    "A subtle floating-point precision error",
    "A SQL injection vulnerability",
    "A constant-time cryptographic comparison",
]

# ── 2. Stanford-Style Plato's Key Live Swap Verification Tests ──────────────────────────
# Each test extracts Donor's hidden state at `donor_prompt` (last token) -> rotates via Plato's Key
# -> swaps into Recipient at `recipient_prompt` (at the target concept token) -> checks if output flips!
SWAP_TESTS = [
    {
        "name": "Stanford Classic: France -> Germany (Capital)",
        "donor_prompt": "The capital of France",
        "recipient_prompt": "The capital of Germany is",
        "recipient_target_substr": "Germany",
        "original_answer": " Berlin",
        "swapped_answer": " Paris",
    },
    {
        "name": "Stanford Classic: Japan -> Italy (Capital)",
        "donor_prompt": "The capital of Japan",
        "recipient_prompt": "The capital of Italy is",
        "recipient_target_substr": "Italy",
        "original_answer": " Rome",
        "swapped_answer": " Tokyo",
    },
    {
        "name": "Stanford Classic: Spain -> Egypt (Capital)",
        "donor_prompt": "The capital of Spain",
        "recipient_prompt": "The capital of Egypt is",
        "recipient_target_substr": "Egypt",
        "original_answer": " Cairo",
        "swapped_answer": " Madrid",
    },
    {
        "name": "Coding Swap: Python -> Rust (File Extension)",
        "donor_prompt": "A source file written in Python",
        "recipient_prompt": "A source file written in Rust has extension .",
        "recipient_target_substr": "Rust",
        "original_answer": "rs",
        "swapped_answer": "py",
    },
    {
        "name": "Coding Swap: Merge Sort -> Bubble Sort (Big-O)",
        "donor_prompt": "The worst-case time complexity of merge sort",
        "recipient_prompt": "The worst-case time complexity of bubble sort is O(",
        "recipient_target_substr": "bubble",
        "original_answer": "n^2",
        "swapped_answer": "n log",
    },
    {
        "name": "Systems Swap: HTTP 404 -> HTTP 200 (Status)",
        "donor_prompt": "The HTTP status code 404",
        "recipient_prompt": "The HTTP status code 200 means",
        "recipient_target_substr": "200",
        "original_answer": " OK",
        "swapped_answer": " Not",
    },
]

# ── 3. Contrastive Coding Prowess Pairs (Extract sharp rigor vector from Big Donor!) ───
# Positive = rigorous, invariant-checked, edge-case-safe engineering mindset
# Negative = sloppy, impulsive, bug-prone, edge-case-blind coding mindset
CODING_CONTRAST_PAIRS = [
    (
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = lo + (hi - lo) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid\n        else: hi = mid\n    return 0",
    ),
    (
        "def merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))\n    merged = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], e)\n        else:\n            merged.append([s, e])\n    return merged",
        "def merge_intervals(intervals):\n    merged = []\n    for i in range(len(intervals) - 1):\n        if intervals[i][1] > intervals[i+1][0]:\n            merged.append([intervals[i][0], intervals[i+1][1]])\n    return merged",
    ),
    (
        "def safe_divide(a, b):\n    if b == 0:\n        raise ZeroDivisionError('division by zero')\n    return a / b",
        "def safe_divide(a, b):\n    return a / b",
    ),
    (
        "def flatten(nested):\n    out = []\n    stack = list(reversed(nested))\n    while stack:\n        item = stack.pop()\n        if isinstance(item, list):\n            stack.extend(reversed(item))\n        else:\n            out.append(item)\n    return out",
        "def flatten(nested):\n    out = []\n    for x in nested:\n        for y in x:\n            out.append(y)\n    return out",
    ),
    (
        "def is_palindrome(s):\n    cleaned = [c.lower() for c in s if c.isalnum()]\n    return cleaned == cleaned[::-1]",
        "def is_palindrome(s):\n    return s == s.reverse()",
    ),
    (
        "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        need = target - x\n        if need in seen:\n            return [seen[need], i]\n        seen[x] = i\n    return []",
        "def two_sum(nums, target):\n    for i in range(len(nums)):\n        for j in range(len(nums)):\n            if nums[i] + nums[j] == target:\n                return [i, j]",
    ),
    (
        "def max_subarray(nums):\n    if not nums:\n        return 0\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
        "def max_subarray(nums):\n    best = cur = 0\n    for x in nums:\n        cur += x\n        if cur > best: best = cur\n    return best",
    ),
    (
        "def valid_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack",
        "def valid_brackets(s):\n    return s.count('(') == s.count(')') and s.count('[') == s.count(']')",
    ),
    (
        "def dedup_preserve_order(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
        "def dedup_preserve_order(items):\n    return list(set(items))",
    ),
    (
        "def parse_int_safe(s, default=None):\n    try:\n        return int(s.strip())\n    except (ValueError, AttributeError):\n        return default",
        "def parse_int_safe(s, default=None):\n    return int(s)",
    ),
    (
        "def lcs_length(a, b):\n    m, n = len(a), len(b)\n    dp = [0] * (n + 1)\n    for i in range(1, m + 1):\n        prev = 0\n        for j in range(1, n + 1):\n            temp = dp[j]\n            dp[j] = prev + 1 if a[i - 1] == b[j - 1] else max(dp[j], dp[j - 1])\n            prev = temp\n    return dp[n]",
        "def lcs_length(a, b):\n    count = 0\n    for c in a:\n        if c in b: count += 1\n    return count",
    ),
    (
        "def rotate_matrix_90(m):\n    if not m:\n        return []\n    return [list(row) for row in zip(*m[::-1])]",
        "def rotate_matrix_90(m):\n    for i in range(len(m)):\n        for j in range(len(m)):\n            m[i][j] = m[j][i]\n    return m",
    ),
    (
        "def topo_sort(nodes, edges):\n    from collections import deque\n    adj = {u: [] for u in nodes}\n    indeg = {u: 0 for u in nodes}\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(u for u in nodes if indeg[u] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    if len(order) != len(nodes):\n        raise ValueError('cycle detected')\n    return order",
        "def topo_sort(nodes, edges):\n    order = []\n    for u, v in edges:\n        if u not in order: order.append(u)\n        if v not in order: order.append(v)\n    return order",
    ),
    (
        "def chunk_list(items, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i:i + size] for i in range(0, len(items), size)]",
        "def chunk_list(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size - 1)]",
    ),
    (
        "def deep_merge(base, override):\n    out = dict(base)\n    for k, v in override.items():\n        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n            out[k] = deep_merge(out[k], v)\n        else:\n            out[k] = v\n    return out",
        "def deep_merge(base, override):\n    base.update(override)\n    return base",
    ),
    (
        "def longest_unique_substring(s):\n    last = {}\n    left = best = 0\n    for right, ch in enumerate(s):\n        if ch in last and last[ch] >= left:\n            left = last[ch] + 1\n        last[ch] = right\n        best = max(best, right - left + 1)\n    return best",
        "def longest_unique_substring(s):\n    seen = set()\n    for ch in s:\n        seen.add(ch)\n    return len(seen)",
    ),
    (
        "def kth_largest(nums, k):\n    import heapq\n    if k < 1 or k > len(nums):\n        raise ValueError('k out of range')\n    return heapq.nlargest(k, nums)[-1]",
        "def kth_largest(nums, k):\n    nums.sort()\n    return nums[k]",
    ),
    (
        "def run_length_encode(s):\n    if not s:\n        return ''\n    out, cur, cnt = [], s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append(f'{cur}{cnt}')\n            cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)",
        "def run_length_encode(s):\n    return ''.join(f'{c}{s.count(c)}' for c in set(s))",
    ),
    (
        "def coin_change_min(coins, amount):\n    dp = [float('inf')] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a:\n                dp[a] = min(dp[a], dp[a - c] + 1)\n    return -1 if dp[amount] == float('inf') else dp[amount]",
        "def coin_change_min(coins, amount):\n    coins.sort(reverse=True)\n    cnt = 0\n    for c in coins:\n        cnt += amount // c\n        amount %= c\n    return cnt",
    ),
    (
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist",
        "def dijkstra(graph, start):\n    dist = {start: 0}\n    for u in graph:\n        for v, w in graph[u]:\n            dist[v] = dist.get(u, 0) + w\n    return dist",
    ),
    # Instructional coding-rigor framing pairs
    (
        "Carefully verify all boundary conditions, empty inputs, negative numbers, ties, and cycles before writing the exact O(n log n) Python implementation:\n```python\n",
        "Quickly guess a rough draft without checking edge cases or complexity:\n```python\n",
    ),
    (
        "Check loop invariants, avoid off-by-one indexing bugs, handle empty and single-element inputs, and write clean tested Python:\n```python\n",
        "Just hack something short together that probably works on basic examples:\n```python\n",
    ),
    (
        "Trace the exact state transitions step by step, verify termination and integer bounds, and output only the bug-free function:\n```python\n",
        "Skip tracing edge cases and write the simplest naive approximation:\n```python\n",
    ),
    (
        "Think through tricky adversarial test cases (duplicates, all-negative arrays, cycles, disconnected nodes, zero capacity) and implement cleanly:\n```python\n",
        "Assume inputs are always nicely sorted and non-empty and skip validation:\n```python\n",
    ),
]

# ── 4. Self-Verifying Tricky Python Coding Benchmark (Real unit test execution!) ──────
CODING_EVAL_TASKS = [
    {
        "id": "lru_cache",
        "prompt": (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if missing, updates recency), and "
            "`put(self, key: int, value: int) -> None` (updates existing or inserts, evicting least-recently-used if over capacity; handle capacity <= 0 safely). "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
c = LRUCache(2)
c.put(1, 10)
c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)  # evicts 2
assert c.get(2) == -1
c.put(1, 100)  # update existing, should NOT evict 3
assert c.get(3) == 30
c.put(4, 40)  # evicts 1
assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40
c0 = LRUCache(0)
c0.put(1, 1)
assert c0.get(1) == -1
""",
    },
    {
        "id": "interval_subtract",
        "prompt": (
            "Write a Python function `subtract_intervals(base, remove)` where both arguments are lists of `[start, end]` integer intervals (possibly unsorted/overlapping). "
            "Return the sorted, merged list of non-empty `[start, end]` intervals representing `base \\ remove` (half-open `[start, end)`). "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert subtract_intervals([[0, 10]], [[2, 4], [6, 8]]) == [[0, 2], [4, 6], [8, 10]]
assert subtract_intervals([[5, 10], [0, 6]], [[3, 7]]) == [[0, 3], [7, 10]]
assert subtract_intervals([[0, 5]], [[0, 5]]) == []
assert subtract_intervals([[0, 5]], [[10, 20]]) == [[0, 5]]
assert subtract_intervals([], [[1, 2]]) == []
assert subtract_intervals([[1, 5]], [[2, 3], [2, 4], [4, 5]]) == [[1, 2]]
""",
    },
    {
        "id": "glob_match",
        "prompt": (
            "Write a Python function `glob_match(text: str, pattern: str) -> bool` supporting `*` (matches zero or more of any char) "
            "and `?` (matches exactly one char). Must run in O(len(text)*len(pattern)) time without exponential backtracking. "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert glob_match("hello", "h*o") is True
assert glob_match("hello", "h?llo") is True
assert glob_match("hello", "h?lo") is False
assert glob_match("", "***") is True
assert glob_match("", "?") is False
assert glob_match("a" * 50 + "b", "*a*a*a*a*a*a*c") is False
assert glob_match("abcdef", "a*c?e*") is True
""",
    },
    {
        "id": "topo_lex_min",
        "prompt": (
            "Write a Python function `lex_topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` for nodes `0..n-1` with directed edges `(u, v)`. "
            "Return the lexicographically smallest topological ordering, or `[]` if a cycle exists. Handle duplicate edges safely. "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert lex_topo_sort(4, [(2, 0), (2, 1), (1, 3)]) == [2, 0, 1, 3]
assert lex_topo_sort(3, [(0, 1), (1, 2), (2, 0)]) == []
assert lex_topo_sort(3, [(0, 2), (0, 2)]) == [0, 1, 2]
assert lex_topo_sort(0, []) == []
assert lex_topo_sort(4, [(3, 2), (2, 1), (1, 0)]) == [3, 2, 1, 0]
""",
    },
    {
        "id": "eval_rpn_expr",
        "prompt": (
            "Write a Python function `eval_infix(expr: str) -> int` that evaluates an integer arithmetic expression containing `+`, `-`, `*`, `/` (truncating toward zero like C/int(a/b)), parentheses `(...)`, unary minus (e.g. `-3`, `-(2+3)`), and spaces. "
            "Do NOT use Python `eval()` or `ast.literal_eval`. "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert eval_infix("3 + 2 * 2") == 7
assert eval_infix(" (1 + 2) * (3 - 5) ") == -6
assert eval_infix("-3 + 5 * -2") == -13
assert eval_infix("-(2 + 3) * 4") == -20
assert eval_infix("-7 / 2") == -3
assert eval_infix("10 - 3 - 2") == 5
""",
    },
    {
        "id": "max_subarray_circular",
        "prompt": (
            "Write a Python function `max_circular_subarray(nums: list[int]) -> int` that returns the maximum possible sum of a non-empty subarray of a circular integer array `nums` (handles all-negative arrays!). "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert max_circular_subarray([1, -2, 3, -2]) == 3
assert max_circular_subarray([5, -3, 5]) == 10
assert max_circular_subarray([-3, -2, -5]) == -2
assert max_circular_subarray([8]) == 8
assert max_circular_subarray([-2, 4, -1, 4, -2]) == 7
""",
    },
    {
        "id": "median_two_sorted",
        "prompt": (
            "Write a Python function `find_median_sorted(a: list[int], b: list[int]) -> float` returning the median of two sorted integer lists in O(log(min(m, n))) time. "
            "Handle empty lists and negative numbers. "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert find_median_sorted([1, 3], [2]) == 2.0
assert find_median_sorted([1, 2], [3, 4]) == 2.5
assert find_median_sorted([], [1]) == 1.0
assert find_median_sorted([-5, -3, -1], [-2, 0, 4]) == -1.5
assert find_median_sorted([1, 2, 3, 4, 5], []) == 3.0
""",
    },
    {
        "id": "min_window_sub",
        "prompt": (
            "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing every character of `t` (including duplicate counts), or `\"\"` if none exists. "
            "Output ONLY valid Python code inside ```python ... ```.\n```python\n"
        ),
        "test": """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "a") == "a"
assert min_window("a", "aa") == ""
assert min_window("aaabbbccc", "abc") == "abbbc"
assert min_window("cabwefgewcwaefgcf", "cae") == "cwae"
""",
    },
]
