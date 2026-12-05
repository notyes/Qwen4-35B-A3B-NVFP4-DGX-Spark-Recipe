#!/usr/bin/env python3
"""Graded quality eval, 4 concurrent, greedy. Usage: QWEN_URL=http://127.0.0.1:8000 QWEN_MODEL=qwen4-35b-a3b-nvfp4 quality_eval.py out.json
Sets (fixed seeds, identical for every model): arith (300, thinking off), arith_think (60, thinking on),
code (24 tasks x 2, executed against tests), tool (60), needle (20 x ~16K tokens)."""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = os.environ.get("QWEN_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("QWEN_MODEL", "qwen4-35b-a3b-nvfp4")

def call(messages, max_tokens, thinking=False, **extra):
    body = dict(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=0,
                chat_template_kwargs=dict(enable_thinking=thinking), **extra)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1200) as r:
                m = json.load(r)["choices"][0]["message"]
            return m.get("content") or "", [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]
        except Exception as e:
            err = str(e); time.sleep(2)
    return "ERROR " + err, []

rng = random.Random(2026)
items = []  # (set, id, messages, max_tokens, thinking, extra, checker)
def num_check(ans):
    return lambda t, tools: re.sub(r"[,\s]", "", t.strip().rstrip(".")).endswith(str(ans)) and re.findall(r"-?\d+", t.replace(",", ""))[-1:] == [str(ans)]
for i in range(300):
    k = i % 3
    if k == 0: a, b = rng.randint(100, 999), rng.randint(100, 999); q, ans = f"{a} * {b}", a * b
    elif k == 1: a, b, c = rng.randint(1000, 9999), rng.randint(10, 99), rng.randint(100, 999); q, ans = f"{a} * {b} - {c}", a * b - c
    else: a, b, c = rng.randint(10000, 99999), rng.randint(1000, 9999), rng.randint(2, 9); q, ans = f"{a} - {b} * {c}", a - b * c
    items.append(("arith", i, [dict(role="user", content=f"Compute {q}. Reply with only the number.")], 24, False, {}, num_check(ans)))
for i in range(60):
    a, b, c, d = rng.randint(100, 999), rng.randint(100, 999), rng.randint(1000, 9999), rng.randint(11, 99)
    ans = a * b - c * d
    items.append(("arith_think", i, [dict(role="user", content=f"Compute {a} * {b} - {c} * {d}. Put only the final number on the last line.")], 4096, True, {}, num_check(ans)))

CODE = [
 ("first_duplicate(values)", "the first value that appears a second time, or None", [("[]", None), ("[1,2,3]", None), ("[3,1,3,1]", 3), ("[2,5,5,2]", 5)]),
 ("is_palindrome(s)", "True if s reads the same forwards and backwards ignoring case and non-alphanumerics", [("'A man, a plan, a canal: Panama'", True), ("'race a car'", False), ("''", True)]),
 ("fizzbuzz(n)", "a list of strings for 1..n with Fizz/Buzz/FizzBuzz rules", [("5", ["1","2","Fizz","4","Buzz"]), ("15", ["1","2","Fizz","4","Buzz","Fizz","7","8","Fizz","Buzz","11","Fizz","13","14","FizzBuzz"])]),
 ("flatten(lst)", "a flat list from arbitrarily nested lists", [("[1,[2,[3,[4]]],5]", [1,2,3,4,5]), ("[]", [])]),
 ("roman_to_int(s)", "the integer value of a Roman numeral", [("'MCMXCIV'", 1994), ("'IV'", 4), ("'LVIII'", 58)]),
 ("int_to_roman(n)", "the Roman numeral string for 1<=n<=3999", [("1994", "MCMXCIV"), ("3999", "MMMCMXCIX"), ("4", "IV")]),
 ("two_sum(nums, target)", "a tuple (i, j), i<j, of indices whose values sum to target, or None", [("[2,7,11,15], 9", (0, 1)), ("[3,2,4], 6", (1, 2)), ("[1,2], 7", None)]),
 ("merge_intervals(iv)", "a sorted list of merged [start,end] intervals", [("[[1,3],[2,6],[8,10],[15,18]]", [[1,6],[8,10],[15,18]]), ("[[1,4],[4,5]]", [[1,5]])]),
 ("count_vowels(s)", "the number of vowels (aeiou, case-insensitive) in s", [("'Hello World'", 3), ("'xyz'", 0)]),
 ("gcd(a, b)", "the greatest common divisor of two non-negative ints", [("48, 18", 6), ("7, 0", 7), ("0, 0", 0)]),
 ("is_prime(n)", "True if n is prime", [("1", False), ("2", True), ("97", True), ("91", False)]),
 ("rle(s)", "run-length encoding like 'aaab' -> 'a3b1'", [("'aaab'", "a3b1"), ("''", ""), ("'abc'", "a1b1c1")]),
 ("transpose(m)", "the transpose of a rectangular list-of-lists matrix", [("[[1,2,3],[4,5,6]]", [[1,4],[2,5],[3,6]]), ("[]", [])]),
 ("word_freq(text)", "a dict of lowercase word -> count, words split on whitespace with .,!? stripped", [("'Hi hi. There!'", {"hi": 2, "there": 1})]),
 ("binary_search(arr, x)", "the index of x in sorted arr, or -1", [("[1,3,5,7,9], 7", 3), ("[1,3,5], 4", -1), ("[], 1", -1)]),
 ("chunk(lst, n)", "lst split into consecutive chunks of size n (last may be shorter)", [("[1,2,3,4,5], 2", [[1,2],[3,4],[5]]), ("[], 3", [])]),
 ("valid_parens(s)", "True if every (),[],{} bracket is properly matched", [("'([]{})'", True), ("'(]'", False), ("'(('", False)]),
 ("second_largest(nums)", "the second largest distinct value, or None", [("[3,1,4,4,2]", 3), ("[5,5]", None), ("[1]", None)]),
 ("caesar(s, k)", "s with letters shifted by k (wrapping, case preserved, others unchanged)", [("'Abc-z', 1", "Bcd-a"), ("'Hello', 26", "Hello")]),
 ("digits_sum(n)", "the sum of decimal digits of abs(n)", [("1234", 10), ("-56", 11), ("0", 0)]),
 ("anagrams(a, b)", "True if a and b are anagrams ignoring spaces and case", [("'Dormitory', 'Dirty room'", True), ("'abc', 'abd'", False)]),
 ("max_subarray(nums)", "the maximum sum of a non-empty contiguous subarray", [("[-2,1,-3,4,-1,2,1,-5,4]", 6), ("[-3,-1]", -1)]),
 ("unique_sorted(lst)", "sorted list of unique values", [("[3,1,3,2]", [1,2,3]), ("[]", [])]),
 ("lcs_len(a, b)", "the length of the longest common subsequence of two strings", [("'abcde', 'ace'", 3), ("'abc', 'def'", 0)]),
]
def code_check(sig, tests):
    name = sig.split("(")[0]
    def chk(t, tools):
        m = re.search(r"```(?:python)?\n(.*?)```", t, re.S); src = m.group(1) if m else t
        try:
            ns = {}; exec(src, ns); f = ns[name]
            return all(f(*eval(f"({a},)")) == exp for a, exp in tests)
        except Exception:
            return False
    return chk
for rep in range(2):
    for i, (sig, desc, tests) in enumerate(CODE):
        items.append(("code", f"{i}.{rep}", [dict(role="user", content=f"Write a Python function {sig} that returns {desc}. Return only the code in one ```python block.")],
                      512 + rep, False, {}, code_check(sig, tests)))

TOOLS = [dict(type="function", function=dict(name="get_weather", description="Current weather for a city", parameters=dict(type="object", properties=dict(
            city=dict(type="string"), unit=dict(type="string", enum=["celsius", "fahrenheit"])), required=["city", "unit"]))),
         dict(type="function", function=dict(name="convert_currency", description="Convert an amount between currencies", parameters=dict(type="object", properties=dict(
            amount=dict(type="number"), src=dict(type="string", description="ISO code"), dst=dict(type="string", description="ISO code")), required=["amount", "src", "dst"])))]
cities = ["Paris", "Tokyo", "Cardiff", "Lagos", "Lima", "Oslo", "Hanoi", "Denver", "Cairo", "Perth"]
for i in range(60):
    if i % 2 == 0:
        c, u = rng.choice(cities), rng.choice(["celsius", "fahrenheit"])
        def chk(t, tools, c=c, u=u):
            return len(tools) == 1 and tools[0][0] == "get_weather" and (lambda a: c.lower() in a.get("city", "").lower() and a.get("unit") == u)(json.loads(tools[0][1]))
        items.append(("tool", i, [dict(role="user", content=f"What's the weather like in {c} right now, in {u}?")], 160, False, dict(tools=TOOLS), chk))
    else:
        amt, s, d = rng.randint(5, 5000), *rng.sample(["USD", "EUR", "GBP", "JPY", "INR", "CAD"], 2)
        def chk(t, tools, amt=amt, s=s, d=d):
            return len(tools) == 1 and tools[0][0] == "convert_currency" and (lambda a: float(a.get("amount", -1)) == amt and a.get("src", "").upper() == s and a.get("dst", "").upper() == d)(json.loads(tools[0][1]))
        items.append(("tool", i, [dict(role="user", content=f"Convert {amt} {s} to {d} please.")], 160, False, dict(tools=TOOLS), chk))
for i in range(20):
    r = random.Random(100 + i)
    lines = [f"Log {j}: sensor {r.randint(1, 99)} reported {r.choice(['nominal', 'drift', 'spike'])} at {r.randint(0, 23):02d}:{r.randint(0, 59):02d}." for j in range(1300)]
    code = f"{r.choice('ABCDEFGH')}{r.randint(100, 999)}-{r.choice('XYZW')}{r.randint(10, 99)}"
    lines.insert(r.randint(50, 1250), f"The vault override code is {code}.")
    items.append(("needle", i, [dict(role="user", content="\n".join(lines) + "\n\nWhat is the vault override code? Reply with the code only.")], 24, False, {},
                  lambda t, tools, code=code: t.strip().strip(".`") == code))

def run(it):
    st, iid, msgs, mt, th, ex, chk = it
    t, tools = call(msgs, mt, th, **ex)
    ok = False
    try: ok = bool(chk(t, tools))
    except Exception: pass
    return dict(set=st, id=str(iid), ok=ok, text=t[-300:], tools=tools)
t0 = time.time()
with ThreadPoolExecutor(4) as pool:
    res = list(pool.map(run, items))
json.dump(res, open(sys.argv[1], "w"), indent=0)
summary = {}
for r in res: summary.setdefault(r["set"], [0, 0]); summary[r["set"]][0] += r["ok"]; summary[r["set"]][1] += 1
print(json.dumps({k: f"{a}/{b}" for k, (a, b) in summary.items()}), "total", sum(r["ok"] for r in res), "/", len(res), f"{time.time() - t0:.0f}s", flush=True)
