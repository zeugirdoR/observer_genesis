"""Reads the final answer of a MATH solution as an exact fraction, or as None if it is not a plain number. Only problems whose published answer is a plain
number are used, so a proposed answer is right if and only if it reads as the same fraction. Units, dollar signs, degrees and percent signs are ignored."""
import re
from fractions import Fraction

UNIT = r"\\(?:text|mbox|mathrm|textrm|textbf|mathbf)\{[^{}]*\}(?:\^\{?\d\}?)?"
INT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
DEC = rf"(?:{INT}(?:\.\d*)?|\.\d+)"


def boxed(s):
    """The content of the last \\boxed{...}, or None."""
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0: return None
    j = i + s[i:].index("x") + 1 if s.startswith("\\fbox", i) else i + 6
    while j < len(s) and s[j] == " ": j += 1
    if j >= len(s): return None
    if s[j] != "{": return s[j]
    d, k = 1, j + 1
    while k < len(s) and d: d += {"{": 1, "}": -1}.get(s[k], 0); k += 1
    return s[j + 1:k - 1] if d == 0 else None


def number(s):
    if s is None: return None
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:|quad)|\\ |~|\\\$|\$|\s+", lambda m: " " if m[0].isspace() or m[0] in ("\\ ", "~") else "", s).strip()
    s = re.sub(r"\\[dt]frac", r"\\frac", s); s = re.sub(r"\^\s*(?:\\circ|\{\s*\\circ\s*\})|\\degree|\\?%", "", s)
    s = re.sub(rf"(?:\s*{UNIT})+\s*\.?$", "", s); s = re.sub(r"^\s*[a-zA-Z]\s*=\s*", "", s).strip().rstrip(".").strip()
    m = re.fullmatch(r"([+-]?)\s*(.*)", s, re.S); sign, s = -1 if m[1] == "-" else 1, m[2]
    num = lambda t: Fraction(t.replace(",", "").rstrip(".") if not t.startswith(".") else "0" + t)
    if re.fullmatch(DEC, s): return sign * num(s)
    m = re.fullmatch(rf"({INT})?\s*\\frac\s*(?:\{{\s*([+-]?)\s*({DEC})\s*\}}|()(\d))\s*(?:\{{\s*([+-]?)\s*({DEC})\s*\}}|()(\d))", s) or None
    if m:
        a, b = num(m[3] or m[5]), num(m[7] or m[9]); q = -1 if (m[2] == "-") != (m[6] == "-") else 1
        if b == 0 or (m[1] and (q < 0 or a >= b)): return None
        return sign * (q * a / b + (num(m[1]) if m[1] else 0))
    m = re.fullmatch(rf"({DEC})\s*/\s*({DEC})", s)
    return sign * num(m[1]) / num(m[2]) if m and num(m[2]) else None


def answer(text): return number(boxed(text))


if __name__ == "__main__":
    T = {"5": 5, "-3": -3, "1,000": 1000, "1,\\!000": 1000, "12,\\!345,\\!678": 12345678, "\\frac{3}{4}": Fraction(3, 4), "-\\dfrac{3}{4}": Fraction(-3, 4), "\\frac12": Fraction(1, 2), "\\frac{1}2": Fraction(1, 2), "\\frac1{12}": Fraction(1, 12), "\\frac{-5}{6}": Fraction(-5, 6), "3\\frac{1}{2}": Fraction(7, 2), "3 \\frac12": Fraction(7, 2),
         "0.75": Fraction(3, 4), ".5": Fraction(1, 2), "7.": 7, "5/8": Fraction(5, 8), "\\$18.90": Fraction(189, 10), "45^\\circ": 45, "45^{\\circ}": 45, "25\\%": 25, "12\\text{ cm}^2": 12, "12 \\mbox{ inches}": 12, "x = 7": 7, "\\left(-2\\right)": None, "1,2": None, "10,20": None, "1011_2": None, "\\sqrt{2}": None, "6:30": None, "2\\pi": None, "3 \\text{ or } 4": None,
         "\\text{Evelyn}": None, "\\frac{\\sqrt{3}}{2}": None, "2^{10}": None, "": None, "\\frac{3}{0}": None, "5\\text{ hours}": 5, "+4": 4, "- 4": -4, "3\\times 4": None, "11\\,111": 11111, "\\text{(A)}": None}
    bad = {k: (number(k), v) for k, v in T.items() if number(k) != v}; assert not bad, bad
    assert answer("so \\boxed{1} then $\\boxed{\\frac{1}{2}}$.") == Fraction(1, 2) and answer("no box 5") is None and answer("\\boxed 7") == 7 and answer("\\fbox{9}") == 9 and answer("\\boxed{3") is None; print(len(T) + 5, "readings as wanted")
