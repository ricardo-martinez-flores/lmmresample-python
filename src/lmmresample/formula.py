"""Parsing of mixed-model formulas in lme4 syntax.

``"y ~ condition * time + (1 + condition | participant) + (1 | item)"`` is
split into a fixed-effects formula (``"y ~ condition * time"``) and a list of
random-effects terms, each with the expression of its design matrix and its
grouping factor. ``(x | g1/g2)`` expands to ``(x | g1) + (x | g1:g2)`` and
``(x || g)`` to uncorrelated terms, as in lme4.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RandomTerm:
    expr: str  # right-hand side of the design matrix, e.g. "1 + condition"
    group: str  # grouping factor, e.g. "participant" or "participant:block"

    @property
    def label(self) -> str:
        return f"({self.expr} | {self.group})"


@dataclass(frozen=True)
class ParsedFormula:
    response: str
    fixed: str  # right-hand side of the fixed effects
    random: tuple[RandomTerm, ...]

    @property
    def fixed_formula(self) -> str:
        return f"{self.response} ~ {self.fixed}"


def _split_top(s: str, sep: str) -> list[str]:
    """Split ``s`` at ``sep`` characters that are outside parentheses."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced parentheses in {s!r}")
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in {s!r}")
    out.append("".join(cur))
    return [x.strip() for x in out]


def _is_bar_term(term: str) -> bool:
    t = term.strip()
    return t.startswith("(") and t.endswith(")") and "|" in t and _split_top(
        t[1:-1], "|"
    ) != [t[1:-1].strip()]


def _expand_group(group: str) -> list[str]:
    """``a/b/c`` -> ``a``, ``a:b``, ``a:b:c``."""
    parts = [p.strip() for p in group.split("/")]
    return [":".join(parts[: i + 1]) for i in range(len(parts))]


def _uncorrelated(expr: str) -> list[str]:
    """Terms of ``expr`` for ``||``: one random term per column-generating term."""
    terms = [t for t in _split_top(expr, "+") if t]
    has_zero = any(t in ("0", "-1") for t in terms)
    terms = [t for t in terms if t not in ("0", "-1", "1")]
    out = [] if has_zero else ["1"]
    out += [f"0 + {t}" for t in terms]
    return out


def parse_formula(formula: str) -> ParsedFormula:
    if "~" not in formula:
        raise ValueError("The formula needs a response: 'y ~ ...'.")
    lhs, rhs = formula.split("~", 1)
    response = lhs.strip()
    if not response:
        raise ValueError("The formula needs a response: 'y ~ ...'.")
    fixed_terms: list[str] = []
    random: list[RandomTerm] = []
    for term in _split_top(rhs, "+"):
        if not term:
            continue
        if _is_bar_term(term):
            inner = term.strip()[1:-1]
            double = "||" in inner
            expr, group = (x.strip() for x in inner.split("||" if double else "|", 1))
            exprs = _uncorrelated(expr) if double else [expr]
            for g in _expand_group(group):
                for e in exprs:
                    random.append(RandomTerm(expr=e, group=g))
        else:
            fixed_terms.append(term)
    if not random:
        raise ValueError(
            "No random-effects term found; use e.g. '(1 | participant)'."
        )
    fixed = " + ".join(fixed_terms) if fixed_terms else "1"
    return ParsedFormula(response=response, fixed=fixed, random=tuple(random))
