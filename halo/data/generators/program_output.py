"""Program-output prediction: a random short Python function over lists, strings and integers, called on a random
input, and the value the call returns. A reply ends in ``ANSWER: <literal>`` and is graded against that executed value.
An item's difficulty is the number of lines its call executes."""

from __future__ import annotations

import ast
import random
import re
import string
import sys
from dataclasses import dataclass

ANSWER_PREFIX = "ANSWER:"
PROMPT_TEMPLATE = (
    "What does this call return? Trace the code exactly.\n\n```python\n{code}\n{call}\n```\n\n"
    f"End your reply with one line of the form\n{ANSWER_PREFIX} <the return value as a Python literal>"
)
# A longer answer tests copying more than tracing.
MAX_ANSWER_CHARS = 80
# Programs drawn for one task before the band is given up; a call that executes 400 to 800 lines takes about 30,000.
MAX_DRAWS = 2_000_000
_PROGRAM_FILENAME = "<program>"
_ANSWER_LINE = re.compile(rf"^\W*{ANSWER_PREFIX}(.+)$", re.IGNORECASE | re.MULTILINE)
_SIGNATURES = (("nums",), ("s",), ("nums", "s"), ("nums", "n"), ("s", "n"))
_VOWELS = "'aeiou'"
_UNPARSED = object()


@dataclass(frozen=True)
class ProgramTask:
    code: str
    call: str
    answer: str
    executed_lines: int

    @property
    def prompt(self) -> str:
        return PROMPT_TEMPLATE.format(code=self.code, call=self.call)


class ExecutionLimitExceeded(Exception):
    pass


class _ProgramBuilder:
    """Statements over typed variables; every statement keeps the program valid for any input of the right types."""

    def __init__(self, rng: random.Random, params: tuple[str, ...]):
        self.rng = rng
        self.lines: list[str] = []
        self.types = {"nums": "list", "s": "str", "n": "int"}
        self.vars = {name: self.types[name] for name in params}
        self.written: list[str] = []

    def add_local(self) -> None:
        kind = self.rng.choice(["int", "int", "list", "str", "dict"])
        name, init = {
            "int": (self.rng.choice(["total", "count", "acc"]), str(self.rng.randint(0, 3))),
            "list": ("out", "[]"),
            "str": ("res", "''"),
            "dict": ("seen", "{}"),
        }[kind]
        if name not in self.vars:
            self.vars[name] = kind
            self.lines.append(f"    {name} = {init}")

    def _names(self, kind: str, exclude: tuple[str, ...] = ()) -> list[str]:
        return [name for name, var_kind in self.vars.items() if var_kind == kind and name not in exclude]

    def _int(self, extra: tuple[str, ...], target: str) -> str:
        """An integer expression not built on ``target``; a loop's own variable is the usual pick inside its body."""
        r = self.rng
        if extra and r.random() < 0.7:
            return r.choice(extra)
        options = [str(r.randint(2, 9))] + list(extra) + self._names("int", (target,))
        options += [f"len({name})" for name in self._names("list", (target,)) + self._names("str", (target,))]
        return r.choice(options)

    def _cond(self, item: str | None, item_kind: str | None) -> str:
        r = self.rng
        if item_kind == "int":
            return r.choice([f"{item} % {r.randint(2, 4)} == {r.randint(0, 1)}", f"{item} > {r.randint(0, 9)}"])
        if item_kind == "chr":
            return r.choice([f"{item} in {_VOWELS}", f"{item} < '{r.choice('cfjm')}'", f"{item}.isupper()"])
        options = [f"{name} % {r.randint(2, 5)} == 0" for name in self._names("int")]
        options += [f"len({name}) > {r.randint(1, 5)}" for name in self._names("list") + self._names("str")]
        return r.choice(options or ["True"])

    def _simple(self, item: str | None, item_kind: str | None, frozen: tuple[str, ...]) -> list[str]:
        """One statement; ``item`` is a loop variable it may read, ``frozen`` names it must not change."""
        r = self.rng
        extra = (item,) if item_kind == "int" else ((f"ord({item}) % 7",) if item_kind == "chr" else ())
        kinds = [kind for kind in ("int", "list", "str", "dict") if self._names(kind, frozen)]
        kind = r.choice(kinds)
        target = r.choice(self._names(kind, frozen))
        self.written.append(target)
        value = self._int(extra, target)
        if kind == "int":
            return [
                r.choice(
                    [
                        f"{target} += {value}",
                        f"{target} -= {value}",
                        f"{target} = {target} * {r.randint(2, 3)} % {r.randint(7, 20)}",
                        f"{target} = max({target}, {value})",
                        f"{target} = abs({target} - {value})",
                        f"{target} //= {r.randint(2, 3)}",
                    ]
                )
            ]
        if kind == "list":
            k = r.randint(1, 3)
            return r.choice(
                [
                    [f"{target}.append({value})"],
                    [f"{target}.insert(0, {value})"],
                    [f"if {target}:", f"    {target}.pop()"],
                    [f"{target}.reverse()"],
                    [f"{target}.sort()"],
                    [f"{target} = {target}[{k}:] + {target}[:{k}]"],
                    [f"{target} = [v {r.choice('+-*')} {k + 1} for v in {target}]"],
                    [f"{target} = [v for v in {target} if v % {k + 1} != 0]"],
                    [f"{target} = {target}[::2]"],
                ]
            )
        if kind == "str":
            a, b = r.sample(string.ascii_lowercase[:10], 2)
            char = item if item_kind == "chr" else f"chr(97 + {value} % 26)"
            return r.choice(
                [
                    [f"{target} = {target}.replace('{a}', '{b}')"],
                    [f"{target} = {target}[::-1]"],
                    [f"{target} = {target}.swapcase()"],
                    [f"{target} = {target}[{r.randint(1, 3)}:] + {target}[:{r.randint(1, 3)}]"],
                    [f"{target} += {char}"],
                    [f"{target} = ''.join(sorted({target}))"],
                ]
            )
        key = item if item_kind in ("chr", "int") else f"{value} % 3"
        return [f"{target}[{key}] = {target}.get({key}, 0) + 1"]

    def _branch(self, item: str | None, item_kind: str | None, frozen: tuple[str, ...], indent: str) -> None:
        if self.rng.random() < 0.4:
            self.lines.append(f"{indent}if {self._cond(item, item_kind)}:")
            self.lines += [f"{indent}    {line}" for line in self._simple(item, item_kind, frozen)]
            if self.rng.random() < 0.5:
                self.lines.append(f"{indent}else:")
                self.lines += [f"{indent}    {line}" for line in self._simple(item, item_kind, frozen)]
        else:
            self.lines += [f"{indent}{line}" for line in self._simple(item, item_kind, frozen)]

    def add_statement(self) -> None:
        r = self.rng
        roll = r.random()
        lists, strings, ints = self._names("list"), self._names("str"), self._names("int")
        if roll < 0.25 and lists:
            iterated = r.choice(lists)
            self.lines.append(f"    for x in {iterated}:")
            body_kind, item, frozen = "int", "x", (iterated,)
        elif roll < 0.45 and strings:
            iterated = r.choice(strings)
            self.lines.append(f"    for ch in {iterated}:")
            body_kind, item, frozen = "chr", "ch", (iterated,)
        elif roll < 0.55:
            self.lines.append(f"    for i in range({r.randint(2, 5)}):")
            body_kind, item, frozen = "int", "i", ()
        elif roll < 0.62 and ints:
            counter = r.choice(ints)
            self.lines.append(f"    while {counter} > {r.randint(1, 5)}:")
            self.lines.append(f"        {counter} //= 2")
            self.written.append(counter)
            body_kind, item, frozen = None, None, (counter,)
        else:
            self._branch(None, None, (), "    ")
            return
        for _ in range(r.randint(1, 2)):
            if len(self._names("int", frozen) + self._names("list", frozen) + self._names("str", frozen)) == 0:
                break
            self._branch(item, body_kind, frozen, "        ")

    @property
    def params(self) -> tuple[str, ...]:
        return tuple(name for name in self.types if name in self.vars)

    def finish(self) -> str:
        candidates = list(dict.fromkeys(reversed(self.written)))[: self.rng.choice([1, 1, 2])]
        returned = [f"sorted({name}.items())" if self.vars[name] == "dict" else name for name in candidates]
        result = returned[0] if len(returned) == 1 else f"({', '.join(returned)})"
        body = "\n".join(self.lines)
        return f"def f({', '.join(self.params)}):\n{body}\n    return {result}"


def _random_input(rng: random.Random, name: str):
    if name == "nums":
        return [rng.randint(-5, 20) for _ in range(rng.randint(3, 7))]
    if name == "s":
        letters = string.ascii_lowercase[:10] + "AB"
        return "".join(rng.choice(letters) for _ in range(rng.randint(4, 10)))
    return rng.randint(2, 40)


def execute_call(code: str, call: str, line_limit: int):
    """The value ``call`` returns once ``code`` is defined, and the lines the call executed. Raises
    :class:`ExecutionLimitExceeded` past ``line_limit`` lines; the code is the generator's own, so it runs in process."""
    namespace: dict = {}
    exec(compile(code, _PROGRAM_FILENAME, "exec"), namespace)
    executed = 0

    def tracer(frame, event, arg):
        nonlocal executed
        if frame.f_code.co_filename != _PROGRAM_FILENAME:
            return None
        if event == "line":
            executed += 1
            if executed > line_limit:
                raise ExecutionLimitExceeded
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        value = eval(compile(call, _PROGRAM_FILENAME, "eval"), namespace)
    finally:
        sys.settrace(previous)
    return value, executed


def generate_program_task(rng: random.Random, min_lines: int, max_lines: int) -> ProgramTask:
    """A task whose call executes ``min_lines`` to ``max_lines`` lines, returns a non-empty value whose repr fits
    :data:`MAX_ANSWER_CHARS` and reads back as the same literal, and differs from every argument. Raises when
    :data:`MAX_DRAWS` programs hold none."""
    for _ in range(MAX_DRAWS):
        params = rng.choice(_SIGNATURES)
        builder = _ProgramBuilder(rng, params)
        for _ in range(rng.randint(1, 2)):
            builder.add_local()
        for _ in range(rng.randint(3, 7)):
            builder.add_statement()
        if not builder.written:
            continue
        code = builder.finish()
        arguments = [repr(_random_input(rng, name)) for name in builder.params]
        call = f"f({', '.join(arguments)})"
        try:
            value, executed = execute_call(code, call, max_lines)
        except (SyntaxError, TypeError, ExecutionLimitExceeded):  # a loop drawn no body, mixed types, too many lines
            continue
        answer = repr(value)
        if executed < min_lines or len(answer) > MAX_ANSWER_CHARS or answer in arguments:
            continue
        if value in ([], "", (), {}) or _literal(answer) != value:
            continue
        return ProgramTask(code=code, call=call, answer=answer, executed_lines=executed)
    raise ValueError(f"no call executing {min_lines} to {max_lines} lines in {MAX_DRAWS} programs; widen the band")


def _literal(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return _UNPARSED


def extract_answer(reply: str) -> str | None:
    """The literal on the reply's last ``ANSWER:`` line, without the backticks or bold around it."""
    matches = _ANSWER_LINE.findall(reply or "")
    if not matches:
        return None
    return matches[-1].strip(" `*\t")


def is_correct(reply: str, answer: str) -> bool:
    """The reply's answer parses as a Python literal equal to ``answer``'s and of its type; inside a container Python's
    own equality decides, so ``[1.0]`` equals ``[1]``. Raises on an ``answer`` that is no literal."""
    expected = _literal(answer)
    if expected is _UNPARSED:
        raise ValueError(f"the expected answer {answer!r} is not a Python literal, so no reply could match it")
    predicted = extract_answer(reply)
    if predicted is None:
        return False
    value = _literal(predicted)
    return type(value) is type(expected) and value == expected
