"""Pass A of the dual backend: scimba_jax calls JAX through the scimba layer.

Usage: python pass_a_codemod.py <files or directories>...

Prefix substitutions only (the layer mirrors the JAX namespace):
    jnp.X                      -> scimba.xp.X
    jax.X                      -> scimba.X
    lax.X (from jax import lax) -> scimba.lax.X
    jax_fft.X (from jax.scipy import fft as jax_fft) -> scimba.scipy.fft.X
    ravel_pytree               -> scimba.ravel
    SymbolicZero               -> scimba.custom_derivatives.SymbolicZero
    isinstance(v, jax.core.Tracer) -> scimba.is_tracing(v)
    expr.at[...]               -> scimba.at(expr)[...]
Kept on JAX (an `import jax` stays): jax.config, jax._src, other jax.core uses.
"""

import pathlib
import re
import subprocess
import sys

KEEP_JAX = re.compile(r"\bjax\.(config|_src|core)\b")


def receiver_start(src: str, dot: int) -> int:
    """Start of the expression ending just before ``src[dot]`` (a ``.``)."""
    i = dot - 1
    while i >= 0:
        c = src[i]
        if c in ")]":
            depth = 0
            while i >= 0:
                if src[i] in ")]":
                    depth += 1
                elif src[i] in "([":
                    depth -= 1
                    if depth == 0:
                        break
                i -= 1
            i -= 1
            continue
        if c.isalnum() or c in "_.":
            i -= 1
            continue
        break
    return i + 1


def rewrite_at(src: str) -> str:
    # left to right, searching again after each rewrite: in a chain
    # ``r.at[a].add(x).at[b].add(y)`` the second receiver contains the first
    pos = 0
    while (m := re.compile(r"\.at\[").search(src, pos)) is not None:
        dot = m.start()
        start = receiver_start(src, dot)
        if start == dot:
            pos = dot + 4
            continue
        src = src[:start] + "scimba.at(" + src[start:dot] + ")" + src[dot + 3 :]
        pos = dot + len("scimba.at()")
    return src


def rewrite(src: str) -> str:
    lines = src.split("\n")
    had_lax = any(re.match(r"\s*from jax import lax\s*$", line) for line in lines)
    had_fft = any(re.match(r"\s*from jax\.scipy import fft as jax_fft\s*$", line) for line in lines)
    out = []
    for line in lines:
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        if stripped in ("import jax.numpy as jnp", "import jax"):
            out.append(indent + "import scimba")
            continue
        if stripped in (
            "from jax import lax",
            "from jax.flatten_util import ravel_pytree",
            "from jax.scipy import fft as jax_fft",
            "from jax.custom_derivatives import SymbolicZero",
        ):
            out.append(indent + "import scimba")
            continue
        out.append(line)
    src = "\n".join(out)

    src = re.sub(r"isinstance\(([^,()]+), jax\.core\.Tracer\)", r"scimba.is_tracing(\1)", src)
    src = re.sub(r"\bjax\.numpy\.", "scimba.xp.", src)
    src = re.sub(r"\bjnp\b", "scimba.xp", src)
    src = re.sub(r"\bjax\.(?!config\b|_src\b|core\b)(?=[A-Za-z_])", "scimba.", src)
    if had_lax:
        src = re.sub(r"(?<![\w.])lax\.", "scimba.lax.", src)
    if had_fft:
        src = re.sub(r"(?<![\w.])jax_fft\.", "scimba.scipy.fft.", src)
    src = re.sub(r"(?<![\w.])ravel_pytree\b", "scimba.ravel", src)
    src = re.sub(r"(?<![\w.])SymbolicZero\b", "scimba.custom_derivatives.SymbolicZero", src)
    src = rewrite_at(src)

    # one `import scimba` per scope, and `import jax` back where JAX is kept
    lines, seen, result = src.split("\n"), set(), []
    for line in lines:
        if line.strip() == "import scimba":
            indent = line[: len(line) - len(line.lstrip())]
            if indent in seen:
                continue
            seen.add(indent)
        result.append(line)
    src = "\n".join(result)
    if KEEP_JAX.search(src) and not re.search(r"^import jax$", src, re.M):
        src = src.replace("\nimport scimba\n", "\nimport jax\nimport scimba\n", 1)
    return src


def main(paths: list[str]) -> None:
    # files tracked by git only: local, ignored scripts are never touched
    listed = subprocess.run(
        ["git", "ls-files", "--", *paths], capture_output=True, text=True, check=True
    ).stdout.split()
    files = [pathlib.Path(f) for f in listed if f.endswith(".py")]
    changed = 0
    for f in files:
        src = f.read_text()
        new = rewrite(src)
        if new != src:
            f.write_text(new)
            changed += 1
    print(f"{changed} files rewritten out of {len(files)}")


if __name__ == "__main__":
    main(sys.argv[1:])
