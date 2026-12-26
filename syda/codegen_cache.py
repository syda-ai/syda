"""Content-addressed cache for code-gen artifacts stored as plain Python files.

Cache key = SHA-256 of (schema source bytes + user prompt).
- File-backed schemas:  hashes the raw file bytes  → stable across environments
- Dict / DB-inferred:   hashes JSON-serialised dict → invalidates on any column change

Each artifact is a readable, editable .py file:
  {table_name}_{hash}.py

Users can edit the generated functions freely — syda will pick up the
changes on the next run. Columns with no generate_* function in the file
are treated as semantic and generated via LLM at runtime.
"""

import ast
import glob
import re
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Union


def compute_schema_hash(schema_source: Union[str, dict, type], user_prompt: str = "") -> str:
    """Return a 16-char hex hash that identifies this schema + prompt combination.

    For file paths the file content is hashed, so the same schema file used in
    dev/staging/prod all produce the same hash regardless of table name.
    """
    if isinstance(schema_source, str) and os.path.exists(schema_source):
        with open(schema_source, "rb") as f:
            content = f.read()
    elif isinstance(schema_source, dict):
        content = json.dumps(schema_source, sort_keys=True, default=str).encode()
    else:
        content = repr(schema_source).encode()

    return hashlib.sha256(content + user_prompt.encode()).hexdigest()[:16]


class CodegenCache:
    """Read/write code-gen artifacts as plain Python files.

    Files are named ``{table_name}_{hash}.py`` and contain only function
    definitions and a header comment — no machine-only metadata blocks.
    On schema change the stale file is replaced (one file per table).
    """

    def __init__(self, cache_dir: str = ".syda_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _filename(self, schema_hash: str, hint_table_name: str = "") -> str:
        prefix = f"{hint_table_name}_" if hint_table_name else ""
        return f"{prefix}{schema_hash}.py"

    def load(self, schema_hash: str, execute: bool = True) -> Optional[Dict]:
        """Return ``{"simple": {col: callable}, "simple_source": {col: str}, "module_source": str}`` or None.

        Globs for ``*{hash}.py`` so it works regardless of the table-name prefix.
        Columns not present in ``simple`` are treated as semantic by the caller.
        With ``execute=False`` the file is only parsed, never run: ``simple`` is
        empty and the caller runs ``module_source`` itself (e.g. in the sandbox).
        """
        matches = glob.glob(os.path.join(self.cache_dir, f"*{schema_hash}.py"))
        if not matches:
            return None
        try:
            source = open(matches[0]).read()
            simple_fns: Dict[str, Callable] = {}
            if execute:
                ns: Dict = {}
                exec(source, ns)  # noqa: S102

                # Collect generate_* callables
                simple_fns = {
                    name[len("generate_"):]: fn
                    for name, fn in ns.items()
                    if name.startswith("generate_") and callable(fn)
                }
                for fn in simple_fns.values():
                    try:
                        fn._syda_codegen = True
                    except AttributeError:
                        pass

            # Extract per-function source via AST for ColumnReport / HTML report
            simple_source: Dict[str, str] = {}
            try:
                tree = ast.parse(source)
                src_lines = source.splitlines(keepends=True)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.FunctionDef)
                        and node.name.startswith("generate_")
                        and hasattr(node, "end_lineno")
                    ):
                        col = node.name[len("generate_"):]
                        simple_source[col] = "".join(
                            src_lines[node.lineno - 1: node.end_lineno]
                        ).rstrip()
            except Exception:
                pass

            return {"simple": simple_fns, "simple_source": simple_source, "module_source": source}
        except Exception as e:
            print(f"[syda] Warning: codegen cache load failed ({e}), treating as cache miss")
            return None

    def save(
        self,
        schema_hash: str,
        simple: Dict[str, str],  # col_name → Python source string from LLM
        semantic: List[str],     # retained only so callers don't need to change sig
        model: str,
        hint_table_name: str = "",
    ) -> None:
        """Write a .py artifact, replacing any previous version for this table."""
        # Remove stale files for the same table: exactly "<table>_<hex hash>.py", so
        # saving "order" never removes "order_item_<hash>.py".
        if hint_table_name:
            own = re.compile(re.escape(hint_table_name) + r"_[0-9a-f]+\.py")
            for stale in glob.glob(
                os.path.join(glob.escape(self.cache_dir), f"{glob.escape(hint_table_name)}_*.py")
            ):
                if not own.fullmatch(os.path.basename(stale)):
                    continue
                try:
                    os.remove(stale)
                except OSError:
                    pass

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S UTC")
        header = (
            f"# Generated by syda  |  model: {model}  |  {ts}\n"
            "# Edit freely — syda will use your changes on the next run.\n"
            "# Columns with no generate_* function here are generated via LLM.\n"
        )

        fn_blocks = "\n\n".join(code.strip() for code in simple.values())
        content = header + "\n" + fn_blocks + "\n"

        path = os.path.join(self.cache_dir, self._filename(schema_hash, hint_table_name))
        with open(path, "w") as f:
            f.write(content)
