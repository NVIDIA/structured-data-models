# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import sys
import tokenize

ALLOWED = re.compile(
    r"^(#!|# SPDX-|#\s*(noqa|type:\s*ignore|ty:\s*ignore|ruff:\s*noqa|pragma:|fmt:))|https?://"
)
MESSAGE = (
    "code comments are not allowed here: make the code self-explanatory"
    " (names, types, docstrings), fix the root cause, or encode the"
    " constraint as a test/lint; link an issue only for external"
    " constraints."
)


def find_comments(path: str) -> list[tuple[int, str]]:
    """Return `(line, text)` for each disallowed comment in `path`."""
    with tokenize.open(path) as f:
        return [
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(f.readline)
            if token.type == tokenize.COMMENT
            and not ALLOWED.search(token.string)
        ]


def main(paths: list[str]) -> int:
    """Print disallowed comments in `paths` and return the exit code."""
    failed = False
    for path in paths:
        for line, comment in find_comments(path):
            sys.stdout.write(f"{path}:{line}: {comment}\n")
            failed = True
    if failed:
        sys.stdout.write(f"{MESSAGE}\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
