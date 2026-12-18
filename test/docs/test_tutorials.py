# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from pathlib import Path

import pytest


def test_tutorial_downloads() -> None:
    if "SDM_DOCS_HTML" not in os.environ:
        pytest.skip("Set SDM_DOCS_HTML to the built documentation directory")

    gallery = Path(os.environ["SDM_DOCS_HTML"]) / "tutorials"
    index = (gallery / "index.html").read_text()
    sources = Path(__file__).parents[2] / "docs/source/_tutorials"
    scripts = sorted(sources.glob("*.py"))
    assert scripts

    for script in scripts:
        page = gallery / script.with_suffix(".html").name
        assert f'href="{page.name}"' in index
        links = {
            Path(href).name: gallery / href
            for href in re.findall(r'href="([^"]+)"', page.read_text())
        }
        assert links[script.name].read_bytes() == script.read_bytes()

        notebook = links[script.with_suffix(".ipynb").name]
        cells = json.loads(notebook.read_text())["cells"]
        code = [
            "".join(c["source"]) for c in cells if c["cell_type"] == "code"
        ]
        assert any(source.strip() for source in code)
        for source in code:
            compile(source, str(notebook), "exec")
