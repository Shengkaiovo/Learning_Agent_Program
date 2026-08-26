from __future__ import annotations

import pytest

from studypilot.resources import load_package_text


def test_packaged_resource_loader_reuses_cached_text() -> None:
    first = load_package_text("studypilot.learning.prompts", "react_agent_v1.txt", suffix=".txt")
    second = load_package_text("studypilot.learning.prompts", "react_agent_v1.txt", suffix=".txt")

    assert first
    assert first is second


@pytest.mark.parametrize("name", ["../react_agent_v1.txt", "nested/react_agent_v1.txt"])
def test_packaged_resource_loader_rejects_traversal(name: str) -> None:
    with pytest.raises(ValueError, match=r"local \.txt filename"):
        load_package_text("studypilot.learning.prompts", name, suffix=".txt")
