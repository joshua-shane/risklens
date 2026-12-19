"""Smoke test for project scaffolding."""


def test_packages_import() -> None:
    import audit  # noqa: F401
    import ml  # noqa: F401
    import services  # noqa: F401
