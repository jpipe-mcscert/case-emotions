"""pytest configuration.

Its mere presence at the repository root puts that root on ``sys.path``, so tests under ``tests/``
can ``import src`` (and the ``run_vN`` entry points) without an installed package or path hacks.
"""
