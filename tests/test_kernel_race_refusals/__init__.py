"""The per-item race refusals: K-02, K-03, K-04, K-05, K-09 and K-15.

Each module here runs the reproducer its defect ID carries on every device
backend (the `gpu_backend` fixture) and on the python oracle where the body
still runs: the refusals are translation-time, so the interpreter backend
keeps python's own sequential semantics and every "stays legal" test asserts
the numbers it answers.
"""

