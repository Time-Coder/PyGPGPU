"""The recorded @graph defects: each test is a defect reference reproducer.

The graph's warm-up, executor-cache match, build-time vet and coverage check
are the places these were lost, and each test here runs the reproducer its
defect ID carries on every device backend (plus the python oracle where the
shape reaches it). The modules split by subject, the pattern the other test
packages follow: the warm-up/cache family (`warmup`), the bracket coverage
(`coverage`), the build-time refusals (`build_refusals`) and the argument
facts (`arguments`). `G-01`'s tests read the FIRST call's result on purpose
-- the extra run happened only on the call that built an executor.
"""
