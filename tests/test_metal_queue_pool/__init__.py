"""The `test_metal_queue_pool` tests, split by subject.

The pool is about which queue a launch takes; the poller about how a launch that
returned early finishes; the barrier about what `sync` waits for; the wiring about
the order those pieces are called in.

The tests live in the modules beside this one; the stubs they share live in
`tests/_helpers/test_metal_queue_pool_helpers.py`. None of them needs a device.
"""
