# Callback allocation profiler

Use Python 3.9+, Go as specified in go.mod and a PUC-Rio Lua 5.5.1 executable.
Run from the repository root, substituting the path of your reference binary.

~~~sh
python tools/callback-profile/check.py --lua build/lua55
python tools/callback-profile/measure.py --lua build/lua55 --out results --n 1 tools/callback-profile/fixtures/positive.lua
~~~

Supply one or more trusted, deterministic Lua source files with distinct stems.
Each runs twice, once under PUC and once under a fresh MoeLua interpreter.
The global integer N defaults to 1. Return exactly one UTF-8 string or integer.
The tool checks its type and value, then writes a JSON file per script with the
source digest, per-site counts and totals. It does not compare printed output.
The example creates 128 direct callbacks, with 64 empty traversals.

The temporary Go overlay adds a per-State counter after successful OP_CLOSURE
allocation. Normal builds remain unchanged. The stages narrow as follows.

- Created counts completed closure instructions. Direct requires an immediate
  two-argument call with the new closure last and zero requested results.
- Proven means the current Lua target passes AnalyzeCallbackEscape for the
  second parameter. This says how the bytecode uses that parameter.
- Bounds requires two direct integer fields, optional immediate addition to
  the limit, a nonzero constant step and a numeric loop ending at RETURN0.
  Empty counts zero trips at the instant of observation.
- PendingGC counts empty cases with a GC check due after allocation.
  Observable excludes further cases involving hooks, interrupts, guarded
  allocation, pending close or a stopped collector. Candidate counts the rest.
- ClosureSlotBytes sums the actual closure slot sizes for candidates. It
  excludes separately allocated upvalues and measures cumulative allocation
  volume. It cannot predict peak memory or speedup.

Profiling retains prototype references, incurs overhead and can perturb GC
timing. Counts such as PendingGC may vary between runs. No allocation or call
is skipped. Elision would still require proving equivalent memory accounting,
GC and finalizer behavior, frame visibility, errors and side-exit recovery.
