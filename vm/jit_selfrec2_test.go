//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"strings"
	"testing"
)

func TestPureBinRec2Parity(t *testing.T) {
	script := `
local out = {}
local function emit(...)
    local t = {}
    for i = 1, select("#", ...) do t[i] = tostring(select(i, ...)) end
    out[#out + 1] = table.concat(t, "\t")
end

-- 1. Binomial coefficient C(n, k): 2-clause OR (EQI + EQ), const base return
local function binom(n, k)
    if k == 0 or k == n then return 1 end
    return binom(n - 1, k - 1) + binom(n - 1, k)
end
emit("binom_18_8", binom(18, 8))
emit("binom_0_0", binom(0, 0))
emit("binom_5_0", binom(5, 0))
emit("binom_5_5", binom(5, 5))
emit("binom_f", binom(6.0, 3), binom(6, 3.0))

-- 2. Grid paths: 2-clause OR (LEI + LEI), const base return
local function paths(r, c)
    if r <= 0 or c <= 0 then return 1 end
    return paths(r - 1, c) + paths(r, c - 1)
end
emit("paths_9_9", paths(9, 9))
emit("paths_neg", paths(-2, 5), paths(5, -2))

-- 3. 3-clause OR + returning arg0 / arg1 / sub / mul / addConst
local function recArg0(a, b)
    if a <= 1 or b <= 0 or b >= a then return a end
    return recArg0(a - 1, b - 1) - recArg0(a - 1, b) + 3
end
emit("arg0_10_4", recArg0(10, 4))
emit("arg0_base", recArg0(1, 0), recArg0(5, 5), recArg0(5, 7))

local function recArg1(a, b)
    if a <= 0 or b <= 1 then return b end
    return recArg1(a - 1, b) * recArg1(a - 1, b - 1) - 1
end
emit("arg1_5_3", recArg1(5, 3))

-- 4. Single-clause compare between registers (LT / LE)
local function regCmp(n, k)
    if n <= k then return n end
    return regCmp(n - 1, k) + regCmp(n - 2, k)
end
emit("regcmp", regCmp(12, 3), regCmp(3, 5))

-- 5. Upvalue rebinding guard
local g
g = function(n, k)
    if k == 0 or k == n then return 1 end
    return g(n - 1, k - 1) + g(n - 1, k)
end
emit("g1", g(12, 5))
local orig = g
g = function(n, k) return n * 100 + k end
emit("g2", orig(6, 2))

-- 6. Debug hook triggers materialization and produces exact result
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 200)
local hv = binom(14, 6)
debug.sethook()
emit("hook", hv, hits > 0)

-- 7. Stack overflow parity on non-terminating args
local ok, err = pcall(binom, 5, -1)
emit("overflow", ok, type(err) == "string" and (string.find(err, "stack overflow", 1, true) ~= nil))

-- 8. Missing arg (nil) falls back cleanly
local ok2, _ = pcall(binom, 5)
emit("missing_arg", ok2)

return table.concat(out, "\n")
`
	out := runLuaStrComparePUC(t, script)
	if !strings.Contains(out, "binom_18_8\t43758") {
		t.Fatalf("unexpected binom output:\n%s", out)
	}
	if !strings.Contains(out, "overflow\tfalse\ttrue") {
		t.Fatalf("expected stack overflow parity:\n%s", out)
	}
}
