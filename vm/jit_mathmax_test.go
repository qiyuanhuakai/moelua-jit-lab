//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"strings"
	"testing"
)

func TestJITMathMaxFastPathParity(t *testing.T) {
	src := `
local max = math.max
local out = {}
local function add(v)
  out[#out+1] = tostring(v) .. ":" .. math.type(v) .. ":" .. (v == 0 and tostring(1 / v) or "nz")
end
local function step(a, b)
  return max(a, b)
end
local function wrap(x) return x end
local nan = 0 / 0
local inf = math.huge
for k = 1, 90 do
  add(step(k, k + 1))
  add(step(k + 1, k))
  add(step(-k, k))
  add(step(1.5, 2.5))
  add(step(2.5, 1.5))
  add(step(-0.0, 0.0))
  add(step(0.0, -0.0))
  add(step(inf, 1.0))
  add(step(-inf, 1.0))
  add(step(1, 1.0))
  add(step(1.0, 1))
  add(step(1, 2.5))
  add(step(2.5, 1))
  -- Open-return C=0 case.
  local r = wrap(max(k, 10))
  out[#out+1] = tostring(r) .. ":" .. math.type(r)
end
-- NaN handling (falls back cleanly to cold).
local function checknan(a, b)
  local r = max(a, b)
  out[#out+1] = tostring(r == r) .. ":" .. (r == r and tostring(r) or "nan") .. ":" .. math.type(r)
end
for k = 1, 80 do
  checknan(nan, 1.0)
  checknan(1.0, nan)
  checknan(nan, 1)
  checknan(1, nan)
  checknan(nan, nan)
end
-- Runtime replacement of math.max must NOT hit the stale fast path.
local origMax = math.max
math.max = function(a, b) return -999 end
out[#out+1] = tostring(math.max(10, 20))
math.max = origMax
-- Local alias captured at runtime after replacement.
local alt = function(a, b) return a + b end
local function dyn(f, a, b) return f(a, b) end
for k = 1, 80 do
  out[#out+1] = tostring(dyn(max, k, 50))
end
out[#out+1] = tostring(dyn(alt, 10, 20))
return table.concat(out, "|")
`
	runLuaComparePUC(t, "mathmax", strings.TrimSpace(src))
}
