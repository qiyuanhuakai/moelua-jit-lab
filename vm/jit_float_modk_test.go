//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"strings"
	"testing"
)

func TestJITFloatModKParity(t *testing.T) {
	src := `
local out = {}
local function fmt(v)
  if v ~= v then return "nan" end
  local s = tostring(v) .. ":" .. math.type(v)
  if v == 0 then s = s .. ":" .. tostring(1 / v) end
  return s
end
local function mod2f(a) return a % 2.0 end
local function mod3f(a) return a % 3.0 end
local function modbigf(a) return a % 2251799813685247.0 end
local function mod2p31(a) return a % 2147483648.0 end
local function mod2i_f(a) return a % 2 end
local vals = {
  0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.5, -3.5, 4.0, -4.0,
  -1e-300, 1e-300, 101009, -101009, 0, -4, 4,
  4503599627370495.5, -4503599627370495.5, -- 2^52 - 0.5
  4503599627370496.0, -4503599627370496.0, -- 2^52
  9007199254740994.0, -9007199254740994.0, 9007199254740996.0,
  1e20, -1e20, 1e30, math.huge, -math.huge, 0 / 0,
}
for _, v in ipairs(vals) do
  out[#out+1] = fmt(mod2f(v))
  out[#out+1] = fmt(mod3f(v))
  out[#out+1] = fmt(modbigf(v))
  out[#out+1] = fmt(mod2p31(v))
  out[#out+1] = fmt(mod2i_f(v))
end
-- SciMark LCG pattern: int seed promoted to float across loop iterations.
local seed = 101009
for i = 1, 17 do
  seed = (seed * 9069) % (2 ^ 31)
  out[#out+1] = fmt(seed)
end
return table.concat(out, "|")
`
	runLuaComparePUC(t, "float_modk", strings.TrimSpace(src))
}
