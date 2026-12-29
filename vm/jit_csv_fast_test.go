//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"
)

func TestToNumberAndGMatchPUCParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{"tonumber_types_and_edges", `
local vals = {
  0, 42, -7, 3.5, -0.0,
  "0", "123", "  -456\t\n\r\v\f ", "+789", "0x1f", "-0X10", "0xFFFFFFFFFFFFFFFF",
  "9223372036854775807", "-9223372036854775808", "9223372036854775808",
  "3.14", "1e5", "-2.5E-3", "0x1p4", "0x1.8p2",
  "", "   ", "12x", "abc", "1 2", "1.2.3",
  nil, true, false, {}, function() end,
}
local out = {}
for i = 1, 31 do
  local v = vals[i]
  local r1 = tonumber(v)
  local r2 = tonumber(v, nil)
  assert(r1 == r2 and math.type(r1) == math.type(r2))
  if r1 == 0 and math.type(r1) == "float" then
    out[i] = (1/r1 < 0) and "-0.0" or "+0.0"
  else
    out[i] = tostring(math.type(r1)) .. ":" .. tostring(r1)
  end
end
-- Hot loop exercising JIT -> stepAsmCold -> execIntrinsic1
local sum = 0
for j = 1, 200 do
  sum = sum + (tonumber("17") or 0) + (tonumber(3) or 0) + (tonumber("bad") or 0) + (tonumber(false) or 0) + (tonumber("5", nil) or 0)
end
out[#out+1] = "sum=" .. sum
return table.concat(out, "|")`},
		{"tonumber_bases_and_errors", `
local out = {
  tostring(tonumber("ff", 16)),
  tostring(tonumber("  -1010 ", 2)),
  tostring(tonumber("z", 36)),
  tostring(tonumber("zz", 36)),
}
local function perr(...) local ok, err = pcall(...); return ok and "OK" or type(err) end
out[#out+1] = perr(tonumber)
out[#out+1] = perr(tonumber, "10", 1)
out[#out+1] = perr(tonumber, "10", 37)
out[#out+1] = perr(tonumber, 123, 10)
out[#out+1] = perr(tonumber, "10", "bad")
return table.concat(out, "|")`},
		{"tonumber_base_error_order", `
local function msg(...) local ok, err = pcall(...); return ok and "OK" or tostring(err) end
local a = msg(tonumber, 123, 1)
local b = msg(tonumber, 123, 10)
local c = msg(tonumber, "10", 1)
local d = msg(tonumber, "10", "bad")
local e = msg(tonumber)
local function norm(s) return (s:gsub("^[^:]+:%d+: ", "")) end
return norm(a).."|"..norm(b).."|"..norm(c).."|"..norm(d).."|"..norm(e)`},
		{"gmatch_csv_and_multi", `
local src = "12,35,4;17,6,8;941,5,10;26,1,55;"
local n = 0
for i = 1, 200 do
  for a, b, c in src:gmatch("(%d+),(%d+),(%d+);") do
    n = n + tonumber(a) * tonumber(b) + tonumber(c)
  end
end
return tostring(n)`},
		{"gmatch_whole_pos_empty_anchor_init", `
local out = {}
local t = {}
for w in ("foo bar baz"):gmatch("%a+") do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

t = {}
for p1, w, p2 in ("ab cd"):gmatch("()(%a+)()") do t[#t+1] = p1..":"..w..":"..p2 end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("ab"):gmatch("a*") do t[#t+1] = "["..w.."]" end
out[#out+1] = table.concat(t, ",")

t = {}
for p in (""):gmatch("()") do t[#t+1] = tostring(p) end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("^a^b"):gmatch("^%a") do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("12345"):gmatch("%d", 3) do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("12345"):gmatch("%d", -2) do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("12345"):gmatch("%d", 0) do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

t = {}
for w in ("12345"):gmatch("%d", 99) do t[#t+1] = w end
out[#out+1] = "end="..table.concat(t, ",")

return table.concat(out, "|")`},
		{"gmatch_arity_long_over8_nonstring", `
local out = {}
local t = {}
for a, b, c in ("1 2"):gmatch("(%d+)") do
  t[#t+1] = tostring(a)..":"..tostring(b)..":"..tostring(c)
end
out[#out+1] = table.concat(t, ",")

t = {}
for a in ("1,2 3,4"):gmatch("(%d+),(%d+)") do t[#t+1] = a end
out[#out+1] = table.concat(t, ",")

local big = string.rep("x", 80) .. "," .. string.rep("y", 90) .. ";"
t = {}
for a, b in big:gmatch("([^,]+),([^;]+);") do t[#t+1] = (#a)..":"..(#b) end
out[#out+1] = table.concat(t, ",")

t = {}
for c1,c2,c3,c4,c5,c6,c7,c8,c9,c10 in ("abcdefghij"):gmatch("(.)(.)(.)(.)(.)(.)(.)(.)(.)(.)") do
  t[#t+1] = c1..c2..c3..c4..c5..c6..c7..c8..c9..c10
end
out[#out+1] = table.concat(t, ",")

t = {}
for w in string.gmatch(123456, 23) do t[#t+1] = w end
out[#out+1] = table.concat(t, ",")

return table.concat(out, "|")`},
		{"gmatch_errors_and_gc", `
local function testErr(pat)
  local ok, err = pcall(function()
    local c = 0
    for w in ("abc"):gmatch(pat) do c = c + 1 end
    return c
  end)
  return ok and "OK" or "ERR"
end
local e1 = testErr("(%a")
local e2 = testErr("(%a)%2")
local e3 = testErr("%f")
local s = "1,2;3,4;5,6;"
local total = 0
for i = 1, 50 do
  for a, b in s:gmatch("(%d+),(%d+);") do
    total = total + tonumber(a) + tonumber(b)
    if total % 7 == 0 then collectgarbage("step", 1) end
  end
end
return e1.."|"..e2.."|"..e3.."|"..total`},
		{"gmatch_tonumber_hook_preserved", `
local hits = 0
debug.sethook(function() hits = hits + 1 end, "", 100)
local src = "1,2;3,4;5,6;"
local s = 0
for i = 1, 200 do
  for a, b in src:gmatch("(%d+),(%d+);") do
    s = s + tonumber(a) * tonumber(b)
  end
end
debug.sethook()
return s..":"..(hits > 0 and "ok" or "miss")`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, _ := runWithAlgFlags(t, tc.src, false, 0)
			on, _ := runWithAlgFlags(t, tc.src, true, 0)
			puc := runPUCLua(t, tc.src)
			if off != on || on != puc {
				t.Fatalf("parity mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
			}
		})
	}
}
