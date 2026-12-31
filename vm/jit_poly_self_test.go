//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestJITDynamicAndPolySelfParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "moving_box_repeated_fresh_classes",
			src: `
local function run()
  local Box = {}
  Box.__index = Box
  function Box:step(v)
    self.x = (self.x + v) % 1031
    return self.x
  end
  local a = {}
  for k = 1, 64 do
    a[k] = setmetatable({x = k}, Box)
  end
  local s = 0
  for i = 1, 4000 do
    s = s + a[(i % 64) + 1]:step(i % 7)
  end
  return s
end
local out = {}
for r = 1, 6 do
  out[r] = tostring(run())
  if r % 2 == 0 then collectgarbage("collect") end
end
return table.concat(out, ",")
`,
		},
		{
			name: "poly_self_2way_repeated_fresh_classes",
			src: `
local function run()
  local m1, m2 = {}, {}
  function m1:apply(v) return (v + self.a) % 7919 end
  function m2:apply(v) return (v * self.b + 1) % 7919 end
  local entries = {}
  for k = 1, 64 do
    local m = (k % 3 == 1) and m1 or m2
    entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
  end
  local v = 0
  for i = 1, 4000 do
    v = entries[(i % 64) + 1]:apply(v)
  end
  return v
end
local out = {}
for r = 1, 6 do
  out[r] = tostring(run())
  if r % 2 == 0 then collectgarbage("collect") end
end
return table.concat(out, ",")
`,
		},
		{
			name: "poly_self_method_replacement_invalidates",
			src: `
local m1, m2 = {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
local entries = {}
for k = 1, 32 do
  local m = (k % 2 == 1) and m1 or m2
  entries[k] = setmetatable({a = k, b = k + 2}, {__index = m})
end
local function work(n)
  local v = 0
  for i = 1, n do
    v = entries[(i % 32) + 1]:apply(v)
  end
  return v
end
local r1 = work(2000)
function m1:apply(v) return (v + self.a * 3 + 5) % 7919 end
local r2 = work(2000)
return tostring(r1) .. ":" .. tostring(r2)
`,
		},
		{
			name: "poly_self_field_layout_reorder",
			src: `
local function run(flip)
  local m1, m2 = {}, {}
  function m1:apply(v) return (v + self.a) % 7919 end
  function m2:apply(v) return (v * self.b + 1) % 7919 end
  local entries = {}
  for k = 1, 32 do
    local m = (k % 2 == 1) and m1 or m2
    local o = flip and {b = k + 1, a = k} or {a = k, b = k + 1}
    entries[k] = setmetatable(o, {__index = m})
  end
  local v = 0
  for i = 1, 2000 do
    v = entries[(i % 32) + 1]:apply(v)
  end
  return v
end
return tostring(run(false)) .. ":" .. tostring(run(true)) .. ":" .. tostring(run(false))
`,
		},
		{
			name: "poly_self_3way_megamorphic_fallback",
			src: `
local m1, m2, m3 = {}, {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
function m3:apply(v) return (v + self.a * 2 + self.b) % 7919 end
local entries = {}
for k = 1, 30 do
  local m = (k % 3 == 1) and m1 or ((k % 3 == 2) and m2 or m3)
  entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
end
local function work(n, third)
  local v = 0
  for i = 1, n do
    local idx = third and ((i % 30) + 1) or (((i % 20) * 3) % 30 + 1)
    if not third and idx % 3 == 0 then idx = idx - 1 end
    v = entries[idx]:apply(v)
  end
  return v
end
local r1 = work(2000, false)
local r2 = work(2000, true)
return tostring(r1) .. ":" .. tostring(r2)
`,
		},
		{
			name: "mutating_self_nil_newindex_deopt",
			src: `
local niHits = 0
local Box = {}
Box.__index = Box
Box.__newindex = function(t, k, v)
  niHits = niHits + 1
  rawset(t, k, v)
end
function Box:step(v)
  self.x = (self.x + v) % 1031
  return self.x
end
local a = {}
for k = 1, 16 do
  a[k] = setmetatable({x = k}, Box)
end
local function work(n)
  local s = 0
  for i = 1, n do
    s = s + a[(i % 16) + 1]:step(3)
  end
  return s
end
local r1 = work(2000)
a[5].x = nil
a[5].x = 50
local r2 = work(2000)
return tostring(r1) .. ":" .. tostring(r2) .. ":" .. tostring(niHits)
`,
		},
		{
			name: "branch_store_non_dominated_nil_newindex",
			src: `
local niHits = 0
local mt = {
  __newindex = function(t, k, v)
    niHits = niHits + 1
    rawset(t, k, v)
  end,
}
local function work(o, n, onlyStore)
  local s = 0
  for i = 1, n do
    if not onlyStore and i % 2 == 0 then
      s = s + o.x
    else
      o.x = 5
    end
  end
  return s
end
local o = setmetatable({x = 1}, mt)
local r1 = work(o, 2000, false)
o.x = nil
local r2 = work(o, 200, true)
return tostring(r1) .. ":" .. tostring(r2) .. ":" .. tostring(o.x) .. ":" .. tostring(niHits)
`,
		},
		{
			name: "uniform_closure_uv_preheader_oob_fallback",
			src: `
local hs = {}
for j = 1, 6 do
  local k = j * 3
  local t = j * 7
  hs[j] = function(x) return (x * k + t) % 1009 end
end
local function run(idx, n)
  local s = 0
  for i = 1, n do
    local f = hs[idx]
    if f then
      s = s + f(i)
    else
      s = s + 1
    end
  end
  return s
end
local r1 = run(2, 2000)
local r2 = run(99, 200)
return tostring(r1) .. ":" .. tostring(r2)
`,
		},
		{
			name: "idx_mod_strength_reduction_and_additive_mod_parity",
			src: `
local function run(lo, hi)
  local s = 0
  local acc = 0
  for i = lo, hi do
    local a = i % 50
    local b = i % 11
    acc = (acc + a + b) % 1031
    if i == lo + 100 then
      local neg = (acc - 2500) % 1031
      local big = (acc + 5000) % 1031
      s = s + neg + big
    end
    s = s + acc
  end
  return s
end
local r1 = run(1, 50000)
local r2 = run(-200, 300)
local r3 = run(-5000, -4500)
return tostring(r1) .. ":" .. tostring(r2) .. ":" .. tostring(r3)
`,
		},
		{
			name: "uniform_dyn_shape_3field_ext_slots_and_aliased_float_store",
			src: `
-- 1. 3-field objects (external slots, storageRef != 0) with 2-way dynamic OP_SELF.
local m1, m2 = {}, {}
function m1:apply(v) return (v + self.a + self.c) % 7919 end
function m2:apply(v) return (v * self.b + self.c) % 7919 end
local entries = {}
for k = 1, 32 do
  local m = (k % 2 == 1) and m1 or m2
  entries[k] = setmetatable({a = k, b = k + 1, c = k + 2}, {__index = m})
end
local v = 0
for i = 1, 4000 do
  v = entries[(i % 32) + 1]:apply(v)
end

-- 2. Aliased table float write alongside dynamic OP_SELF must not assume tagInt blindly.
local Box = {}
Box.__index = Box
function Box:get() return self.x end
local arr = {}
for k = 1, 16 do arr[k] = setmetatable({x = k}, Box) end
local alias = arr[3]
local acc = 0.0
for i = 1, 2000 do
  if i == 1000 then alias.x = 2.5 end
  acc = acc + arr[(i % 16) + 1]:get()
end
return tostring(v) .. ":" .. string.format("%.1f", acc)
`,
		},
		{
			name: "audit_cond_assigned_loopvar_non_arr_init_and_2elem_diamond",
			src: `
-- 1. Conditionally assigned LoopVar initialized from a non-array object with a different shape/method.
local C1, C2 = {}, {}
C1.__index = C1
C2.__index = C2
function C1:get() return self.x end
function C2:get() return self.x * 10 + 3 end
local arr = {}
for k = 1, 16 do arr[k] = setmetatable({x = k}, C1) end
local other = setmetatable({x = 9}, C2)
local function runCond(cond)
  local obj = other
  local s = 0
  for i = 1, 3000 do
    if cond and i > 1500 then
      obj = arr[(i % 16) + 1]
    end
    s = s + obj:get()
  end
  return s
end
local r1 = runCond(true)
local r2 = runCond(false)

-- 2. Two-element load diamond: two distinct elements loaded from the same 2-shape array in one iteration.
local m1, m2 = {}, {}
function m1:apply(v) return (v + self.a) % 7919 end
function m2:apply(v) return (v * self.b + 1) % 7919 end
local entries = {}
for k = 1, 32 do
  local m = (k % 2 == 1) and m1 or m2
  entries[k] = setmetatable({a = k, b = k + 1}, {__index = m})
end
local v = 0
for i = 1, 4000 do
  local t1 = entries[(i % 32) + 1]
  local t2 = entries[((i + 1) % 32) + 1]
  v = t1:apply(v)
  v = t2:apply(v)
end
return tostring(r1) .. ":" .. tostring(r2) .. ":" .. tostring(v)
`,
		},
		{
			name: "periodic_str_byte_int64_wraparound_parity",
			src: `
local t = "a7Z1VqkKdhxyURQ98"
local byte = string.byte
local function runWrap(n, off, p)
  local s = 0
  for i = math.maxinteger - n, math.maxinteger do
    local k = (i + off) % p + 1
    s = s + byte(t, k)
  end
  return s
end
local function runNegWrap(n, off, p)
  local s = 0
  for i = math.mininteger, math.mininteger + n do
    local k = (i - off) % p + 1
    s = s + byte(t, k)
  end
  return s
end
return runWrap(20000, 1200, 7) .. ":" .. runWrap(20000, 2500, 13) .. ":" .. runNegWrap(20000, 1200, 7)
`,
		},
	}

	luaBin := `D:\moeluajitlab\work35\lua55.exe`
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVM := func(jit bool) string {
				s := NewTestState()
				s.SetJITEnabled(jit)
				defer s.Close()
				p, err := compiler.Compile("@"+tc.name, tc.src)
				if err != nil {
					t.Fatalf("Compile: %v", err)
				}
				cl, err := s.Load(p)
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v): %v", jit, err)
				}
				if len(res) != 1 {
					t.Fatalf("expected 1 result, got %d", len(res))
				}
				return s.FormatValue(res[0])
			}
			gotOff := runVM(false)
			gotJIT := runVM(true)
			if gotJIT != gotOff {
				t.Fatalf("JIT mismatch: jit=%q interp=%q", gotJIT, gotOff)
			}
			if out, err := exec.Command(luaBin, "-e", "print((function()\n"+tc.src+"\nend)())").CombinedOutput(); err == nil {
				want := strings.TrimSpace(string(out))
				if gotJIT != want {
					t.Fatalf("PUC Lua mismatch: jit=%q puc=%q", gotJIT, want)
				}
			}
		})
	}
}
