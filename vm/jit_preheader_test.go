//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"os"
	"testing"
)

func TestJITPreheaderAndTypedAppendWithHashParity(t *testing.T) {
	const pucPath = `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}

	cases := []struct {
		name string
		src  string
	}{
		{
			name: "knapsack_zero_index_and_neg_step",
			src: `
local function run()
  local v = {}
  for i = 0, 640 do v[i] = 0 end
  for k = 1, 180 do
    local weight = k % 21 + 1
    local score = k % 43
    for j = 640, weight, -1 do
      local q = v[j - weight] + score
      if q > v[j] then v[j] = q end
    end
  end
  return math.type(v[0]) .. ":" .. v[0] .. ":" .. math.type(v[640]) .. ":" .. v[640]
end
local r
for rep = 1, 30 do r = run() end
return r`,
		},
		{
			name: "hash_key_then_dense_int_and_promote",
			src: `
local function f(promote)
  local t = {}
  t[0] = 42
  t.tag = "k"
  for i = 1, 128 do t[i] = i * 2 end
  if promote then t[5] = 1.5 end
  local s = t[0]
  for i = 1, 128 do s = s + t[i] end
  return t.tag .. ":" .. math.type(s) .. ":" .. tostring(s)
end
local out = {}
for r = 1, 20 do out[#out+1] = f(r == 15) end
return out[1] .. "|" .. out[15] .. "|" .. out[20]`,
		},
		{
			name: "hash_key_then_dense_float_negzero_nan_inf",
			src: `
local t = {}
t[0] = "z"
for i = 1, 64 do t[i] = i * 0.5 end
t[1] = -0.0
t[2] = math.huge
t[3] = 0/0
local negz = (1 / t[1] < 0) and "negz" or "posz"
local isinf = (t[2] == math.huge) and "inf" or "no"
local isnan = (t[3] ~= t[3]) and "nan" or "no"
local s = 0.0
for i = 4, 64 do s = s + t[i] end
return t[0] .. ":" .. negz .. ":" .. isinf .. ":" .. isnan .. ":" .. math.type(s) .. ":" .. tostring(s)`,
		},
		{
			name: "hash_key_then_dense_bool",
			src: `
local t = {}
t[0] = false
for i = 1, 80 do t[i] = (i % 3 == 0) end
local c = 0
for i = 1, 80 do if t[i] then c = c + 1 end end
return tostring(t[0]) .. ":" .. c .. ":" .. #t`,
		},
		{
			name: "hash_key_with_out_of_order_pos_key_stays_exact",
			src: `
local t = {}
t[0] = 10
t[2] = "two"
t[1] = 1
t[3] = 3
t[4] = 4
local parts = {}
for i = 0, 4 do parts[#parts+1] = tostring(t[i]) end
t[2] = 2
local s = 0
for i = 0, 4 do s = s + t[i] end
return table.concat(parts, ",") .. "|" .. s`,
		},
		{
			name: "hash_key_then_grow_nil_hole_and_rehash",
			src: `
local t = {}
t[0] = 99
for i = 1, 10 do t[i] = i end
t[20] = 20
for i = 11, 25 do t[i] = i end
t[20] = nil
local parts = {}
for i = 0, 25 do parts[#parts+1] = tostring(t[i]) end
return table.concat(parts, ",")`,
		},
		{
			name: "invariant_receiver_prefail_vector_append",
			src: `
local function new_vec()
  return { first_idx = 1, last_idx = 1, storage = nil }
end
local function append(self, elem)
  if self.storage == nil then
    self.storage = { n = 10 }
  elseif self.last_idx > self.storage.n then
    local ns = { n = 2 * self.storage.n }
    for i = 1, self.storage.n do
      ns[i] = self.storage[i]
    end
    self.storage = ns
  end
  self.storage[self.last_idx] = elem
  self.last_idx = self.last_idx + 1
end
local v = new_vec()
for i = 1, 300 do
  append(v, { x = i })
end
local s = 0
for i = 1, 300 do s = s + v.storage[i].x end
return v.storage.n .. ":" .. (v.last_idx - 1) .. ":" .. s`,
		},
		{
			name: "shape_fallback_ic_warming_recovers_after_prefail",
			src: `
local function f(o)
  local s = 0.0
  for i = 1, 200 do s = s + o.x end
  return s
end
local o = { x = 1.5 }
local s = f(o) + f(o) + f(o)
o.y = 0; s = s + f(o)
o.x = 3; s = s + f(o)
o.x = nil; setmetatable(o, { __index = function() return 4.5 end })
s = s + f(o)
if pcall(f, false) then error("wrong tag") end
return s`,
		},
		{
			name: "transient_prefail_retry_on_next_forprep",
			src: `
local function sum_opt(arr, n, do_init)
  local s = 0
  for i = 1, n do
    if arr == nil and do_init then
      arr = { 1, 2, 3, 4, 5, 6, 7, 8 }
    end
    if arr then s = s + arr[i] end
  end
  return s
end
local total = 0
local good = { 1, 2, 3, 4, 5, 6, 7, 8 }
for k = 1, 100 do
  if k % 5 == 0 then
    total = total + sum_opt(nil, 8, true)
  else
    total = total + sum_opt(good, 8, false)
  end
end
return total`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			off, err := runLuaProgram(t, tc.src, false)
			if err != nil {
				t.Fatalf("off failed: %v", err)
			}
			on, err := runLuaProgram(t, tc.src, true)
			if err != nil {
				t.Fatalf("on failed: %v", err)
			}
			if off != on {
				t.Fatalf("JIT mismatch on %s:\n  off=%q\n  on =%q", tc.name, off, on)
			}
			if hasPUC {
				puc := runPUCLua(t, tc.src)
				if on != puc {
					t.Fatalf("PUC Lua 5.5.1 mismatch on %s:\n  puc=%q\n  off=%q\n  on =%q", tc.name, puc, off, on)
				}
			}
		})
	}
}
