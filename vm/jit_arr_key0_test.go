//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"
)

func TestJITLoadArrIntHashKey0Parity(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "dp_zero_base_case",
			src: `
local v = {}
for i = 0, 200 do v[i] = 0 end
v[0] = 7
for k = 1, 60 do
  local w = (k % 13) + 1
  local sc = k % 29
  for j = 200, w, -1 do
    local q = v[j - w] + sc
    if q > v[j] then v[j] = q end
  end
end
return v[200] .. "," .. v[1] .. "," .. v[0]`,
		},
		{
			name: "hash_chain_collision_at_slot0",
			src: `
local v = {}
for i = 1, 64 do v[i] = i end
-- Insert multiple hash keys so slot 0 has a collision chain containing key 0.
for k = -20, 0 do v[k] = k * 3 + 100 end
for k = 1000, 1040 do v[k] = k end
local sum = 0
for r = 1, 40 do
  for j = 64, 1, -1 do
    sum = sum + v[j - 1]
  end
end
return sum`,
		},
		{
			name: "key0_float_and_absent_and_neg_deopt",
			src: `
local a = {}
for i = 1, 32 do a[i] = i end
a[0] = 1.5
local s1 = 0
for r = 1, 20 do
  for j = 32, 1, -1 do s1 = s1 + a[j - 1] end
end
local b = {}
for i = 1, 32 do b[i] = i end
local s2 = 0
for r = 1, 20 do
  for j = 32, 1, -1 do s2 = s2 + (b[j - 1] or 9) end
end
local c = {}
for i = 1, 32 do c[i] = i end
c[0] = 5
c[-1] = 11
local s3 = 0
for r = 1, 20 do
  for j = 32, 1, -1 do s3 = s3 + c[j - 2] end
end
return string.format("%.1f,%d,%d", s1, s2, s3)`,
		},
		{
			name: "key0_read_then_dominated_store_same_index",
			src: `
local d = {}
for i = 0, 32 do d[i] = 100 end
local idx = {}
for i = 1, 64 do idx[i] = i % 33 end -- includes 0!
local n = 0
for r = 1, 20 do
  for i = 1, 64 do
    local k = idx[i]
    local x = i
    if x < d[k] then
      d[k] = x
      n = n + 1
    end
  end
end
return d[0] .. "," .. d[1] .. "," .. n`,
		},
		{
			name: "cond_store_aliased_arrays_parity",
			src: `
local function run(a, b, n)
  for j = 1, n do
    local old = a[j]
    b[j] = 999
    if old < 0 then
      a[j] = 1
    end
  end
  return a[1] + a[n] + a[n // 2]
end
local t = {}
for i = 1, 200 do t[i] = i end
local s = 0
for _ = 1, 200 do s = s + run(t, t, 200) end
return s`,
		},
		{
			name: "cond_store_idx_updated_before_load_parity",
			src: `
local function run(a, n)
  local idx = 1
  for i = 1, n - 1 do
    local j0 = idx
    idx = idx + 1
    local old = a[j0]
    if old > 50000 then
      a[idx] = 777
    end
  end
  local s = 0
  for i = 1, n do s = s + a[i] end
  return s
end
local t = {}
for i = 1, 200 do t[i] = i * 3 end
local acc = 0
for _ = 1, 200 do acc = acc + run(t, 200) end
return acc`,
		},
		{
			name: "tail_peel_bce_edge_cases_and_hooks_parity",
			src: `
local function dp_step(v, hi, lo, off, score)
  for j = hi, lo, -1 do
    local q = v[j - off] + score
    if q > v[j] then v[j] = q end
  end
  return v[hi]
end
local v = {}
for i = 0, 300 do v[i] = i % 7 end
local acc = 0
-- 1. Standard peel-1 boundary (lo == off, hits v[0] on final iter)
for k = 1, 80 do
  local w = (k % 19) + 1
  acc = acc + dp_step(v, 300, w, w, k % 13)
end
-- 2. Zero-peel interior (lo > off, never hits v[0])
for k = 1, 40 do
  acc = acc + dp_step(v, 300, 15, 10, 3)
end
-- 3. Single-iteration boundary (hi == lo == off -> hi - off == 0 -> preheader fail -> baseline)
acc = acc + dp_step(v, 5, 5, 5, 11)
-- 4. Negative-index OOB fallback (lo < off -> preheader fail -> baseline handles v[-1])
v[-1] = 42
acc = acc + dp_step(v, 20, 4, 5, 2)
-- 5. Zero offset (lo == 1, off == 0 -> peel=0)
acc = acc + dp_step(v, 100, 1, 0, 1)
-- 6. Hook/poll stress mid-loop across peeled countdown
local hooks = 0
debug.sethook(function() hooks = hooks + 1 end, "", 29)
for k = 1, 15 do
  acc = acc + dp_step(v, 300, 7, 7, 2)
end
debug.sethook()
return acc .. "," .. v[7] .. "," .. v[300] .. "," .. (hooks > 0 and 1 or 0)`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			runLua3Way(t, tc.name, tc.src)
		})
	}
}
