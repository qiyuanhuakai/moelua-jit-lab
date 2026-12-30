//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"
)

func TestJITOpLenTableParity(t *testing.T) {
	t.Run("typed_int_float_bool_empty", func(t *testing.T) {
		src := `
local ti = {1, 2, 3, 4, 5}
local tf = {1.5, 2.5, 3.5}
local tb = {true, false, true, true}
local te = {}
local si, sf, sb, se = 0, 0, 0, 0
for i = 1, 200 do
  si = si + #ti
  sf = sf + #tf
  sb = sb + #tb
  se = se + #te
end
print(si, sf, sb, se)
`
		got := runLua3WayFull(t, "typed_int_float_bool_empty", src)
		if got != "1000\t600\t800\t0\n" {
			t.Fatalf("unexpected output: %q", got)
		}
	})

	t.Run("generic_dense_and_sparse_holes", func(t *testing.T) {
		src := `
local td = {}
for i = 1, 30 do td[i] = {x = i} end
local ts = {1, nil, 3}
local tn = {1, 2, nil}
local tf = {nil, 2, 3}
local sd, ss, sn, sf = 0, 0, 0, 0
for i = 1, 100 do
  sd = sd + #td
  ss = ss + #ts
  sn = sn + #tn
  sf = sf + #tf
end
print(sd, ss, sn, sf)
`
		runLua3WayFull(t, "generic_dense_and_sparse_holes", src)
	})

	t.Run("record_fields_and_hash_keys_and_metatable", func(t *testing.T) {
		src := `
local tr = {10, 20, 30}
tr.foo = 99
tr.bar = 100
local th = {1, 2, 3}
th[100] = 42
local tm = setmetatable({1, 2, 3}, {__len = function() return 77 end})
local sr, sh, sm = 0, 0, 0
for i = 1, 100 do
  sr = sr + #tr
  sh = sh + #th
  sm = sm + #tm
end
print(sr, sh, sm)
`
		got := runLua3WayFull(t, "record_fields_and_hash_keys_and_metatable", src)
		if got != "300\t300\t7700\n" {
			t.Fatalf("unexpected output: %q", got)
		}
	})

	t.Run("loop_mutation_nil_hole_and_append", func(t *testing.T) {
		src := `
local t = {}
for i = 1, 40 do t[i] = {v = i} end
local s = 0
for i = 1, 60 do
  s = s + #t
  if i == 25 then
    t[10] = nil
  end
  if i == 40 then
    t[#t + 1] = {v = 999}
  end
end
local a = {}
local sa = 0
for i = 1, 50 do
  a[i] = i
  sa = sa + #a
end
local b = {}
for i = 1, 30 do b[i] = {v = i} end
local sb = 0
for i = 1, 50 do
  if i == 20 then b[1] = nil; b[2] = nil end
  sb = sb + #b
end
print(s, sa, sb)
`
		runLua3WayFull(t, "loop_mutation_nil_hole_and_append", src)
	})

	t.Run("metatable_added_mid_loop", func(t *testing.T) {
		src := `
local t = {1, 2, 3, 4}
local s = 0
for i = 1, 80 do
  if i == 50 then
    setmetatable(t, {__len = function() return 123 end})
  end
  s = s + #t
end
print(s)
`
		runLua3WayFull(t, "metatable_added_mid_loop", src)
	})

	t.Run("string_len_fallback", func(t *testing.T) {
		src := `
local str = "hello world"
local s = 0
for i = 1, 80 do
  s = s + #str
end
print(s)
`
		got := runLua3WayFull(t, "string_len_fallback", src)
		if got != "880\n" {
			t.Fatalf("unexpected output: %q", got)
		}
	})

	t.Run("audit12_invoice_parity", func(t *testing.T) {
		src := `
local rows={}
for i=1,1500 do rows[i]={price=17*i%179,qty=i%13+1,rebate=i%7} end
local r=0
for month=1,65 do
 for i=1,#rows do
  local it=rows[i];r=r+(it.price*it.qty-it.rebate)*(month%5+1)
  if i%8==0 then it.qty=(it.qty+month)%17+1 end
 end
end
print(r)
`
		runLua3WayFull(t, "audit12_invoice_parity", src)
	})

	t.Run("invoice_mid_loop_shape_drift_deopt", func(t *testing.T) {
		src := `
local rows={}
for i=1,200 do rows[i]={price=17*i%179,qty=i%13+1,rebate=i%7} end
local r=0
for month=1,65 do
 if month == 20 then rows[150].extra = 1 end
 if month == 40 then rows[80].qty = 2.5 end
 for i=1,#rows do
  local it=rows[i];r=r+(it.price*it.qty-it.rebate)*(month%5+1)
  if i%8==0 then it.qty=(it.qty+month)%17+1 end
 end
end
print(r)
`
		runLua3WayFull(t, "invoice_mid_loop_shape_drift_deopt", src)
	})

	t.Run("rehash_putGenericArrAt_nil_gap", func(t *testing.T) {
		src := `
-- Case 1: {1, 2} resized by inserting t[4] = "x" (nil gap at index 3).
local t1 = {1, 2}
t1[4] = "x"
local s1 = 0
for i = 1, 200 do
  s1 = s1 + #t1
end
-- Case 2: dense array + high int hash key migrating into arrGeneric with nil gap on rehash.
local t2 = {1, 2}
t2[4] = "a"
t2.k1 = 10
t2.k2 = 20
t2.k3 = 30
t2[6] = "b"
local s2 = 0
for i = 1, 200 do
  s2 = s2 + #t2
end
-- Case 3: dense array resized via non-adjacent key inside hot loop after OpLenTable warms up.
local t3 = {1, 2}
local s3 = 0
for i = 1, 200 do
  if i == 80 then t3[4] = "x" end
  s3 = s3 + #t3
end
-- Case 4: high int key in hash migrated during rehash when another int key forces growth.
local t4 = {10, 20}
t4[9] = "hi"
t4[10] = "hj"
t4[11] = "hk"
t4[12] = "hl"
local s4 = 0
for i = 1, 200 do
  s4 = s4 + #t4
end
print(#t1, s1, #t2, s2, #t3, s3, #t4, s4)
`
		runLua3WayFull(t, "rehash_putGenericArrAt_nil_gap", src)
	})
}
