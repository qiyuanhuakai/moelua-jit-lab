//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import "testing"

func TestJITPredSearchParity(t *testing.T) {
	code := `
local out = {}
local function emit(tag, v) out[#out + 1] = tag .. "=" .. tostring(v) end

local function makeVec(items)
  return { first_idx = 1, last_idx = #items + 1, storage = items }
end

local function has_some_field(self, fn)
  for i = self.first_idx, self.last_idx - 1 do
    if fn(self.storage[i]) then
      return true
    end
  end
  return false
end

local function has_some_direct(arr, fn)
  for i = 1, #arr do
    if fn(arr[i]) then
      return true
    end
  end
  return false
end

-- 1. Plain table identity (hit / miss)
local t1, t2, t3, t4 = {id=1}, {id=2}, {id=3}, {id=4}
local vtbl = makeVec({t1, t2, t3})
for rep = 1, 20 do
  local r1 = has_some_field(vtbl, function(e) return e == t2 end)
  local r2 = has_some_field(vtbl, function(e) return t4 == e end)
  local r3 = has_some_direct(vtbl.storage, function(e) return e == t3 end)
  if rep == 20 then emit("tbl", tostring(r1)..","..tostring(r2)..","..tostring(r3)) end
end

-- 2. Pure __index proxy metatable (no __eq)
local P = { tag = "P" }
local mtProxy = { __index = P }
local p1 = setmetatable({id=1}, mtProxy)
local p2 = setmetatable({id=2}, mtProxy)
local p3 = setmetatable({id=3}, mtProxy)
local vp = makeVec({p1, p2})
for rep = 1, 20 do
  local r1 = has_some_field(vp, function(e) return e == p2 end)
  local r2 = has_some_field(vp, function(e) return e == p3 end)
  if rep == 20 then emit("proxy", tostring(r1)..","..tostring(r2)) end
end

-- 3. Metatable WITH __eq (must fall back!)
local mtEq = { __eq = function(a, b) return a.k == b.k end }
local e1 = setmetatable({k=10}, mtEq)
local e2 = setmetatable({k=20}, mtEq)
local e3 = setmetatable({k=10}, mtEq)
local ve = makeVec({e1, e2})
for rep = 1, 20 do
  local r1 = has_some_field(ve, function(e) return e == e3 end)
  if rep == 20 then emit("eq_meta", tostring(r1)) end
end

-- 4. Mixed: plain target table, element WITH __eq (must fall back!)
local plain = {k=10}
local mtEqPlain = { __eq = function(a, b) return true end }
local withEq = setmetatable({k=99}, mtEqPlain)
local vmix = makeVec({t1, withEq})
for rep = 1, 20 do
  local r1 = has_some_field(vmix, function(e) return e == plain end)
  if rep == 20 then emit("elem_eq", tostring(r1)) end
end

-- 5. Integer search + float 1.0 == 1 fallback!
local vint = makeVec({10, 20, 30, 40})
local vflt = makeVec({2, 3, 1.0, 5})
for rep = 1, 20 do
  local r1 = has_some_field(vint, function(e) return e == 30 end)
  local r2 = has_some_field(vint, function(e) return e == 99 end)
  local target1 = 1
  local r3 = has_some_field(vflt, function(e) return e == target1 end)
  if rep == 20 then emit("int", tostring(r1)..","..tostring(r2)..","..tostring(r3)) end
end

-- 6. Float/NaN/-0.0 fallback!
local nan = 0.0 / 0.0
local vnan = makeVec({1.5, nan, 2.5})
local vz = makeVec({1.0, -0.0, 2.0})
for rep = 1, 20 do
  local r1 = has_some_field(vnan, function(e) return e == nan end)
  local r2 = has_some_field(vz, function(e) return e == 0.0 end)
  if rep == 20 then emit("flt", tostring(r1)..","..tostring(r2)) end
end

-- 7. Strings (short & long) fallback!
local longA = string.rep("a", 64)
local longB = string.rep("a", 64) .. ""
local vstr = makeVec({"hi", longA})
for rep = 1, 20 do
  local r1 = has_some_field(vstr, function(e) return e == "hi" end)
  local r2 = has_some_field(vstr, function(e) return e == longB end)
  if rep == 20 then emit("str", tostring(r1)..","..tostring(r2)) end
end

-- 8. Bool / empty / OOB / mutated open upvalue
local vbool = makeVec({false, false, true})
local vempty = { first_idx = 1, last_idx = 1, storage = {} }
local voob = { first_idx = 1, last_idx = 10, storage = {t1, t2} }
local dyn = t1
local predOpen = function(e) return e == dyn end
for rep = 1, 20 do
  local r1 = has_some_field(vbool, function(e) return e == true end)
  local r2 = has_some_field(vempty, function(e) return e == t1 end)
  local r3 = has_some_field(voob, function(e) return e == t4 end)
  dyn = (rep % 2 == 0) and t2 or t4
  local r4 = has_some_field(vtbl, predOpen)
  if rep == 20 then emit("misc", tostring(r1)..","..tostring(r2)..","..tostring(r3)..","..tostring(r4)) end
end

-- 9. Side-effecting / non-eq predicate must NOT be hijacked
local calls = 0
local rSide = has_some_field(vint, function(e) calls = calls + 1; return e == 30 end)
emit("side", tostring(rSide)..","..tostring(calls))

-- 10. Poll boundary (> 70000 elements)
local big = {}
for i = 1, 70000 do big[i] = t1 end
big[69999] = t3
local vbig = makeVec(big)
local rb1 = has_some_field(vbig, function(e) return e == t3 end)
local rb2 = has_some_field(vbig, function(e) return e == t4 end)
emit("big", tostring(rb1)..","..tostring(rb2))

return table.concat(out, "|")
`
	assertTableICParity(t, code)
}
