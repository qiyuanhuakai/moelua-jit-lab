//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm_test

import (
	"testing"
	"unsafe"

	"github.com/yuchanns/moelua/vm"
)

func assertTableICParity(t *testing.T, code string) {
	t.Helper()
	gotOff, _ := runWithAlgFlags(t, code, false, 0)
	gotOn, _ := runWithAlgFlags(t, code, true, 0)
	want := runPUCLua(t, code)
	if gotOff != want || gotOn != want {
		t.Fatalf("parity mismatch:\n  puc=%q\n  off=%q\n  on =%q", want, gotOff, gotOn)
	}
}

func TestJITTableHashIntParity(t *testing.T) {
	code := `
local out = {}
local function emit(...)
  local parts = {}
  for i = 1, select("#", ...) do parts[i] = tostring(select(i, ...)) end
  out[#out + 1] = table.concat(parts, " ")
end

-- 1. Histogram-style integer hash table (includes key 0).
local function hist()
  local h = {}
  local a = 42
  for i = 1, 50000 do
    a = (1664525 * a + 1013904223) & 0xffffffff
    local k = (a >> 17) % 251
    h[k] = (h[k] or 0) + 1
  end
  local c = 0
  for k = 0, 250 do
    c = c + (h[k] or 0) * k
  end
  return c
end
emit("hist", hist())

-- 2. Sparse keys > 4096, negatives, extreme int64, float-eq-int, fractional, NaN.
local t = { n = 16384 }
local keys = { 0, -1, -123456, 5000, 8192, 16383, 1 << 40, math.mininteger, math.maxinteger }
for iter = 1, 200 do
  for idx = 1, #keys do
    local k = keys[idx]
    t[k] = iter * 100 + idx
  end
  if iter % 50 == 0 then
    collectgarbage("step", 200)
  end
end
local sum = 0
for idx = 1, #keys do
  sum = sum + t[keys[idx]]
end
t[1.0] = 777
t[5000.0] = 888
t[-0.0] = 999
t[1.5] = 444
local nan = 0 / 0
emit("ext", sum, t[1], t[5000], t[0], t[1.5], t[nan], t.n)

-- 3. Brent collision chain relocation, chaining, tombstones, nil delete, rehash, mixed string+int keys.
local m = { ["str_a"] = 10, ["str_b"] = 20 }
for i = 1, 2000 do
  local k = i * 37 + 10000
  m[k] = { v = i }
end
for i = 1, 2000, 2 do
  local k = i * 37 + 10000
  m[k] = nil
end
collectgarbage("collect")
for i = 1, 2000, 2 do
  local k = i * 37 + 10000
  m[k] = { v = i * 3 }
end
local total = 0
for i = 1, 2000 do
  local k = i * 37 + 10000
  total = total + m[k].v
end
emit("brent", total, m.str_a, m.str_b)

-- 4. Mixed array + hash table (in-cap nil hole, arrLen, > arrCap hash key).
local mix = { 11, 22, 33, 44 }
mix[10000] = 55
mix[10001] = 66
mix[2] = nil
local msum = 0
for iter = 1, 500 do
  msum = msum + (mix[1] or 0) + (mix[2] or 0) + (mix[3] or 0) + (mix[4] or 0) + (mix[10000] or 0) + (mix[10001] or 0)
end
emit("mix", msum)

-- 5. Metatable __index and __newindex on hash tables (absent nil & tombstone nil MUST trigger __newindex; live nil MUST NOT).
local log_ni, log_idx = 0, 0
local mt = {
  __index = function(_, k)
    log_idx = log_idx + 1
    return -k
  end,
  __newindex = function(tbl, k, v)
    log_ni = log_ni + 1
    rawset(tbl, k, v == nil and -1 or v)
  end,
}
local ht = setmetatable({ [10000] = 42, [10002] = 99 }, mt)
ht[10002] = nil -- live -> nil: must NOT trigger __newindex
for iter = 1, 300 do
  local _ = ht[10000]
  local x = ht[10002] -- tombstone: MUST trigger __index
  local y = ht[10005] -- absent: MUST trigger __index
  if iter == 99 then
    ht[10002] = iter -- tombstone -> integer: MUST trigger __newindex
    ht[10002] = nil  -- restore the tombstone
  elseif iter == 100 then
    ht[10002] = nil -- tombstone -> nil: MUST trigger __newindex
    ht[10007] = nil -- absent -> nil: MUST trigger __newindex
  end
  ht[10000] = iter
  if iter == 1 then
    assert(x == -10002 and y == -10005)
  end
end
emit("meta", ht[10000], ht[10002], ht[10007], log_idx, log_ni)

-- 6. Weak table + GC cycles with hash int keys.
local wk = setmetatable({}, { __mode = "v" })
for i = 1, 1000 do
  wk[i + 10000] = { id = i }
  if i % 50 == 0 then collectgarbage("step", 50) end
end
collectgarbage("collect")
local alive_after = 0
for i = 1, 1000 do if wk[i + 10000] then alive_after = alive_after + 1 end end
emit("weak", alive_after == 0)

return table.concat(out, "|")
`
	assertTableICParity(t, code)
}

func TestJITPolyFieldWalkAndNilAbsentParity(t *testing.T) {
	code := `
local out = {}
local function emit(...)
  local parts = {}
  for i = 1, select("#", ...) do parts[i] = tostring(select(i, ...)) end
  out[#out + 1] = table.concat(parts, " ")
end

local Proto = {}
function Proto:getKey()
  return self.key
end

-- Build 10 distinct shapes (exceeds 1 primary + 4 poly = 5 slots).
local nodes = {}
for i = 1, 10 do
  local n = { key = i, value = i * 10, color = (i % 2 == 0) and "red" or "black" }
  if (i & 1) ~= 0 then n.left = i + 100 end
  if (i & 2) ~= 0 then n.right = i + 200 end
  if (i & 4) ~= 0 then n.parent = i + 300 end
  if (i & 8) ~= 0 then n.extra = i + 400 end
  nodes[i] = setmetatable(n, { __index = Proto })
end

local acc = 0
for iter = 1, 1000 do
  local n = nodes[(iter % 10) + 1]
  acc = acc + n.key + n.value + (n.left or 0) + (n.right or 0) + (n.parent or 0) + (n.extra or 0)
  acc = acc + n:getKey()
  n.value = (n.value % 1000) + 1
  if iter % 100 == 0 then
    collectgarbage("step", 50)
    -- Store fresh GC object across >5 shapes (tests black-table barrier!).
    n.color = { iter = iter }
  end
end
emit("poly", acc, type(nodes[1].color))

-- InsertResult-style nil-absent writes across multiple shapes with proxy metatable.
local IR = {}
local function makeIR(isNew, node, oldVal)
  local o = {
    is_new_entry = isNew,
    new_node = node,
    old_value = oldVal,
  }
  return setmetatable(o, { __index = IR })
end
local irSum = 0
for i = 1, 5000 do
  local r
  if i % 2 == 0 then
    r = makeIR(true, i, nil)
    irSum = irSum + r.new_node
  else
    r = makeIR(false, nil, i)
    irSum = irSum + r.old_value
  end
end
emit("ir", irSum)

-- Nil-absent & nil-slot writes MUST still trigger __newindex!
local niHits = 0
local niMT = {
  __newindex = function(tbl, k, v)
    niHits = niHits + 1
    rawset(tbl, k, v == nil and "set" or v)
  end,
}
local objs = {}
for i = 1, 8 do
  local o = { a = i }
  if (i & 1) ~= 0 then o.b = i end
  if (i & 2) ~= 0 then o.c = i end
  if (i & 4) ~= 0 then o.d = i end
  objs[i] = setmetatable(o, niMT)
end
for iter = 1, 200 do
  local o = objs[(iter % 8) + 1]
  o.missing = nil
end
emit("ni", niHits)

-- Poisoned proxy metatable: mutating proxy metatable adds __newindex.
local proxyMT = { __index = Proto }
local p1 = setmetatable({ a = 1, b = 2, c = 3 }, proxyMT)
local p2 = setmetatable({ a = 1, d = 2, e = 3 }, proxyMT)
local p3 = setmetatable({ a = 1, f = 2, g = 3 }, proxyMT)
local p4 = setmetatable({ a = 1, h = 2, i = 3 }, proxyMT)
local p5 = setmetatable({ a = 1, j = 2, k = 3 }, proxyMT)
local p6 = setmetatable({ a = 1, l = 2, m = 3 }, proxyMT)
local ps = { p1, p2, p3, p4, p5, p6 }
local poisonHits = 0
for iter = 1, 400 do
  local p = ps[(iter % 6) + 1]
  p.zzz = nil
  if iter == 200 then
    proxyMT.__newindex = function() poisonHits = poisonHits + 1 end
  end
end
emit("poison", poisonHits)

return table.concat(out, "|")
`
	assertTableICParity(t, code)
}

func TestJITSetFieldGrowSlots2To4Parity(t *testing.T) {
	code := `
local objs = {}
for i = 1, 5000 do
  local o = {}
  o.a = i
  o.b = i * 1.5
  o.c = { v = i } -- slot 2 triggers inlineSlots[2] -> external[4]
  if i % 2 == 0 then
    o.d = "s" .. (i % 7) -- slot 3 fits inside newly grown [4]
  end
  objs[i] = o
  if i % 250 == 0 then
    collectgarbage("step", 100)
  end
end
collectgarbage("collect")
local s1, s2 = 0, 0
for i = 1, 5000 do
  local o = objs[i]
  s1 = s1 + o.a + o.c.v
  s2 = s2 + o.b
  assert(o.c.v == i)
  if i % 2 == 0 then
    assert(o.d == "s" .. (i % 7))
  else
    assert(o.d == nil)
  end
end
local cnt = 0
for k, v in pairs(objs[4]) do cnt = cnt + 1 end
return s1 .. "," .. math.floor(s2) .. "," .. cnt
`
	assertTableICParity(t, code)
}

func TestJITSetFieldGrowSlotsExtParity(t *testing.T) {
	code := `
local objs = {}
for i = 1, 1500 do
  local o = {}
  o.f01 = i
  o.f02 = i + 1
  o.f03 = { v = i } -- 2 -> 4
  o.f04 = i * 2
  o.f05 = i + 3     -- 4 -> 8
  o.f06 = i + 4
  o.f07 = i + 5
  o.f08 = i + 6
  o.f09 = i + 7     -- 8 -> 16
  o.f10 = i + 8
  o.f11 = i + 9
  o.f12 = i + 10
  o.f13 = i + 11
  o.f14 = i + 12
  o.f15 = i + 13
  o.f16 = i + 14
  o.f17 = i + 15    -- 16 -> 32
  o.f18 = i + 16
  o.f19 = i + 17
  if i % 3 == 0 then
    o.f20 = "s" .. (i % 5)
  end
  objs[i] = o
  if i % 100 == 0 then
    collectgarbage("step", 150)
  end
end
collectgarbage("collect")
local sum = 0
for i = 1, 1500 do
  local o = objs[i]
  sum = sum + o.f01 + o.f03.v + o.f05 + o.f09 + o.f17 + o.f19
  if i % 3 == 0 then
    assert(o.f20 == "s" .. (i % 5))
  else
    assert(o.f20 == nil)
  end
end
local cnt = 0
for k, v in pairs(objs[3]) do cnt = cnt + 1 end
return sum .. "," .. cnt
`
	assertTableICParity(t, code)
}

func TestJITTableICDebugHookParity(t *testing.T) {
	code := `
local function work()
  local h = {}
  for i = 1, 500 do
    local k = (i * 13) % 41
    h[k] = (h[k] or 0) + i
  end
  local s = 0
  for k = 0, 40 do s = s + (h[k] or 0) end
  local objs = {}
  for i = 1, 8 do
    local o = { k = i, v = i }
    if (i & 1) ~= 0 then o.x = i end
    if (i & 2) ~= 0 then o.y = i end
    if (i & 4) ~= 0 then o.z = i end
    objs[i] = o
  end
  for i = 1, 200 do
    local o = objs[(i % 8) + 1]
    s = s + o.k + o.v + (o.x or 0) + (o.y or 0) + (o.z or 0)
    o.v = o.v + 1
  end
  return s
end
local r1 = work()
local ticks = 0
debug.sethook(function() ticks = ticks + 1 end, "", 500)
local r2 = work()
debug.sethook()
return r1 .. "," .. r2 .. "," .. tostring(r1 == r2) .. "," .. tostring(ticks > 0)
`
	assertTableICParity(t, code)
}

func TestJITTableHashIntDictGenNoRegression(t *testing.T) {
	code := `
local function st(t, k, v) t[k] = v end
local warm = { [10000] = 1, [10001] = 2 }
for i = 1, 2000 do st(warm, 10001, i) end
for _, name in ipairs({"a", "b", "c", "d", "e", "f", "g", "h", "x", "y", "z", "target"}) do
  for p = 20000, 20040 do
    local ev = {
      [10000]=1, [10001]=2, [10002]=3, [10003]=4, [10004]=5,
      [10005]=6, [10006]=7, [10007]=8, [10008]=9,
      dummy=1,
    }
    ev[name] = 111
    local g2 = load("return function() return " .. name .. " end", "g", "t", ev)()
    for i = 1, 200 do local _ = g2() end
    rawset(ev, "dummy", nil)
    st(ev, 10000, nil)
    st(ev, 10001, nil)
    assert(g2() == 111)
    assert(g2() == 111)
    rawset(ev, name, nil)
    st(ev, p, 777777)
    local r = g2()
    if r ~= nil then
      return "STALE:" .. name .. ":" .. p .. ":" .. tostring(r)
    end
  end
end
return "ok"
`
	assertTableICParity(t, code)
}

func TestJITSetTabUpOwnSlotParity(t *testing.T) {
	code := `
local maker = function(u)
  return function(x)
    u.x = u.x + x
    return u.x
  end
end
local q = {}
local total = 0
for k = 1, 4000 do
  local f = maker({ x = k % 99 })
  q[k % 100 + 1] = f
  total = total + f(k % 7)
end
for i = 1, #q do
  total = total + q[i](i)
end
-- GC write barrier test: store newly allocated table into black upvalue table via OP_SETTABUP.
local holder = { ref = { v = 0 } }
local setRef = function(t) holder.ref = t end
collectgarbage("collect")
for i = 1, 1000 do
  setRef({ v = i })
  if i % 50 == 0 then collectgarbage("step", 50) end
end
collectgarbage("collect")
-- __newindex must still fire when own slot becomes nil!
local niHits = 0
local mu = setmetatable({ x = 1 }, { __newindex = function() niHits = niHits + 1 end })
local setM = function(v) mu.x = v end
for i = 1, 500 do setM(i) end
mu.x = nil
for i = 1, 200 do setM(i) end
return total .. "|" .. holder.ref.v .. "|" .. niHits .. "|" .. tostring(mu.x)
`
	assertTableICParity(t, code)
}

func TestJITGetFieldDictEnvSlotParity(t *testing.T) {
	code := `
-- 1. Dict-mode stdlib tables (string, math) hot GETFIELD + native call hints.
local s = string.rep("AbCd/123/", 400)
local acc = 0
for i = 1, #s - 1 do
  local a = string.byte(string.sub(s, i, i))
  local b = string.byte(s, i + 1)
  acc = acc + math.floor((a * 3 + b) / 4)
end

-- 2. User dict table (forced into dict mode via long key): in-place update, rehash, nil + setmetatable AFTER warm!
local d = {}
d[string.rep("long_key_", 10)] = 1
d.x = 10
d.y = 20
local function getX(t) return t.x end
local sumD = 0
for i = 1, 2000 do
  sumD = sumD + getX(d)
  if i == 500 then d.x = 30 end
  if i == 1000 then
    -- Trigger rehash / dictGen bump.
    for k = 1, 64 do d["k" .. k] = k end
    d.x = 40
  end
  if i == 1500 then
    -- Attach __index metatable AFTER icEnvSlot was warmed with noMeta, then delete d.x!
    setmetatable(d, { __index = function(_, k) return k == "x" and 77 or 0 end })
    d.x = nil
  end
end

-- 3. Dict-mode OP_SELF + method replacement.
local obj = {}
obj[string.rep("force_dict_", 8)] = true
obj.v = 7
function obj:calc(k) return self.v + k end
local sumSelf = 0
for i = 1, 1000 do
  sumSelf = sumSelf + obj:calc(i % 5)
  if i == 500 then
    function obj:calc(k) return self.v * 2 + k end
  end
end

return acc .. "|" .. sumD .. "|" .. sumSelf
`
	assertTableICParity(t, code)
}

func TestJITTableICStateSize(t *testing.T) {
	if sz := unsafe.Sizeof(vm.State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d > 880", sz)
	}
}
