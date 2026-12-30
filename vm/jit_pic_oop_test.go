//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"strings"
	"testing"
)

func TestJITPICOOPUnrolledParity(t *testing.T) {
	src := `
local out = {}
local function add(v) out[#out+1] = tostring(v) end

-- 1. Polymorphic OP_SELF across 2, 3, 4, and 5 distinct shapes (inline poly[0], poly[1], loop, walk).
local protos = {}
for i = 1, 5 do
  local mt = {}
  mt.__index = mt
  mt.id = i
  function mt:compute(v)
    return v + self.x * self.id
  end
  protos[i] = mt
end
local function makeObj(kind, x)
  local t = { x = x }
  if kind == 2 then t.a = 1
  elseif kind == 3 then t.b = 2; t.c = 3
  elseif kind == 4 then t.d = 4; t.e = 5; t.f = 6
  elseif kind == 5 then t.g = 7; t.h = 8; t.k = 9; t.m = 10
  end
  return setmetatable(t, protos[kind])
end
local function callSelf(o, v) return o:compute(v) end
local function getX(o) return o.x end
local function setX(o, v) o.x = v end

local objs2 = { makeObj(1, 10), makeObj(2, 20) }
local objs3 = { makeObj(1, 10), makeObj(2, 20), makeObj(3, 30) }
local objs5 = { makeObj(1, 1), makeObj(2, 2), makeObj(3, 3), makeObj(4, 4), makeObj(5, 5) }

local acc = 0
for i = 1, 200 do
  local o2 = objs2[(i % 2) + 1]
  acc = acc + callSelf(o2, i) + getX(o2)
  setX(o2, i)
end
add(acc)

acc = 0
for i = 1, 200 do
  local o3 = objs3[(i % 3) + 1]
  acc = acc + callSelf(o3, i) + getX(o3)
  setX(o3, i * 2)
end
add(acc)

acc = 0
for i = 1, 200 do
  local o5 = objs5[(i % 5) + 1]
  acc = acc + callSelf(o5, i) + getX(o5)
  setX(o5, i * 3)
end
add(acc)

-- 2. Nil-slot overwrite & protoEpoch invalidation on polymorphic sites.
local oA, oB = objs2[1], objs2[2]
oA.x = nil
oB.x = nil
protos[1].x = 111
protos[2].x = 222
add(getX(oA))
add(getX(oB))
setX(oA, 333)
setX(oB, 444)
add(getX(oA))
add(getX(oB))
setX(oA, nil)
add(getX(oA))

-- 3. Metatable method replacement invalidates icProtoVal across all poly entries.
protos[2].compute = function(self, v) return v * 10 + self.x end
add(callSelf(oA, 5))
add(callSelf(oB, 5))

return table.concat(out, "|")
`
	runLuaComparePUC(t, "pic_oop", strings.TrimSpace(src))
}

func TestJITTailCallAndIndirectCallParity(t *testing.T) {
	src := `
local out = {}
local function add(v) out[#out+1] = tostring(v) end

-- Fixed-arg tail calls nargs=0..5 (unrolled 0..4, loop 5), missing params, extra args.
local function f0() return 42 end
local function f1(a, b) return (a or -1) * 10 + (b or -2) end
local function f4(a, b, c, d, e) return a + b*2 + c*3 + d*4 + (e or 99) end
local function f5(a, b, c, d, e) return a + b + c + d + e end

local function tc0() return f0() end
local function tc1(a) return f1(a) end
local function tc1_extra(a, b, c) return f1(a, b, c) end
local function tc4(a, b, c, d) return f4(d, c, b, a) end
local function tc5(a, b, c, d, e) return f5(e, d, c, b, a) end
local function countdown(n, acc)
  if n == 0 then return acc end
  return countdown(n - 1, acc + n)
end

for i = 1, 80 do
  add(tc0())
  add(tc1(i))
  add(tc1_extra(i, i + 1, i + 2))
  add(tc4(i, i + 1, i + 2, i + 3))
  add(tc5(i, i + 1, i + 2, i + 3, i + 4))
end
add(countdown(500, 0))

-- Indirect closure calls sharing a single proto with distinct upvalues.
local handlers = {}
for t = 1, 6 do
  local k = t
  handlers[t] = function(x) return (x * k + t) % 131071 end
end
local x, total = 37, 0
for i = 1, 5000 do
  x = handlers[(x + i) % 6 + 1](x)
  total = total + x
end
add(total)

return table.concat(out, "|")
`
	runLuaComparePUC(t, "tailcall_indirect", strings.TrimSpace(src))
}
