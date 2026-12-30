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
