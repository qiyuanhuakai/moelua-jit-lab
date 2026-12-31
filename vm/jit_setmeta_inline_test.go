package vm

import (
	"testing"
)

func TestJITSetMetaInlineBlackAndGCSurvival(t *testing.T) {
	const src = `
local Proto = { tag = "ok" }
function Proto:get() return self.v .. ":" .. self.tag end

local function makeTail(v)
	local obj = { v = v }
	return setmetatable(obj, { __index = Proto })
end

local function makeCall(v)
	local obj = { v = v }
	local r = setmetatable(obj, { __index = Proto })
	return r
end

local function makeCallDiscard(v)
	local obj = { v = v }
	setmetatable(obj, { __index = Proto })
	return obj
end

-- Subclass replacement (replacing pure {__index = Parent} with {__index = Child}).
local Child = setmetatable({ tag = "child" }, { __index = Proto })
local function makeChild(v)
	return setmetatable(makeTail(v), { __index = Child })
end

-- Warm up JIT and inline caches.
for i = 1, 200 do
	assert(makeTail(i):get() == i .. ":ok")
	assert(makeCall(i):get() == i .. ":ok")
	assert(makeCallDiscard(i):get() == i .. ":ok")
	assert(makeChild(i):get() == i .. ":child")
end

-- Force tables black during incremental GC, then attach fresh metatables.
collectgarbage("restart")
collectgarbage("param", "pause", 100)
collectgarbage("param", "stepmul", 100)

local kept = {}
for i = 1, 2000 do
	local a = { v = i }
	local b = { v = i }
	local c = { v = i }
	-- Encourage incremental GC marking cycles to color a/b/c black before setmetatable.
	if i % 16 == 0 then
		collectgarbage("step", 2)
	end
	local function attachTail(x) return setmetatable(x, { __index = Proto }) end
	local function attachCall(x) local r = setmetatable(x, { __index = Proto }); return r end
	local function attachSub(x) return setmetatable(x, { __index = Child }) end
	attachTail(a)
	attachCall(b)
	attachSub(attachTail(c))
	kept[#kept + 1] = a
	kept[#kept + 1] = b
	kept[#kept + 1] = c
	if i % 64 == 0 then
		-- Drop garbage and churn allocations to trigger multiple full sweeps.
		local tmp = {}
		for j = 1, 64 do
			tmp[j] = makeTail(j)
		end
		assert(tmp[64]:get() == "64:ok")
	end
end

collectgarbage("collect")
for i = 1, 2000 do
	local idx = (i - 1) * 3
	assert(kept[idx + 1]:get() == i .. ":ok", "tail lost meta at " .. i)
	assert(kept[idx + 2]:get() == i .. ":ok", "call lost meta at " .. i)
	assert(kept[idx + 3]:get() == i .. ":child", "sub lost meta at " .. i)
end

-- Verify __metatable protection, nil clear, __gc registration, and setmetatable replacement.
local pmt = { __metatable = "locked", __index = Proto }
local pt = setmetatable({ v = 1 }, pmt)
local ok, err = pcall(function() return setmetatable(pt, { __index = Proto }) end)
assert(not ok and string.find(tostring(err), "protected"), "expected protected error")

local ct = makeTail(42)
assert(ct:get() == "42:ok")
assert(setmetatable(ct, nil) == ct)
assert(getmetatable(ct) == nil)
assert(ct.tag == nil)

local gcCount = 0
local function makeGC(v)
	local obj = { v = v }
	return setmetatable(obj, { __gc = function() gcCount = gcCount + 1 end })
end
for i = 1, 50 do
	makeGC(i)
end
collectgarbage("collect")
collectgarbage("collect")
assert(gcCount == 50, "expected 50 finalizers, got " .. gcCount)

local origSM = setmetatable
setmetatable = function(x, mt) return origSM({ v = "replaced" }, mt) end
local rep = makeTail(99)
setmetatable = origSM
assert(rep.v == "replaced" and rep:get() == "replaced:ok", "setmetatable replacement failed")

return "PASS"
`
	runLuaStrComparePUC(t, src)
}

func TestICTailSetMetaKeepsLiveShapesAndCollectsDeadProto(t *testing.T) {
	s := NewTestState()
	s.SetJITEnabled(true)
	defer s.Close()

	// Warm constructor with live prototype; verify icTailSetMeta survives non-emergency GC.
	cl, err := s.LoadChunk([]byte(`
ProtoAlive = { m = function(self) return self.x end }
function MakeAlive(x)
	local obj = { x = x, y = 2 }
	return setmetatable(obj, { __index = ProtoAlive })
end
for i = 1, 500 do
	assert(MakeAlive(i):m() == i)
end
`), "test")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Call(cl); err != nil {
		t.Fatal(err)
	}
	s.CollectFull()

	found := false
	for idx := 1; idx < len(s.protos); idx++ {
		bp := s.protos[idx]
		if bp == nil {
			continue
		}
		for i := range bp.ic {
			if bp.ic[i].kind == icTailSetMeta {
				found = true
				break
			}
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatalf("expected icTailSetMeta to survive non-emergency CollectFull when proto is live")
	}

	// Drop prototype and constructor; verify weak reference allows collection.
	cl2, err := s.LoadChunk([]byte(`
local weak = setmetatable({ ProtoAlive }, { __mode = "v" })
ProtoAlive = nil
MakeAlive = nil
collectgarbage("collect")
collectgarbage("collect")
assert(weak[1] == nil, "dead prototype was retained by icTailSetMeta")
`), "test2")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Call(cl2); err != nil {
		t.Fatal(err)
	}
}
