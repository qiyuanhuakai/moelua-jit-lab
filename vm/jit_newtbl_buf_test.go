package vm

import (
	"testing"
)

func TestJITInlineAllocPageUnlinkStress(t *testing.T) {
	// Exercise single-slot free-list exhaustion, last bump slot exhaustion, and
	// multi-page avail-list transitions across small records, 4/8/16-slot external
	// records, 2..5-element arrays (including 5-element same-class as Table), and closures.
	const src = `
local function check(cond, msg)
	if not cond then error(msg) end
end

local function makeSmall(i) return { a = i, b = i + 1 } end
local function makeRec4(i) return { a = i, b = i + 1, c = i + 2, d = i + 3 } end
local function makeRec8(i) return { a = i, b = i, c = i, d = i, e = i, f = i, g = i, h = i } end
local function makeArr2(i) return { i, i + 1 } end
local function makeArr5(i) return { i, i + 1, i + 2, i + 3, i + 4 } end
local function makeClosure(i)
	local x = i
	local y = i + 1
	return function(z) return x + y + z end
end

-- Phase 1: allocate across many pages per class, keeping sparse survivors so
-- sweeping re-links nearly-full pages (1..2 free slots) with nextAvail ~= 0.
local liveS, liveR4, liveR8, liveA2, liveA5, liveC = {}, {}, {}, {}, {}, {}
for i = 1, 5000 do
	local s = makeSmall(i)
	local r4 = makeRec4(i)
	local r8 = makeRec8(i)
	local a2 = makeArr2(i)
	local a5 = makeArr5(i)
	local cl = makeClosure(i)
	if i % 3 ~= 0 then
		liveS[#liveS + 1] = s
		liveR4[#liveR4 + 1] = r4
		liveR8[#liveR8 + 1] = r8
		liveA2[#liveA2 + 1] = a2
		liveA5[#liveA5 + 1] = a5
		liveC[#liveC + 1] = cl
	end
end

collectgarbage("collect")
collectgarbage("collect")

-- Phase 2: allocate heavily while nearly-full pages sit at the head of classAvail,
-- triggering repeated inline head-page unlinks (both free_last and bump_last).
local sum = 0
for round = 1, 8 do
	for i = 1, 2500 do
		local s = makeSmall(i + round)
		local r4 = makeRec4(i + round)
		local r8 = makeRec8(i + round)
		local a2 = makeArr2(i + round)
		local a5 = makeArr5(i + round)
		local cl = makeClosure(i + round)
		sum = sum + s.a + r4.d + r8.h + a2[2] + a5[5] + cl(1)
	end
	collectgarbage("step", 50)
end

-- Phase 3: verify all survivors remained uncorrupted across unlinks and sweeps.
for idx = 1, #liveS do
	local s = liveS[idx]
	local r4 = liveR4[idx]
	local r8 = liveR8[idx]
	local a2 = liveA2[idx]
	local a5 = liveA5[idx]
	local cl = liveC[idx]
	check(s.b == s.a + 1, "small corrupted at " .. idx)
	check(r4.d == r4.a + 3, "rec4 corrupted at " .. idx)
	check(r8.a == r8.h, "rec8 corrupted at " .. idx)
	check(a2[2] == a2[1] + 1, "arr2 corrupted at " .. idx)
	check(a5[5] == a5[1] + 4, "arr5 corrupted at " .. idx)
	check(cl(0) == s.a * 2 + 1, "closure corrupted at " .. idx)
end

-- Phase 4: drop every other survivor and churn again to test re-linking + unlinking.
for idx = 1, #liveS, 2 do
	liveS[idx] = nil
	liveR4[idx] = nil
	liveR8[idx] = nil
	liveA2[idx] = nil
	liveA5[idx] = nil
	liveC[idx] = nil
end
collectgarbage("collect")
for i = 1, 4000 do
	sum = sum + makeSmall(i).b + makeRec4(i).c + makeRec8(i).e + makeArr2(i)[1] + makeArr5(i)[3] + makeClosure(i)(2)
end
collectgarbage("collect")
return tostring(sum)
`
	runLuaStrComparePUC(t, src)
}

func TestJITInlineAllocPageUnlinkMemLimitFallback(t *testing.T) {
	s := NewTestState()
	s.SetJITEnabled(true)
	defer s.Close()
	s.SetMemoryLimit(256 * 1024)
	cl, err := s.LoadChunk([]byte(`
local function mk(i) return { a = i, b = i, c = i, d = i } end
local ok, err = pcall(function()
	local t = {}
	for i = 1, 10000 do t[i] = mk(i) end
end)
assert(not ok, "expected out of memory under memLimit")
assert(string.find(tostring(err), "not enough memory"), "unexpected err: " .. tostring(err))
`), "memlimit")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Call(cl); err != nil {
		t.Fatal(err)
	}
}
