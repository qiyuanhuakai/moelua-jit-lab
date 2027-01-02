//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"fmt"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func runTrack4Lua(t *testing.T, jitOn bool, src string) (string, error) {
	t.Helper()
	s := NewTestState()
	s.SetJITEnabled(jitOn)
	defer s.Close()
	p, err := compiler.Compile("@track4", src)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	cl, err := s.Load(p)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	res, err := s.Call(ClosureValue(cl))
	if err != nil {
		return "", err
	}
	if len(res) == 0 {
		return "", nil
	}
	if res[0].IsString() {
		return s.StringData(s.asString(res[0])), nil
	}
	if res[0].IsInt() {
		return fmt.Sprintf("%d", res[0].Int()), nil
	}
	return fmt.Sprintf("%v", res[0]), nil
}

func assertJITMatchesInterp(t *testing.T, name, src string) {
	t.Helper()
	want, wantErr := runTrack4Lua(t, false, src)
	got, gotErr := runTrack4Lua(t, true, src)
	if (wantErr == nil) != (gotErr == nil) {
		t.Fatalf("%s: err mismatch: interp=%v jit=%v", name, wantErr, gotErr)
	}
	if wantErr == nil && got != want {
		t.Fatalf("%s: result mismatch: interp=%q jit=%q", name, want, got)
	}
}

func TestJITFusedSelfLeafSemantics(t *testing.T) {
	// Tests fused OP_SELF + pure-args + leaf CALL (own-slot & proto-val methods),
	// shape mutation bailout, method reassignment bailout, polymorphic receiver bailout,
	// out-of-bounds array bailout, and constant bool/int arg forwarding.
	cases := map[string]string{
		"own_slot_bool_and_mut_swap": `
local obj = {
	a = {true, true, true, true},
	b = {true, true, true, true},
	v = {10, 20, 30, 40},
}
function obj:check(i, j)
	return self.a[i] and self.b[j]
end
function obj:mark(i, j, val)
	self.a[i] = val
	self.b[j] = val
end
function obj:swap(i, j)
	local tmp = self.v[i]
	self.v[i] = self.v[j]
	self.v[j] = tmp
end
function obj:run(n)
	local hits = 0
	for k = 1, n do
		local i = (k % 4) + 1
		local j = ((k + 1) % 4) + 1
		if self:check(i, j) then
			hits = hits + 1
			self:mark(i, j, false)
			self:swap(i, j)
			self:mark(i, j, true)
		end
	end
	-- Mutate method mid-run to verify own-slot closure protoIdx guard bails out cleanly.
	local old_check = self.check
	self.check = function() return false end
	if self:check(1, 2) then hits = hits + 1000 end
	self.check = old_check
	-- Trigger OOB array bailout on swap.
	self:swap(1, 5)
	return hits * 10000 + (self.v[1] or 0) + (self.v[2] or 0) + (self.v[5] or 0)
end
return obj:run(300)
`,
		"proto_val_polymorphic_and_epoch": `
local Base = {}
function Base:get_flag() return self.flag and not self.hold end
function Base:set_flag(v) self.flag = v end
local A = setmetatable({flag = true, hold = false}, {__index = Base})
local B = setmetatable({extra = 1, flag = false, hold = false}, {__index = Base})
local function driver(objs, n)
	local s = 0
	for i = 1, n do
		local o = objs[(i % 2) + 1]
		if o:get_flag() then s = s + 1 end
		o:set_flag(i % 3 == 0)
	end
	return s
end
local r1 = driver({A, B}, 200)
Base.get_flag = function() return true end
local r2 = driver({A, B}, 50)
return r1 * 1000 + r2
`,
	}
	for name, src := range cases {
		assertJITMatchesInterp(t, name, src)
	}
}
