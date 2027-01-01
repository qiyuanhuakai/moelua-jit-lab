//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/bytecode"
)

func TestBuildJumpTargetsAndMatchPreShapedNewTable(t *testing.T) {
	// Ensure matchPreShapedNewTable respects jump targets and nil constants.
	mkABC := func(op bytecode.OpCode, a, b, c int, k bool) bytecode.Instruction {
		var kb uint32
		if k {
			kb = 1
		}
		return bytecode.Instruction(uint32(op) | uint32(a)<<bytecode.PosA | kb<<bytecode.PosK | uint32(b)<<bytecode.PosB | uint32(c)<<bytecode.PosC)
	}
	p := &bytecode.Proto{
		Code: []bytecode.Instruction{
			mkABC(bytecode.OP_NEWTABLE, 0, 1, 0, false),
			bytecode.Instruction(uint32(bytecode.OP_EXTRAARG)),
			mkABC(bytecode.OP_SETFIELD, 0, 0, 0, true), // k[0] = 7 (non-nil)
			mkABC(bytecode.OP_SETFIELD, 0, 1, 1, true), // k[1] = nil -> must stop here
			mkABC(bytecode.OP_RETURN0, 0, 0, 0, false),
		},
	}
	bp := &boundProto{
		proto:   p,
		consts:  []Value{IntValue(7), NilValue()},
		icSlots: []int32{-1, -1, 0, 1, -1},
		ic:      make([]ICEntry, 2),
	}
	jt := buildJumpTargets(p.Code)
	nFields, _, _, ok := matchPreShapedNewTable(bp, jt, 0, 0)
	if !ok || nFields != 1 {
		t.Fatalf("expected nFields=1 ok=true, got nFields=%d ok=%v", nFields, ok)
	}
	// Mark pc=2 as a jump target -> must refuse to fuse.
	jt[2] = true
	if nFields, _, _, ok := matchPreShapedNewTable(bp, jt, 0, 0); ok || nFields != 0 {
		t.Fatalf("expected refusal on jump target at pc=2, got nFields=%d ok=%v", nFields, ok)
	}
}

func TestJITPreShapedNewTableParityAndGC(t *testing.T) {
	pucPath := `D:\moeluajitlab\work35\lua55.exe`
	hasPUC := false
	if _, err := os.Stat(pucPath); err == nil {
		hasPUC = true
	}
	cases := []struct {
		name string
		src  string
	}{
		{"nested_call_distinct_shapes", `
			local function alloc(n) return {n = n} end
			local function outer(i)
				local t = {value = i}
				local a = alloc(i)
				return a.n, t.value
			end
			for i = 1, 1000 do
				local a, b = outer(i)
				assert(a == i and b == i)
			end
			return "ok"
		`},
		{"inline_1_and_2_fields", `
			local s = 0
			local acc = {}
			for i = 1, 5000 do
				local a = {x = i}
				local b = {x = i, y = i * 2}
				acc[i % 64 + 1] = b
				s = s + a.x + b.y
			end
			local t = 0
			for i = 1, 64 do t = t + acc[i].x + acc[i].y end
			return string.format("%d|%d", s, t)
		`},
		{"ext_3_and_4_fields_gc_refs", `
			local acc = {}
			local s = 0
			for i = 1, 4000 do
				local tag = (i % 2 == 0) and "even" or "odd"
				local o3 = {a = i, b = i + 1, c = tag}
				local o4 = {a = i, b = 1.5, c = o3, d = true}
				acc[i % 32 + 1] = o4
				if i % 500 == 0 then collectgarbage("step", 2) end
				s = s + o3.a + o4.c.b
			end
			local n = 0
			for i = 1, 32 do
				local o = acc[i]
				n = n + o.a + o.c.a + (#o.c.c) + (o.d and 1 or 0)
			end
			return string.format("%d|%d", s, n)
		`},
		{"nil_field_absent_and_dup_key", `
			local function mk(v)
				return {x = 1, y = v}
			end
			local a = mk(2)
			local b = mk(nil)
			local c = mk(3)
			local cntb = 0
			for _ in pairs(b) do cntb = cntb + 1 end
			local d = {x = 10, x = 20}
			local cntd = 0
			for _ in pairs(d) do cntd = cntd + 1 end
			local f = function(m)
				local s = 0
				for i = 1, 200 do
					local o = {x = i, y = (i % m == 0) and nil or i}
					if o.y ~= nil then s = s + o.y end
					local k = 0
					for _ in pairs(o) do k = k + 1 end
					s = s + k
				end
				return s
			end
			return string.format("%d|%d|%d|%d|%d|%d|%d", a.x+a.y, b.x, cntb, c.y, d.x, cntd, f(3))
		`},
		{"gc_sweep_and_rewarm", `
			local function make(i)
				return {x = i, y = i + 2, z = i + 4}
			end
			local s = 0
			for i = 1, 1000 do
				local o = make(i)
				s = s + o.x + o.y + o.z
			end
			collectgarbage("collect")
			collectgarbage("collect")
			for i = 1, 1000 do
				local o = make(i)
				s = s + o.x + o.y + o.z
			end
			return tostring(s)
		`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sOff, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatalf("NewStateWithLibs(off): %v", err)
			}
			defer sOff.Close()
			sOff.SetJITEnabled(false)
			resOff := runAllocSortLua(t, sOff, tc.src)
			off := sOff.FormatValue(resOff[0])

			sOn, err := NewStateWithLibs(LibBase|LibMath|LibTable|LibString, true, 0, nil)
			if err != nil {
				t.Fatalf("NewStateWithLibs(on): %v", err)
			}
			defer sOn.Close()
			sOn.SetJITEnabled(true)
			resOn := runAllocSortLua(t, sOn, tc.src)
			on := sOn.FormatValue(resOn[0])

			if off != on {
				t.Fatalf("mismatch off=%q on=%q", off, on)
			}
			if hasPUC {
				cmd := exec.Command(pucPath, "-e", "print((function() "+tc.src+" end)())")
				out, err := cmd.CombinedOutput()
				if err != nil {
					t.Fatalf("PUC error: %v\n%s", err, out)
				}
				puc := strings.TrimSpace(string(out))
				if on != puc {
					t.Fatalf("PUC mismatch puc=%q jit=%q", puc, on)
				}
			}
		})
	}
}
