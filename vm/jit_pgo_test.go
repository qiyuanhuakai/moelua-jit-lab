//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/yuchanns/moelua/bytecode"
)

func runPGOLua(t *testing.T, s *State, src, name string) []Value {
	t.Helper()
	cl, err := s.loadChunkString(src, name, "t", NilValue(), false, false)
	if err != nil {
		t.Fatalf("compile %s failed: %v", name, err)
	}
	vals, err := s.Call(cl)
	if err != nil {
		t.Fatalf("exec %s failed: %v", name, err)
	}
	return vals
}

func TestPGOStateSizeBound(t *testing.T) {
	if sz := unsafe.Sizeof(State{}); sz > 880 {
		t.Fatalf("sizeof(vm.State) = %d, exceeds 880 byte bound", sz)
	}
}

func TestPGOProtoHashNormalized(t *testing.T) {
	s, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	clA, err := s.loadChunkString("local alpha = 1\nfor i = 1, 10 do alpha = alpha + i end\nreturn alpha", "@file_a.lua", "t", NilValue(), false, false)
	if err != nil {
		t.Fatal(err)
	}
	clB, err := s.loadChunkString("\n\n\nlocal renamed = 1\nfor idx = 1, 10 do\n  renamed = renamed + idx\nend\nreturn renamed", "@completely_different.lua", "t", NilValue(), false, false)
	if err != nil {
		t.Fatal(err)
	}
	clC, err := s.loadChunkString("local alpha = 2\nfor i = 1, 10 do alpha = alpha + i end\nreturn alpha", "@file_a.lua", "t", NilValue(), false, false)
	if err != nil {
		t.Fatal(err)
	}
	hA := pgoProtoHash(s.boundProtoOf(s.asClosure(clA)).proto)
	hB := pgoProtoHash(s.boundProtoOf(s.asClosure(clB)).proto)
	hC := pgoProtoHash(s.boundProtoOf(s.asClosure(clC)).proto)
	if hA != hB {
		t.Fatalf("normalized hash differed across rename/lines/source: %s vs %s", hA, hB)
	}
	if hA == hC {
		t.Fatalf("normalized hash collided on distinct constant: %s", hA)
	}
}

func TestPGORoundTripAndEnvHooks(t *testing.T) {
	const src = `
		local sqrt = math.sqrt
		local a = {}
		for i = 1, 2000 do a[i] = i * 1.5 end
		local s = 0.0
		for rep = 1, 20 do
			for i = 1, #a do
				s = s + sqrt(a[i])
			end
		end
		return s
	`
	train, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	train.SetJITEnabled(true)
	if !train.JITEnabled() {
		train.Close()
		t.Skip("JIT unavailable")
	}
	train.EnablePGOTracking()
	wantVals := runPGOLua(t, train, src, "@train.lua")
	data, err := train.ExportPGOProfile()
	if err != nil {
		train.Close()
		t.Fatalf("ExportPGOProfile: %v", err)
	}
	snap := train.SnapshotPGOProfile()
	train.Close()

	if len(snap.Protos) == 0 {
		t.Fatalf("expected non-empty PGO profile after training run")
	}

	// 1. Fresh State via ImportPGOProfile.
	s1, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s1.Close()
	if err := s1.ImportPGOProfile(data); err != nil {
		t.Fatalf("ImportPGOProfile: %v", err)
	}
	s1.SetJITEnabled(true)
	got1 := runPGOLua(t, s1, src, "@fresh_import.lua")
	if got1[0] != wantVals[0] {
		t.Fatalf("import result mismatch: got=%v want=%v", got1[0], wantVals[0])
	}

	// 2. Fresh State via in-process LoadPGOProfile.
	s2, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	s2.LoadPGOProfile(snap)
	s2.SetJITEnabled(true)
	got2 := runPGOLua(t, s2, src, "@fresh_snap.lua")
	if got2[0] != wantVals[0] {
		t.Fatalf("snapshot result mismatch: got=%v want=%v", got2[0], wantVals[0])
	}

	// 3. Env hooks MOELUA_JIT_PGO_SAVE / MOELUA_JIT_PGO_LOAD.
	pgoPath := filepath.Join(t.TempDir(), "profile.json")
	t.Setenv("MOELUA_JIT_PGO_SAVE", pgoPath)
	t.Setenv("MOELUA_JIT_PGO_LOAD", "")
	sSave, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	sSave.SetJITEnabled(true)
	runPGOLua(t, sSave, src, "@env_save.lua")
	sSave.Close()

	savedBytes, err := os.ReadFile(pgoPath)
	if err != nil {
		t.Fatalf("expected PGO file saved at %s: %v", pgoPath, err)
	}
	if _, err := DecodePGOProfile(savedBytes); err != nil {
		t.Fatalf("saved PGO file invalid: %v", err)
	}

	t.Setenv("MOELUA_JIT_PGO_SAVE", "")
	t.Setenv("MOELUA_JIT_PGO_LOAD", pgoPath)
	sLoad, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	sLoad.SetJITEnabled(true)
	if sLoad.jit == nil || sLoad.jit.pgo == nil || len(sLoad.jit.pgo.Protos) == 0 {
		sLoad.Close()
		t.Fatalf("expected MOELUA_JIT_PGO_LOAD to populate s.jit.pgo")
	}
	got3 := runPGOLua(t, sLoad, src, "@env_load.lua")
	sLoad.Close()
	if got3[0] != wantVals[0] {
		t.Fatalf("env load mismatch: got=%v want=%v", got3[0], wantVals[0])
	}
}

func TestPGORejectsCorruptProfilesAndGuardsPoisonedHints(t *testing.T) {
	s, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	s.SetJITEnabled(true)
	if !s.JITEnabled() {
		t.Skip("JIT unavailable")
	}

	for name, bad := range map[string][]byte{
		"empty":     nil,
		"truncated": []byte(`{"magic":"MJL-PGO"`),
		"bad_magic": []byte(`{"magic":"NOPE","version":1,"checksum":"","protos":{}}`),
		"bad_ver":   []byte(`{"magic":"MJL-PGO","version":99,"checksum":"","protos":{}}`),
	} {
		if err := s.ImportPGOProfile(bad); err == nil {
			t.Fatalf("expected error for corrupt profile %q", name)
		}
	}

	// Tampered checksum & out-of-range ArrKind must be rejected.
	valid, err := s.ExportPGOProfile()
	if err != nil {
		t.Fatal(err)
	}
	tampered := bytes.Replace(valid, []byte(`"checksum":"`), []byte(`"checksum":"deadbeef`), 1)
	if err := s.ImportPGOProfile(tampered); err == nil {
		t.Fatalf("expected error for tampered checksum")
	}
	var badSlot PGOProfile
	if err := json.Unmarshal(valid, &badSlot); err != nil {
		t.Fatal(err)
	}
	h := pgoProtoHash(s.boundProtoOf(s.asClosure(func() Value {
		cl, err := s.loadChunkString("return 1", "=x", "t", NilValue(), false, false)
		if err != nil {
			t.Fatal(err)
		}
		return cl
	}())).proto)
	badSlot.Protos = map[string]*PGOProtoHint{
		h: {Hash: h, MaxStack: 2, CodeLen: 2, ArrKinds: map[uint8]uint8{99: uint8(arrInt)}},
	}
	badSlot.Checksum = computePGOChecksum(badSlot.Protos)
	badBytes, _ := json.Marshal(&badSlot)
	if err := s.ImportPGOProfile(badBytes); err == nil {
		t.Fatalf("expected error for out-of-range ArrKinds slot")
	}

	// Poisoned (validly checksummed!) hints must remain 100% sound thanks to runtime guards.
	const src = `
		local function run(flag)
			local fn = flag and math.sqrt or (function(x) return x + 10 end)
			local a = {}
			for i = 1, 200 do
				if flag then a[i] = i * 1.0 else a[i] = i end
			end
			local s = 0
			for rep = 1, 10 do
				for i = 1, #a do s = s + fn(a[i]) end
			end
			return s
		end
		return run(false)
	`
	cl, err := s.loadChunkString(src, "=poison", "t", NilValue(), false, false)
	if err != nil {
		t.Fatal(err)
	}
	bp := s.boundProtoOf(s.asClosure(cl))
	poison := &PGOProfile{
		Magic:   pgoMagic,
		Version: pgoVersion,
		Protos:  map[string]*PGOProtoHint{},
	}
	// Poison root and every sub-proto with contradictory arrKinds and all native bits set.
	var stack []*bytecode.Proto
	stack = append(stack, bp.proto)
	for len(stack) > 0 {
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		ph := pgoProtoHash(cur)
		ak := make(map[uint8]uint8)
		for r := uint8(0); r < cur.MaxStackSize && r < 16; r++ {
			ak[r] = uint8(arrFloat)
		}
		poison.Protos[ph] = &PGOProtoHint{
			Hash:            ph,
			NumParams:       cur.NumParams,
			MaxStack:        cur.MaxStackSize,
			IsVararg:        cur.IsVararg(),
			CodeLen:         len(cur.Code),
			ObservedNatives: 0xFF,
			ArrKinds:        ak,
		}
		for _, sub := range cur.Protos {
			if sub != nil {
				stack = append(stack, sub)
			}
		}
	}
	poison.Checksum = computePGOChecksum(poison.Protos)
	poisonBytes, _ := json.Marshal(poison)

	// Reference (no PGO).
	ref, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	ref.SetJITEnabled(false)
	want := runPGOLua(t, ref, src, "=poison_ref")

	testVM, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer testVM.Close()
	if err := testVM.ImportPGOProfile(poisonBytes); err != nil {
		t.Fatalf("validly-checksummed poison rejected: %v", err)
	}
	testVM.SetJITEnabled(true)
	got := runPGOLua(t, testVM, src, "=poison_jit")
	if got[0] != want[0] {
		t.Fatalf("poisoned PGO caused miscompile: got=%v want=%v", got[0], want[0])
	}
}

func TestPGOColdStartBenchmarks(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "native_hint_cold_start",
			src: `
				local function kernel(fn, n)
					local s = 0.0
					for i = 1, n do s = s + fn(i * 0.5) end
					return s
				end
				local acc = 0.0
				for r = 1, 50 do acc = acc + kernel(math.sqrt, 1000) end
				return acc
			`,
		},
		{
			name: "scimark_sor_style",
			src: `
				local function sor(m, n, iters)
					local g = {}
					for i = 1, m do
						local r = {}
						for j = 1, n do r[j] = (i * 0.1 + j * 0.01) end
						g[i] = r
					end
					for _ = 1, iters do
						for i = 2, m - 1 do
							local gi, gim, gip = g[i], g[i-1], g[i+1]
							for j = 2, n - 1 do
								gi[j] = 0.25 * (gim[j] + gip[j] + gi[j-1] + gi[j+1])
							end
						end
					end
					return g[m//2][n//2]
				end
				return sor(80, 80, 60)
			`,
		},
		{
			name: "nbody_style",
			src: `
				local sqrt = math.sqrt
				local px, py, vx, vy = {}, {}, {}, {}
				for i = 1, 20 do
					px[i], py[i], vx[i], vy[i] = i * 0.5, i * -0.25, 0.01, -0.02
				end
				for step = 1, 2000 do
					for i = 1, 20 do
						local ix, iy = px[i], py[i]
						for j = i + 1, 20 do
							local dx, dy = ix - px[j], iy - py[j]
							local d = sqrt(dx * dx + dy * dy + 1.0)
							local m = 0.0001 / (d * d * d)
							vx[i] = vx[i] - dx * m
							vy[i] = vy[i] - dy * m
						end
					end
				end
				return vx[1] + vy[2]
			`,
		},
	}
	for _, tc := range cases {
		// Train PGO profile.
		tr, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		tr.SetJITEnabled(true)
		if !tr.JITEnabled() {
			tr.Close()
			t.Skip("JIT unavailable")
		}
		tr.EnablePGOTracking()
		want := runPGOLua(t, tr, tc.src, "=tr")
		snap := tr.SnapshotPGOProfile()
		tr.Close()

		measure := func(usePGO bool) time.Duration {
			var best time.Duration
			for rep := 0; rep < 5; rep++ {
				s, err := NewStateWithLibs(LibBase|LibMath, true, 0, nil)
				if err != nil {
					t.Fatal(err)
				}
				if usePGO {
					s.LoadPGOProfile(snap)
				}
				s.SetJITEnabled(true)
				t0 := time.Now()
				got := runPGOLua(t, s, tc.src, "=m")
				dt := time.Since(t0)
				s.Close()
				if got[0] != want[0] {
					t.Fatalf("%s mismatch (pgo=%v): got=%v want=%v", tc.name, usePGO, got[0], want[0])
				}
				if best == 0 || dt < best {
					best = dt
				}
			}
			return best
		}
		coldNoPGO := measure(false)
		coldPGO := measure(true)
		t.Logf("PGO cold-start %s: protos=%d noPGO=%v withPGO=%v (%.3fx)",
			tc.name, len(snap.Protos), coldNoPGO, coldPGO, float64(coldNoPGO)/float64(coldPGO))
	}
}
