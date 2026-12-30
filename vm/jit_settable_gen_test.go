//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func runPUCSetTable(t *testing.T, src string) (string, bool) {
	t.Helper()
	luaExe := `D:\moeluajitlab\work35\lua55.exe`
	if _, err := os.Stat(luaExe); err != nil {
		return "", false
	}
	cmd := exec.Command(luaExe, "-e", "print((function()\n"+src+"\nend)())")
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("lua55 failed: %v\n%s", err, string(b))
	}
	return strings.TrimRight(string(b), "\r\n"), true
}

func TestJITSetTableArrGenericNilAndBarrierParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "generic_nil_const_and_reg_and_len_hole",
			src: `
local function run()
  local a = {}
  for i = 1, 16 do
    a[i] = { v = i }
  end
  local l0 = #a
  -- constant nil writes (OP_SETTABLE with K=1)
  for i = 2, 16, 2 do
    a[i] = nil
  end
  -- register nil write
  local z = nil
  a[15] = z
  a[16] = z
  local l1 = #a
  local b1 = (l1 >= 1 and a[l1] ~= nil and a[l1 + 1] == nil)
  -- read back holes and values
  local sum = 0
  local nils = 0
  for i = 1, 16 do
    local x = a[i]
    if x == nil then nils = nils + 1 else sum = sum + x.v end
  end
  -- overwrite hole with string and table, verify #a is a valid Lua border
  a[2] = "hi"
  a[15] = { v = 99 }
  a[16] = 1
  local l2 = #a
  local b2 = (l2 >= 1 and a[l2] ~= nil and a[l2 + 1] == nil)
  return l0, b1, nils, sum, a[2], a[15].v, a[16], b2
end
local r1 = {run()}
local r2 = {run()}
return table.concat({r1[1],tostring(r1[2]),r1[3],r1[4],r1[5],r1[6],r1[7],tostring(r1[8]),r2[4],tostring(r2[8])}, ",")
`,
		},
		{
			name: "generic_nil_overwrite_trailing_shrinks_border",
			src: `
local function run()
  local p = {}
  for i = 1, 4 do p[i] = { id = i } end
  local out = {}
  for i = 4, 1, -1 do
    local top = p[i]
    p[i] = top.next -- nil in register
    out[#out + 1] = top.id .. ":" .. #p
  end
  for i = 1, 4 do
    p[i] = "d" .. i
  end
  return table.concat(out, "|") .. "|" .. #p
end
return tostring(run()) .. ";" .. run()
`,
		},
		{
			name: "generic_metatable_newindex_on_nil_slot_vs_nonnil",
			src: `
local log = {}
local mt = {
  __index = function(_, k)
    log[#log + 1] = "I" .. k
    return -k
  end,
  __newindex = function(tbl, k, v)
    log[#log + 1] = "N" .. k .. "=" .. type(v)
    rawset(tbl, k, v)
  end,
}
local function run()
  local a = {}
  for i = 1, 6 do a[i] = { v = i } end
  setmetatable(a, mt)
  -- Overwriting non-nil slot with nil MUST NOT invoke __newindex
  a[2] = nil
  a[4] = nil
  -- Reading nil hole MUST invoke __index
  local x = a[2]
  -- Writing nil to an already-nil slot MUST invoke __newindex
  a[2] = nil
  -- Writing non-nil to an already-nil slot MUST invoke __newindex
  a[4] = { v = 40 }
  -- Out-of-bounds write MUST invoke __newindex
  a[7] = "z"
  return x, a[4].v, a[7], table.concat(log, ",")
end
local x, v4, v7, l = run()
return x .. "|" .. v4 .. "|" .. v7 .. "|" .. l
`,
		},
		{
			name: "generic_oob_and_negative_keys",
			src: `
local function run()
  local a = {}
  for i = 1, 4 do a[i] = "s" .. i end
  a[0] = "zero"
  a[-3] = "neg"
  a[10] = nil
  a[10] = "ten"
  a[2] = nil
  local l = #a
  local validBorder = (l >= 1 and a[l] ~= nil and a[l + 1] == nil)
  return a[0], a[-3], a[2] == nil, a[10], a[1], validBorder
end
local r = {run()}
return table.concat({r[1], r[2], tostring(r[3]), r[4], r[5], tostring(r[6])}, ",")
`,
		},
		{
			name: "generic_gc_barrier_inbounds_and_append_stress",
			src: `
local function run()
  collectgarbage("collect")
  local keep = {}
  for round = 1, 200 do
    local t = {}
    t[1] = { r = round }
    -- Drive GC steps so t becomes black while appending into arrGeneric
    if round % 4 == 0 then
      collectgarbage("step", 5)
    end
    for i = 2, 8 do
      t[i] = { r = round * 10 + i }
      if i == 4 then
        collectgarbage("step", 2)
      end
    end
    -- Mix nil writes and fresh GC table writes on black table
    t[3] = nil
    t[5] = { r = -round }
    t[3] = { r = round + 1000 }
    if round % 2 == 0 then
      keep[#keep + 1] = t
    end
  end
  collectgarbage("collect")
  local sum = 0
  for i = 1, #keep do
    local t = keep[i]
    for j = 1, 8 do
      sum = sum + t[j].r
    end
  end
  return sum
end
return tostring(run())
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := compiler.Compile(tc.name+".lua", tc.src)
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			run := func(jit bool) string {
				s := NewState()
				defer s.Close()
				s.SetJITEnabled(jit)
				if err := s.OpenLibs(LibAll); err != nil {
					t.Fatalf("OpenLibs: %v", err)
				}
				cl, err := s.loadProto(p, false, NilValue(), false)
				if err != nil {
					t.Fatalf("loadProto: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v): %v", jit, err)
				}
				if len(res) != 1 || !res[0].IsString() {
					t.Fatalf("Call(jit=%v) unexpected result: %v", jit, res)
				}
				return s.strVal(res[0])
			}
			want := run(false)
			got := run(true)
			if got != want {
				t.Fatalf("mismatch:\n  jit:    %q\n  interp: %q", got, want)
			}
			// Compare against PUC Lua 5.5.1 when available
			if puc, ok := runPUCSetTable(t, tc.src); ok && got != puc {
				t.Fatalf("PUC 5.5.1 mismatch:\n  jit: %q\n  puc: %q", got, puc)
			}
		})
	}

	// Verify tblFlagMayHaveNil is actually set by the JIT nil-write fast path.
	t.Run("sets_tblFlagMayHaveNil", func(t *testing.T) {
		src := `
local t = {}
for i = 1, 8 do t[i] = { x = i } end
t[4] = nil
return t
`
		p, err := compiler.Compile("flag.lua", src)
		if err != nil {
			t.Fatal(err)
		}
		s := NewState()
		defer s.Close()
		s.SetJITEnabled(true)
		if err := s.OpenLibs(LibAll); err != nil {
			t.Fatal(err)
		}
		cl, err := s.loadProto(p, false, NilValue(), false)
		if err != nil {
			t.Fatal(err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatal(err)
		}
		tbl := s.asTable(res[0])
		if tbl.arrKind != arrGeneric {
			t.Fatalf("expected arrGeneric, got %d", tbl.arrKind)
		}
		if tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
			t.Fatalf("expected tblFlagMayHaveNil to be set after JIT nil write")
		}
	})
}

func TestJITSetFieldNilAndPolyBarrierParity(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "empty_table_nil_noop_and_meta",
			src: `
local log = {}
local mt = {
  __newindex = function(tbl, k, v)
    log[#log + 1] = k .. "=" .. type(v)
    rawset(tbl, k, v)
  end,
}
local function setx(t, v)
  t.x = v
end
local a = {}
for i = 1, 20 do setx(a, nil) end
local b = setmetatable({}, mt)
setx(b, nil)
setx(b, 42)
return tostring(a.x == nil) .. "|" .. tostring(b.x) .. "|" .. table.concat(log, ",")
`,
		},
		{
			name: "poly_6_shapes_nil_overwrite_and_gc_barrier",
			src: `
local function setx(t, v)
  t.x = v
end
collectgarbage("collect")
local objs = {
  { a = 1, x = 1 },
  { b = 1, x = 2 },
  { c = 1, x = 3 },
  { d = 1, x = 4 },
  { e = 1, x = 5 },
  { f = 1, x = 6 },
}
local abs = {
  { g = 1 },
  { h = 2 },
}
local sum = 0
for round = 1, 120 do
  if round % 3 == 0 then
    collectgarbage("step", 4)
  end
  for i = 1, #objs do
    setx(objs[i], nil)
    setx(objs[i], { v = round + i })
  end
  for i = 1, #abs do
    setx(abs[i], nil)
  end
end
collectgarbage("collect")
for i = 1, #objs do
  sum = sum + objs[i].x.v
end
for i = 1, #abs do
  if abs[i].x ~= nil then sum = sum - 9999 end
end
return tostring(sum)
`,
		},
		{
			name: "poly_6_shapes_newindex_on_nil_slot",
			src: `
local log = {}
local mt = {
  __newindex = function(tbl, k, v)
    log[#log + 1] = k .. "=" .. tostring(v)
    rawset(tbl, k, v)
  end,
}
local function setx(t, v)
  t.x = v
end
local objs = {
  { a = 1, x = 1 },
  { b = 1, x = 2 },
  { c = 1, x = 3 },
  { d = 1, x = 4 },
  { e = 1, x = 5 },
  setmetatable({ f = 1, x = 6 }, mt),
}
for i = 1, #objs do setx(objs[i], nil) end
-- Overwriting non-nil slot on objs[6] must NOT trigger __newindex; writing nil again MUST trigger it.
local before = #log
setx(objs[6], nil)
return before .. "|" .. #log .. "|" .. table.concat(log, ",")
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p, err := compiler.Compile(tc.name+".lua", tc.src)
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			run := func(jit bool) string {
				s := NewState()
				defer s.Close()
				s.SetJITEnabled(jit)
				if err := s.OpenLibs(LibAll); err != nil {
					t.Fatalf("OpenLibs: %v", err)
				}
				cl, err := s.loadProto(p, false, NilValue(), false)
				if err != nil {
					t.Fatalf("loadProto: %v", err)
				}
				res, err := s.Call(ClosureValue(cl))
				if err != nil {
					t.Fatalf("Call(jit=%v): %v", jit, err)
				}
				if len(res) != 1 || !res[0].IsString() {
					t.Fatalf("Call(jit=%v) unexpected result: %v", jit, res)
				}
				return s.strVal(res[0])
			}
			want := run(false)
			got := run(true)
			if got != want {
				t.Fatalf("mismatch:\n  jit:    %q\n  interp: %q", got, want)
			}
			if puc, ok := runPUCSetTable(t, tc.src); ok && got != puc {
				t.Fatalf("PUC 5.5.1 mismatch:\n  jit: %q\n  puc: %q", got, puc)
			}
		})
	}
}
