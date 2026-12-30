//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"testing"

	"github.com/yuchanns/moelua/compiler"
)

func TestPutGenericArrAtSetsMayHaveNilFlag(t *testing.T) {
	check := func(name, src string) {
		t.Helper()
		p, err := compiler.Compile("="+name, src)
		if err != nil {
			t.Fatalf("%s compile: %v", name, err)
		}
		s := NewState()
		defer s.Close()
		s.OpenLibs(LibAll)
		s.SetJITEnabled(true)
		cl, err := s.Load(p)
		if err != nil {
			t.Fatalf("%s load: %v", name, err)
		}
		res, err := s.Call(ClosureValue(cl))
		if err != nil {
			t.Fatalf("%s call: %v", name, err)
		}
		if len(res) != 1 || !res[0].IsTable() {
			t.Fatalf("%s: expected table return, got %v", name, res)
		}
		tbl := s.asTable(res[0])
		if tbl == nil {
			t.Fatalf("%s: nil table", name)
		}
		if tbl.arrKind == arrGeneric && tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
			t.Fatalf("%s: expected tblFlagMayHaveNil to be set on sparse arrGeneric (arrLen=%d flags=%#x)",
				name, tbl.arrLen, tbl.hdr.Flags)
		}
	}

	// {1, 2} resized by inserting t[4] = "x" -> gap at index 3 must set tblFlagMayHaveNil.
	check("insert_gap", `local t = {1, 2}; t[4] = "x"; return t`)
	// Dense array + high int key migrated during rehash leaving a nil gap.
	check("rehash_migrate_gap", `local t = {1, 2}; t[4] = "a"; t.k1 = 10; t.k2 = 20; t.k3 = 30; t[6] = "b"; return t`)
	// High int hash keys forced into arrGeneric on growth.
	check("high_hash_keys_to_arr", `local t = {10, 20}; t[9] = "hi"; t[10] = "hj"; t[11] = "hk"; t[12] = "hl"; return t`)
	// Direct putGenericArrAt with nil value.
	s := NewState()
	defer s.Close()
	tbl, err := s.NewTable(4, 0)
	if err != nil {
		t.Fatal(err)
	}
	tbl.putGenericArrAt(s.arena, 0, IntValue(1))
	if tbl.hdr.Flags&tblFlagMayHaveNil != 0 {
		t.Fatalf("dense putGenericArrAt(0, 1) must not set tblFlagMayHaveNil")
	}
	tbl.putGenericArrAt(s.arena, 1, NilValue())
	if tbl.hdr.Flags&tblFlagMayHaveNil == 0 {
		t.Fatalf("putGenericArrAt(1, nil) must set tblFlagMayHaveNil")
	}
}
