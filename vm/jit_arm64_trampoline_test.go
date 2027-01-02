//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"encoding/binary"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/yuchanns/moelua/internal/arena"
	"github.com/yuchanns/moelua/internal/jit/arm64"
)

// evalARM64Imm evaluates constant uint64 logical immediate expressions found in
// jit_compile_arm64.go and jit_opt_arm64.go. If an expression depends on the
// branchBitSet parameter `bit`, it returns isDynamicBit=true so the caller can
// verify all valid bit positions 0..63.
func evalARM64Imm(expr ast.Expr, consts map[string]uint64) (val uint64, isDynamicBit bool, err error) {
	switch e := expr.(type) {
	case *ast.BasicLit:
		if e.Kind != token.INT {
			return 0, false, fmt.Errorf("non-int literal %q", e.Value)
		}
		v, parseErr := strconv.ParseUint(e.Value, 0, 64)
		if parseErr != nil {
			return 0, false, parseErr
		}
		return v, false, nil
	case *ast.Ident:
		if e.Name == "bit" {
			return 0, true, nil
		}
		v, ok := consts[e.Name]
		if !ok {
			return 0, false, fmt.Errorf("unknown identifier %q", e.Name)
		}
		return v, false, nil
	case *ast.ParenExpr:
		return evalARM64Imm(e.X, consts)
	case *ast.CallExpr:
		if id, ok := e.Fun.(*ast.Ident); ok && (id.Name == "uint64" || id.Name == "uint32" || id.Name == "uint16" || id.Name == "uint8") && len(e.Args) == 1 {
			return evalARM64Imm(e.Args[0], consts)
		}
		return 0, false, fmt.Errorf("unsupported call expr %T", e.Fun)
	case *ast.UnaryExpr:
		v, dyn, err := evalARM64Imm(e.X, consts)
		if err != nil || dyn {
			return v, dyn, err
		}
		switch e.Op {
		case token.XOR:
			return ^v, false, nil
		default:
			return 0, false, fmt.Errorf("unsupported unary op %v", e.Op)
		}
	case *ast.BinaryExpr:
		lv, ldyn, err := evalARM64Imm(e.X, consts)
		if err != nil {
			return 0, false, err
		}
		rv, rdyn, err := evalARM64Imm(e.Y, consts)
		if err != nil {
			return 0, false, err
		}
		if e.Op == token.SHL && !ldyn && lv == 1 && rdyn {
			return 0, true, nil
		}
		if ldyn || rdyn {
			return 0, false, fmt.Errorf("unexpected dynamic operand in %v", e.Op)
		}
		switch e.Op {
		case token.SHL:
			return lv << rv, false, nil
		case token.SHR:
			return lv >> rv, false, nil
		case token.OR:
			return lv | rv, false, nil
		case token.AND:
			return lv & rv, false, nil
		case token.XOR:
			return lv ^ rv, false, nil
		case token.ADD:
			return lv + rv, false, nil
		case token.SUB:
			return lv - rv, false, nil
		default:
			return 0, false, fmt.Errorf("unsupported binary op %v", e.Op)
		}
	default:
		return 0, false, fmt.Errorf("unsupported expr %T", expr)
	}
}

func exprText(fset *token.FileSet, e ast.Expr) string {
	switch x := e.(type) {
	case *ast.Ident:
		return x.Name
	case *ast.SelectorExpr:
		return exprText(fset, x.X) + "." + x.Sel.Name
	case *ast.BasicLit:
		return x.Value
	case *ast.BinaryExpr:
		return exprText(fset, x.X) + x.Op.String() + exprText(fset, x.Y)
	case *ast.ParenExpr:
		return "(" + exprText(fset, x.X) + ")"
	default:
		return fmt.Sprintf("%T@%v", e, fset.Position(e.Pos()))
	}
}

// TestARM64LogicalImmediatesEncodable verifies C1:
// 1. 0x50 (jitAgeTouched1 << jitAgeShift) is rejected by EncodeLogicalImm64/ORRImm
//    while MOVZ + ORR succeeds.
// 2. Every ANDImm / ORRImm / EORImm / ANDSImm / TSTImm call in jit_compile_arm64.go
//    and jit_opt_arm64.go passes arm64.EncodeLogicalImm64 and arm64.Assembler.Finish().
func TestARM64LogicalImmediatesEncodable(t *testing.T) {
	badImm := uint64(jitAgeTouched1 << jitAgeShift)
	if badImm != 0x50 {
		t.Fatalf("expected jitAgeTouched1<<jitAgeShift == 0x50, got 0x%x", badImm)
	}
	if _, _, _, ok := arm64.EncodeLogicalImm64(badImm); ok {
		t.Fatalf("EncodeLogicalImm64(0x%x) unexpectedly succeeded", badImm)
	}
	aBad := arm64.New(16)
	aBad.ORRImm(arm64.X4, arm64.X4, badImm)
	if _, err := aBad.Finish(); err == nil {
		t.Fatalf("expected ORRImm(..., 0x%x) to fail Finish()", badImm)
	}

	aFix := arm64.New(32)
	aFix.ANDImm(arm64.X4, arm64.X4, ^uint64(jitAgeMask))
	aFix.MOVZ(arm64.X6, uint16(jitAgeTouched1<<jitAgeShift), 0)
	aFix.ORR(arm64.X4, arm64.X4, arm64.X6)
	if _, err := aFix.Finish(); err != nil {
		t.Fatalf("fixed lSWDoBar age update failed Finish(): %v", err)
	}

	consts := map[string]uint64{
		"jitArenaWordMask":        uint64(jitArenaWordMask),
		"jitMarkWhiteBits":        uint64(jitMarkWhiteBits),
		"jitMarkColorMask":        uint64(jitMarkColorMask),
		"jitAgeMask":              uint64(jitAgeMask),
		"jitAgeShift":             uint64(jitAgeShift),
		"jitAgeTouched1":          uint64(jitAgeTouched1),
		"jitTblFlagHashBit":       uint64(jitTblFlagHashBit),
		"jitTblFlagIsProtoBit":    uint64(jitTblFlagIsProtoBit),
		"jitTblFlagMayHaveNilBit": uint64(jitTblFlagMayHaveNilBit),
		"jitTblExtraAutoSpecBit":     uint64(jitTblExtraAutoSpecBit),
		"jitTblExtraVirtualProxyBit": uint64(jitTblExtraVirtualProxyBit),
		"jitTblExtraInlineArrBit":    uint64(jitTblExtraInlineArrBit),
		"TMEq":                       uint64(TMEq),
	}

	files := []string{"jit_compile_arm64.go", "jit_opt_arm64.go"}
	fset := token.NewFileSet()
	checked := 0
	for _, fname := range files {
		f, err := parser.ParseFile(fset, fname, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", fname, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			var immIdx int
			switch sel.Sel.Name {
			case "ANDImm", "ORRImm", "EORImm", "ANDSImm":
				immIdx = 2
			case "TSTImm":
				immIdx = 1
			default:
				return true
			}
			if len(call.Args) <= immIdx {
				t.Errorf("%s: %s has too few args", fset.Position(call.Pos()), sel.Sel.Name)
				return true
			}
			pos := fset.Position(call.Pos())
			val, dyn, err := evalARM64Imm(call.Args[immIdx], consts)
			if err != nil {
				t.Errorf("%s: failed to evaluate %s immediate: %v", pos, sel.Sel.Name, err)
				return true
			}
			checked++
			if dyn {
				for bit := uint8(0); bit < 64; bit++ {
					v := uint64(1) << bit
					if _, _, _, ok := arm64.EncodeLogicalImm64(v); !ok {
						t.Errorf("%s: %s(1<<%d) not encodable", pos, sel.Sel.Name, bit)
					}
				}
				return true
			}
			if _, _, _, ok := arm64.EncodeLogicalImm64(val); !ok {
				t.Errorf("%s: %s immediate 0x%x is NOT a valid ARM64 logical immediate", pos, sel.Sel.Name, val)
				return true
			}
			a := arm64.New(16)
			switch sel.Sel.Name {
			case "ANDImm":
				a.ANDImm(arm64.X4, arm64.X4, val)
			case "ORRImm":
				a.ORRImm(arm64.X4, arm64.X4, val)
			case "EORImm":
				a.EORImm(arm64.X4, arm64.X4, val)
			case "ANDSImm":
				a.ANDSImm(arm64.X4, arm64.X4, val)
			case "TSTImm":
				a.TSTImm(arm64.X4, val)
			}
			if _, err := a.Finish(); err != nil {
				t.Errorf("%s: %s(0x%x) failed Finish(): %v", pos, sel.Sel.Name, val, err)
			}
			return true
		})
	}
	if checked < 50 {
		t.Fatalf("expected >= 50 ARM64 logical immediate call sites audited, got %d", checked)
	}
}

// TestARM64NonLeafHelpersPreserveLR verifies C2 across all RET()-returning helpers
// in jit_compile_arm64.go:
// - Every BL/BLR inside a helper that uses RET() must save arm64.X30 before the
//   call and restore arm64.X30 from the same register/slot immediately after.
// - emitTblSetOOBHelper has all 5 BLR sites guarded, and lHSInsDoBar also preserves
//   live hash-insert registers X5 (&nodes[0]), X8 (mod), and X9 (mp) across BLR.
// - Pure leaf helpers (emitGetFieldDictHelper, emitNewTblSmallHelper, emitNewTblBufHelper)
//   emit zero BL/BLR calls.
func TestARM64NonLeafHelpersPreserveLR(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "jit_compile_arm64.go", nil, 0)
	if err != nil {
		t.Fatalf("parse jit_compile_arm64.go: %v", err)
	}

	retHelpers := map[string]int{} // helper name -> BL/BLR count
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		hasRET := false
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			if sel, ok := call.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == "RET" {
				hasRET = true
			}
			return true
		})
		if !hasRET {
			continue
		}

		// Inspect every statement list in this RET()-returning helper for BL/BLR.
		blrCount := 0
		lHSInsChecked := false
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			blk, ok := n.(*ast.BlockStmt)
			if !ok {
				return true
			}
			stmts := blk.List
			for i, st := range stmts {
				es, ok := st.(*ast.ExprStmt)
				if !ok {
					continue
				}
				call, ok := es.X.(*ast.CallExpr)
				if !ok {
					continue
				}
				sel, ok := call.Fun.(*ast.SelectorExpr)
				if !ok || (sel.Sel.Name != "BL" && sel.Sel.Name != "BLR") {
					continue
				}
				blrCount++
				pos := fset.Position(call.Pos())

				// Scan backward to the nearest Bind/B/BCond/CBZ/CBNZ/TBZ/TBNZ/RET boundary
				// to find an X30 save, and forward to the next boundary to find matching restore.
				isBoundary := func(s ast.Stmt) (bool, string) {
					es2, ok := s.(*ast.ExprStmt)
					if !ok {
						return true, ""
					}
					c2, ok := es2.X.(*ast.CallExpr)
					if !ok {
						return true, ""
					}
					sel2, ok := c2.Fun.(*ast.SelectorExpr)
					if !ok {
						return true, ""
					}
					switch sel2.Sel.Name {
					case "Bind":
						if len(c2.Args) == 1 {
							return true, exprText(fset, c2.Args[0])
						}
						return true, ""
					case "B", "BCond", "CBZ", "CBNZ", "TBZ", "TBNZ", "RET", "BR", "BL", "BLR":
						return true, ""
					}
					return false, ""
				}

				savedKey := ""
				labelName := ""
				savedRegs := map[string]string{}
				for j := i - 1; j >= 0; j-- {
					if stop, lbl := isBoundary(stmts[j]); stop {
						labelName = lbl
						break
					}
					c2 := stmts[j].(*ast.ExprStmt).X.(*ast.CallExpr)
					name := c2.Fun.(*ast.SelectorExpr).Sel.Name
					if name == "STR" && len(c2.Args) == 3 {
						reg := exprText(fset, c2.Args[0])
						slot := exprText(fset, c2.Args[1]) + ":" + exprText(fset, c2.Args[2])
						savedRegs[reg] = "mem:" + slot
						if reg == "arm64.X30" {
							savedKey = "mem:" + slot
						}
					} else if name == "MOV" && len(c2.Args) == 2 {
						dst := exprText(fset, c2.Args[0])
						src := exprText(fset, c2.Args[1])
						if src == "arm64.X30" {
							savedKey = "reg:" + dst
						}
					}
				}
				if savedKey == "" {
					t.Errorf("%s (%s): %s inside RET() helper does NOT save arm64.X30 before call", pos, fn.Name.Name, sel.Sel.Name)
					continue
				}

				restored := false
				restoredRegs := map[string]string{}
				for j := i + 1; j < len(stmts); j++ {
					if stop, _ := isBoundary(stmts[j]); stop {
						break
					}
					c2 := stmts[j].(*ast.ExprStmt).X.(*ast.CallExpr)
					name := c2.Fun.(*ast.SelectorExpr).Sel.Name
					if name == "LDR" && len(c2.Args) == 3 {
						reg := exprText(fset, c2.Args[0])
						slot := exprText(fset, c2.Args[1]) + ":" + exprText(fset, c2.Args[2])
						restoredRegs[reg] = "mem:" + slot
						if reg == "arm64.X30" && "mem:"+slot == savedKey {
							restored = true
						}
					} else if name == "MOV" && len(c2.Args) == 2 {
						dst := exprText(fset, c2.Args[0])
						src := exprText(fset, c2.Args[1])
						if dst == "arm64.X30" && "reg:"+src == savedKey {
							restored = true
						}
					}
				}
				if !restored {
					t.Errorf("%s (%s): %s saved arm64.X30 (%s) before call but did NOT restore it after call", pos, fn.Name.Name, sel.Sel.Name, savedKey)
				}

				// Extra live-register check for lHSInsDoBar: lBarrierBack clobbers X4, X5, X6, X8,
				// and lHSAbsent requires X4=key, X5=&nodes[0], X8=mod, X9=mp after lHSInsBarOK.
				if fn.Name.Name == "emitTblSetOOBHelper" && labelName == "lHSInsDoBar" {
					lHSInsChecked = true
					for _, reg := range []string{"arm64.X4", "arm64.X5", "arm64.X8"} {
						if savedRegs[reg] == "" || restoredRegs[reg] != savedRegs[reg] {
							t.Errorf("%s (lHSInsDoBar): live register %s must be saved and restored across lBarrierBack BLR (saved=%q restored=%q)",
								pos, reg, savedRegs[reg], restoredRegs[reg])
						}
					}
					if !strings.HasPrefix(restoredRegs["arm64.X9"], "mem:") {
						t.Errorf("%s (lHSInsDoBar): live register arm64.X9 (mp) must be reloaded after lBarrierBack BLR", pos)
					}
				}
			}
			return true
		})

		retHelpers[fn.Name.Name] = blrCount
		if fn.Name.Name == "emitTblSetOOBHelper" && !lHSInsChecked {
			t.Errorf("emitTblSetOOBHelper: did not locate lHSInsDoBar BLR block")
		}
	}

	wantBLR := map[string]int{
		"emitTblSetOOBHelper":       5,
		"emitCallSetMetaHelper":     1,
		"emitGetFieldDictHelper":    0,
		"emitNewTblSmallHelper":     0,
		"emitNewTblBufHelper":       0,
		"emitFindOpenUpvalHelper":   0,
		"emitAllocClosureHelper":    0,
		"emitMaterializeFastRecBody": 0,
	}
	for name, want := range wantBLR {
		got, ok := retHelpers[name]
		if !ok {
			t.Errorf("expected RET()-returning helper %s not found in jit_compile_arm64.go", name)
			continue
		}
		if got != want {
			t.Errorf("helper %s: got %d BL/BLR sites, want %d", name, got, want)
		}
	}
}

// TestARM64TrampolineHelpersAssemble verifies:
// - jitExecCtx offsets used by ARM64 LDP/STP and optSpill LR save slots are in range.
// - Emitted machine code for the fixed C1 (lSWDoBar) and C2 (emitTblSetOOBHelper BLR
//   wrapper) helper sequences finishes with nil error and encodes STR X30 / BLR X16 / LDR X30.
// - getJITTrampoline() succeeds (on ARM64, this directly executes all a64Baseline shared
//   helpers and verifies a.Finish() == nil).
func TestARM64TrampolineHelpersAssemble(t *testing.T) {
	if jitCtxOptSpill < 0 || jitCtxOptSpill > 504 || jitCtxOptSpill%8 != 0 {
		t.Fatalf("jitCtxOptSpill=%d invalid for ARM64 LDP/STP [-512,504]", jitCtxOptSpill)
	}
	if jitCtxNoErrStrVal < 0 || jitCtxNoErrStrVal > 504 || jitCtxNoErrStrVal%8 != 0 {
		t.Fatalf("jitCtxNoErrStrVal=%d invalid for ARM64 LDP/STP [-512,504]", jitCtxNoErrStrVal)
	}
	if 88+8 > 32*8 {
		t.Fatalf("emitTblSetOOBHelper optSpill+88 exceeds optSpill[32]")
	}

	const a64Ctx = arm64.X19
	a := arm64.New(256)
	lBBRet := a.NewLabel()
	lBBSkipLink := a.NewLabel()
	lBBSkipAge := a.NewLabel()
	lBarrierBack := a.NewLabel()

	// Emit emitTblSetOOBHelper-style non-leaf BLR wrapper (C2) calling lBarrierBack.
	a.STR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	a.STR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	a.STR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	a.MOVImm32(arm64.X3, jitDictOpBarrierBack)
	a.LDR(arm64.X16, a64Ctx, jitCtxHelperGetFieldDict)
	a.BLR(arm64.X16)
	a.LDR(arm64.X3, a64Ctx, jitCtxOptSpill+56)
	a.LDR(arm64.X4, a64Ctx, jitCtxOptSpill+64)
	a.LDR(arm64.X30, a64Ctx, jitCtxOptSpill+80)
	a.RET()

	// Emit lBarrierBack / lSWDoBar write-barrier sequence (C1).
	a.Bind(lBarrierBack)
	a.LDRB(arm64.X4, arm64.X2, jitTblMark)
	a.TBZ(arm64.X4, jitMarkBlackBit, lBBRet)
	a.UBFX(arm64.X5, arm64.X4, jitAgeShift, 3)
	a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitMarkColorMask))
	a.CMPImm(arm64.X5, uint32(jitAgeTouched2))
	a.BCond(arm64.EQ, lBBSkipLink)
	a.LDR(arm64.X6, a64Ctx, jitCtxCollectorPtr)
	a.LDRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	a.STRW(arm64.X8, arm64.X2, arena.JITOffWorkLink)
	a.LDRW(arm64.X8, arm64.X2, jitTblSelf)
	a.STRW(arm64.X8, arm64.X6, arena.JITOffCollectorGrayAgain)
	a.Bind(lBBSkipLink)
	a.CMPImm(arm64.X5, uint32(jitAgeSurvival))
	a.BCond(arm64.LS, lBBSkipAge)
	a.ANDImm(arm64.X4, arm64.X4, ^uint64(jitAgeMask))
	a.MOVZ(arm64.X6, uint16(jitAgeTouched1<<jitAgeShift), 0)
	a.ORR(arm64.X4, arm64.X4, arm64.X6)
	a.Bind(lBBSkipAge)
	a.STRB(arm64.X4, arm64.X2, jitTblMark)
	a.Bind(lBBRet)
	a.RET()

	code, err := a.Finish()
	if err != nil {
		t.Fatalf("ARM64 helper assembly failed Finish(): %v", err)
	}
	if len(code) == 0 || len(code)%4 != 0 {
		t.Fatalf("unexpected ARM64 code length %d", len(code))
	}

	// Verify exact AArch64 encodings: STR X30,[X19,#jitCtxOptSpill+80], BLR X16, LDR X30,[X19,#jitCtxOptSpill+80].
	wantSTRX30 := uint32(0xF9000000) | uint32((jitCtxOptSpill+80)/8)<<10 | uint32(a64Ctx)<<5 | uint32(arm64.X30)
	wantBLRX16 := uint32(0xD63F0000) | uint32(arm64.X16)<<5
	wantLDRX30 := uint32(0xF9400000) | uint32((jitCtxOptSpill+80)/8)<<10 | uint32(a64Ctx)<<5 | uint32(arm64.X30)
	strIdx, blrIdx, ldrIdx := -1, -1, -1
	for i := 0; i < len(code); i += 4 {
		w := binary.LittleEndian.Uint32(code[i : i+4])
		switch w {
		case wantSTRX30:
			strIdx = i / 4
		case wantBLRX16:
			blrIdx = i / 4
		case wantLDRX30:
			ldrIdx = i / 4
		}
	}
	if strIdx < 0 || blrIdx < 0 || ldrIdx < 0 || !(strIdx < blrIdx && blrIdx < ldrIdx) {
		t.Fatalf("expected STR X30 (%d) < BLR X16 (%d) < LDR X30 (%d) in assembled code", strIdx, blrIdx, ldrIdx)
	}

	// Exercise the host architecture's real shared trampoline and lazy extra helpers
	// (on ARM64, this runs every a64Baseline shared helper and verifies a.Finish() == nil).
	entry, epilogue, ok := getJITTrampoline()
	if !ok || entry == 0 || epilogue == 0 {
		t.Fatalf("getJITTrampoline() failed on %s: entry=%#x epilogue=%#x ok=%v", runtime.GOARCH, entry, epilogue, ok)
	}
	eh, ok := getJITExtraHelpers()
	if !ok || eh.tblSetOOB == 0 || eh.metaIdx == 0 || eh.metaNew == 0 || eh.newTblSmall == 0 || eh.newTblBuf == 0 || eh.callSetMeta == 0 || eh.getFieldDict == 0 {
		t.Fatalf("getJITExtraHelpers() failed on %s: eh=%+v ok=%v", runtime.GOARCH, eh, ok)
	}
	ch, ok := getJITClosureHelpers()
	if !ok || ch.findUpval == 0 || ch.allocClosure == 0 {
		t.Fatalf("getJITClosureHelpers() failed on %s: ch=%+v ok=%v", runtime.GOARCH, ch, ok)
	}
}

// TestARM64PeriodicSeqSpillLimit verifies L1 on ARM64:
// emitForIntLoop keeps needSpills = 19 for HasSeq2 and tightens needSpills to 24
// when !ps.HasSeq2 && (ps.HasLut || ps.SrcKind == ir.PeriodicSrcArrFloat).
func TestARM64PeriodicSeqSpillLimit(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "jit_opt_arm64.go", nil, 0)
	if err != nil {
		t.Fatalf("parse jit_opt_arm64.go: %v", err)
	}
	foundSeq2 := false
	foundLutFlt := false
	ast.Inspect(f, func(n ast.Node) bool {
		ifStmt, ok := n.(*ast.IfStmt)
		if !ok {
			return true
		}
		cond := exprText(fset, ifStmt.Cond)
		if cond == "ps.HasSeq2" {
			ast.Inspect(ifStmt.Body, func(m ast.Node) bool {
				as, ok := m.(*ast.AssignStmt)
				if ok && len(as.Lhs) == 1 && len(as.Rhs) == 1 &&
					exprText(fset, as.Lhs[0]) == "needSpills" &&
					exprText(fset, as.Rhs[0]) == "19" {
					foundSeq2 = true
				}
				return true
			})
			if elseIf, ok := ifStmt.Else.(*ast.IfStmt); ok {
				elseCond := exprText(fset, elseIf.Cond)
				if strings.Contains(elseCond, "ps.HasLut") && strings.Contains(elseCond, "PeriodicSrcArrFloat") {
					ast.Inspect(elseIf.Body, func(m ast.Node) bool {
						as, ok := m.(*ast.AssignStmt)
						if ok && len(as.Lhs) == 1 && len(as.Rhs) == 1 &&
							exprText(fset, as.Lhs[0]) == "needSpills" &&
							exprText(fset, as.Rhs[0]) == "24" {
							foundLutFlt = true
						}
						return true
					})
				}
			}
		}
		return true
	})
	if !foundSeq2 || !foundLutFlt {
		t.Fatalf("PeriodicSeq needSpills guard check failed: foundSeq2=%v foundLutFlt=%v", foundSeq2, foundLutFlt)
	}
}

// TestARM64PairOffsetBounds verifies that OP_SETLIST (n > 32, e.g. SHA-256/SHA-512 K tables)
// and self-recursive call1Off saves never pass an out-of-range offset (>= 512) to ARM64 LDP/STP.
func TestARM64PairOffsetBounds(t *testing.T) {
	aBad := arm64.New(16)
	aBad.STP(arm64.X0, arm64.X1, arm64.X4, 512)
	if _, err := aBad.Finish(); err == nil {
		t.Fatalf("expected STP(..., 512) to fail Finish()")
	}

	aGood := arm64.New(32)
	aGood.ADDImm(arm64.X4, arm64.X4, 512)
	aGood.STP(arm64.X0, arm64.X1, arm64.X4, 0)
	aGood.STR(arm64.X0, arm64.X2, 512)
	aGood.STR(arm64.X1, arm64.X2, 520)
	if _, err := aGood.Finish(); err != nil {
		t.Fatalf("bounded pair emission failed Finish(): %v", err)
	}

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "jit_compile_arm64.go", nil, 0)
	if err != nil {
		t.Fatalf("parse jit_compile_arm64.go: %v", err)
	}
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || len(call.Args) != 4 {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || (sel.Sel.Name != "STP" && sel.Sel.Name != "LDP") {
			return true
		}
		arg := exprText(fset, call.Args[3])
		if strings.Contains(arg, "call1Off") {
			t.Errorf("%s: direct %s with unbounded %s (use storePair)", fset.Position(call.Pos()), sel.Sel.Name, arg)
		}
		if arg == "int32(i*16)" {
			// Only safe inside an explicit bounded unroll (`nparams <= 8`).
			pos := fset.Position(call.Pos())
			if pos.Line < 4770 || pos.Line > 4805 {
				t.Errorf("%s: direct %s with unbounded %s", pos, sel.Sel.Name, arg)
			}
		}
		return true
	})
}
