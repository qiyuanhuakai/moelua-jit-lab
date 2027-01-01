package ir

import "testing"

// Four FP values live simultaneously. A fifth register can keep the loop
// invariant pinned too. With only four, spill the invariant only if the
// body's expected reload savings exceed its use count.
func TestFPReserveBalancesReloads(t *testing.T) {
	for _, tc := range []struct {
		name           string
		regs, uses     int
		spillInvariant bool
	}{
		{"pressure", 4, 1, true},
		{"hot invariant", 4, 8, false},
		{"spare register", 5, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &Block{}
			reg := &LoopRegion{Blocks: []*Block{b}, Preheader: []Inst{{ID: 0, Op: OpUnboxFloat, Type: TFloat}}, NextVal: 1}
			emit := func(op Op, args ...ValID) ValID {
				ins := Inst{ID: reg.NextVal, Op: op, Type: TFloat, NumArgs: uint8(len(args))}
				copy(ins.Args[:], args)
				b.Insts = append(b.Insts, ins)
				reg.NextVal++
				return ins.ID
			}
			a, c, d, e := emit(OpConstFloat), emit(OpConstFloat), emit(OpConstFloat), emit(OpConstFloat)
			sq := emit(OpMulF, e, e)
			x := emit(OpAddF, a, c)
			y := emit(OpAddF, d, sq)
			sum := emit(OpAddF, x, y)
			for i := 0; i < tc.uses; i++ {
				sum = emit(OpAddF, sum, 0)
			}
			alloc := AllocateRegisters(reg, 6, tc.regs, 8)
			if alloc == nil {
				t.Fatal("allocation failed")
			}
			if (alloc.ValLoc[0].Spill >= 0) != tc.spillInvariant {
				t.Fatalf("invariant location %+v", alloc.ValLoc[0])
			}
			if tc.spillInvariant || tc.regs > 4 {
				for _, l := range alloc.ValLoc[1:] {
					if l.Phys < 0 {
						t.Fatalf("unexpected body spill: %+v", alloc.ValLoc)
					}
				}
			}
		})
	}
}
