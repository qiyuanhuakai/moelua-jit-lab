package execmem

import (
	"errors"
	"math"
	"runtime"
	"sync"
	"testing"
)

func TestAllocSealFree(t *testing.T) {
	if !Supported() {
		if _, err := Alloc(64); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("expected ErrUnsupported on unsupported build, got %v", err)
		}
		return
	}

	if _, err := Alloc(0); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Alloc(0) = %v, want ErrInvalidSize", err)
	}
	if _, err := Alloc(-16); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Alloc(-16) = %v, want ErrInvalidSize", err)
	}
	if _, err := Alloc(math.MaxInt); !errors.Is(err, ErrInvalidSize) {
		t.Fatalf("Alloc(math.MaxInt) = %v, want ErrInvalidSize", err)
	}

	r, err := Alloc(64)
	if err != nil {
		t.Fatalf("Alloc(64) failed: %v", err)
	}
	defer r.Free()

	if r.Size() < 64 {
		t.Fatalf("unexpected region size %d", r.Size())
	}
	buf := r.Bytes()
	if len(buf) != r.Size() {
		t.Fatalf("len(Bytes()) = %d, want %d", len(buf), r.Size())
	}
	buf[0] = 0x90

	addr, err := r.Seal()
	if err != nil {
		t.Fatalf("Seal failed: %v", err)
	}
	if addr == 0 || addr != r.Addr() {
		t.Fatalf("unexpected sealed addr=%#x r.Addr()=%#x", addr, r.Addr())
	}
	if !r.Sealed() {
		t.Fatalf("expected Sealed() == true")
	}
	if r.Bytes() != nil {
		t.Fatalf("Bytes() must return nil after Seal() to enforce W^X")
	}
	if _, err := r.Seal(); !errors.Is(err, ErrAlreadySealed) {
		t.Fatalf("second Seal() = %v, want ErrAlreadySealed", err)
	}

	r.Free()
	r.Free() // idempotent
	if r.Addr() != 0 || r.Sealed() || r.Bytes() != nil {
		t.Fatalf("expected zeroed state after Free()")
	}
}

func TestCleanupUnfreedRegion(t *testing.T) {
	if !Supported() {
		t.Skip("execmem unsupported on this platform")
	}
	func() {
		r, err := Alloc(64)
		if err != nil {
			t.Fatalf("Alloc failed: %v", err)
		}
		if _, err := r.Seal(); err != nil {
			t.Fatalf("Seal failed: %v", err)
		}
		// Intentionally drop without calling Free to exercise runtime.AddCleanup.
	}()
	runtime.GC()
	runtime.GC()
}

func TestSlabDisjointRegionsRolloverOversizedAndConcurrent(t *testing.T) {
	if !Supported() {
		t.Skip("execmem unsupported on this platform")
	}

	slabSize := execSlabBytes()

	// (a) Multiple disjoint Regions carved from one slab with independent Seal/Free.
	r1, err := Alloc(128)
	if err != nil {
		t.Fatalf("Alloc r1: %v", err)
	}
	r2, err := Alloc(128)
	if err != nil {
		r1.Free()
		t.Fatalf("Alloc r2: %v", err)
	}
	if r1.slab == nil || r2.slab == nil {
		r1.Free()
		r2.Free()
		t.Fatalf("expected small regions to come from slab (r1.slab=%v r2.slab=%v)", r1.slab, r2.slab)
	}
	// If r1 happened to fill the end of a previous slab, allocate r3 so two regions share a slab.
	if r1.slab != r2.slab {
		r1.Free()
		r1 = r2
		r2, err = Alloc(128)
		if err != nil {
			r1.Free()
			t.Fatalf("Alloc r2 (same slab): %v", err)
		}
	}
	if r1.slab != r2.slab {
		r1.Free()
		r2.Free()
		t.Fatalf("expected consecutive small regions to share one slab")
	}
	if r1.Addr()+uintptr(r1.Size()) > r2.Addr() && r2.Addr()+uintptr(r2.Size()) > r1.Addr() {
		r1.Free()
		r2.Free()
		t.Fatalf("slab regions overlap: [%#x..%#x) vs [%#x..%#x)",
			r1.Addr(), r1.Addr()+uintptr(r1.Size()), r2.Addr(), r2.Addr()+uintptr(r2.Size()))
	}
	r1.Bytes()[0] = 0x90
	r2.Bytes()[0] = 0xC3
	if _, err := r1.Seal(); err != nil {
		r1.Free()
		r2.Free()
		t.Fatalf("Seal r1: %v", err)
	}
	if r1.Bytes() != nil || !r1.Sealed() {
		r1.Free()
		r2.Free()
		t.Fatalf("r1 not sealed with nil Bytes()")
	}
	// r2 is on a disjoint OS page and must remain writable until sealed.
	if r2.Sealed() || r2.Bytes() == nil || r2.Bytes()[0] != 0xC3 {
		r1.Free()
		r2.Free()
		t.Fatalf("sealing r1 disturbed disjoint r2")
	}
	r1.Free()
	if _, err := r2.Seal(); err != nil {
		r2.Free()
		t.Fatalf("Seal r2 after r1.Free(): %v", err)
	}
	r2.Free()

	// (b) Slab rollover (> slabSize total) releases the old slab once all its regions are freed.
	first, err := Alloc(64)
	if err != nil {
		t.Fatalf("Alloc first: %v", err)
	}
	oldSlab := first.slab
	if oldSlab == nil {
		first.Free()
		t.Fatalf("expected first region to use a slab")
	}
	var held []*Region
	held = append(held, first)
	chunk := slabSize / 4
	if chunk < 4096 {
		chunk = 4096
	}
	rolled := false
	for range 12 {
		r, err := Alloc(chunk)
		if err != nil {
			for _, h := range held {
				h.Free()
			}
			t.Fatalf("Alloc rollover chunk: %v", err)
		}
		if _, err := r.Seal(); err != nil {
			r.Free()
			for _, h := range held {
				h.Free()
			}
			t.Fatalf("Seal rollover chunk: %v", err)
		}
		held = append(held, r)
		if r.slab != oldSlab {
			rolled = true
			break
		}
	}
	if !rolled {
		for _, h := range held {
			h.Free()
		}
		t.Fatalf("expected slab rollover after allocating > %d bytes", slabSize)
	}
	for _, h := range held {
		h.Free()
	}
	if got := oldSlab.live.Load(); got != 0 {
		t.Fatalf("rolled-over slab still has live=%d after freeing all its regions", got)
	}

	// (c) Oversized (>= slabSize) direct mapping fallback (slab == nil).
	big, err := Alloc(slabSize)
	if err != nil {
		t.Fatalf("Alloc oversized(%d): %v", slabSize, err)
	}
	if big.slab != nil {
		big.Free()
		t.Fatalf("expected oversized region (>= %d) to bypass slab", slabSize)
	}
	if big.Size() < slabSize {
		big.Free()
		t.Fatalf("oversized region Size()=%d < %d", big.Size(), slabSize)
	}
	big.Bytes()[0] = 0x90
	if _, err := big.Seal(); err != nil {
		big.Free()
		t.Fatalf("Seal oversized: %v", err)
	}
	big.Free()

	// (d) Concurrent multi-goroutine Alloc/Seal/Free stress (exercised under -race).
	const workers = 8
	const iters = 40
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for g := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range iters {
				sz := 64 + ((id+i)%5)*2048
				r, err := Alloc(sz)
				if err != nil {
					errCh <- err
					return
				}
				buf := r.Bytes()
				buf[0] = byte(id)
				buf[len(buf)-1] = byte(i)
				if _, err := r.Seal(); err != nil {
					r.Free()
					errCh <- err
					return
				}
				r.Free()
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Alloc/Seal/Free failed: %v", err)
	}
}
