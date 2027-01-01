package arena

import "testing"

// spareFixture allocates n MaxSmallSize objects and groups them by backing page,
// separating full 64 KiB pages (spare-page candidates) from compact single-slot pages.
type spareFixture struct {
	full  [][]ObjRef // per full 64 KiB page, in allocation order
	small [][]ObjRef // per < PageSize page
}

func allocSpareFixture(t *testing.T, a *Arena, n int) spareFixture {
	t.Helper()
	byPID := map[uint32][]ObjRef{}
	var order []uint32
	for range n {
		r, err := a.AllocZeroed(MaxSmallSize)
		if err != nil {
			t.Fatal(err)
		}
		pid, _ := splitPageRef(r)
		if _, ok := byPID[pid]; !ok {
			order = append(order, pid)
		}
		byPID[pid] = append(byPID[pid], r)
	}
	var f spareFixture
	for _, pid := range order {
		if len(a.pages[pid]) == PageSize {
			f.full = append(f.full, byPID[pid])
		} else {
			f.small = append(f.small, byPID[pid])
		}
	}
	return f
}

func freeAll(a *Arena, refs []ObjRef) {
	for _, r := range refs {
		a.Free(r)
	}
}

// checkSpareAccounting verifies BackingBytes() includes every spare page buffer *and*
// bitmap, and that standalone backing/bitmap counters exclude cached spares exactly.
func checkSpareAccounting(t *testing.T, a *Arena) {
	t.Helper()
	var standaloneBytes, standaloneBits int64
	for pid := 1; pid < len(a.pages); pid++ {
		m := &a.pageMeta[pid]
		if !m.active || m.sharedSlab {
			continue
		}
		standaloneBytes += int64(len(a.pages[pid]))
		standaloneBits += int64(len(m.liveBits)) * 8
	}
	if standaloneBytes != a.backingSlabBytes || standaloneBits != a.bitmapBytes {
		t.Fatalf("standalone accounting drift: bytes=%d/%d bits=%d/%d",
			standaloneBytes, a.backingSlabBytes, standaloneBits, a.bitmapBytes)
	}
	want := a.backingSlabBytes + a.sharedSlabBytes
	for i := range a.sparePageN {
		sp := a.sparePages[i]
		if len(sp.buf) != PageSize {
			t.Fatalf("sparePages[%d] len=%d, want %d", i, len(sp.buf), PageSize)
		}
		for _, w := range sp.bits {
			if w != 0 {
				t.Fatalf("sparePages[%d] bitmap not zeroed", i)
			}
		}
		want += int64(len(sp.buf)) + int64(cap(sp.bits))*8
	}
	for i := a.sparePageN; i < len(a.sparePages); i++ {
		if a.sparePages[i].buf != nil || a.sparePages[i].bits != nil {
			t.Fatalf("evicted sparePages[%d] still pins buffers", i)
		}
	}
	for i := range a.spareSmall {
		want += int64(len(a.spareSmall[i].buf)) + int64(cap(a.spareSmall[i].bits))*8
	}
	for i := 1; i < len(a.largeSpans); i++ {
		want += int64(a.largeSpans[i].size)
	}
	if got := a.BackingBytes(); got != want {
		t.Fatalf("BackingBytes=%d, want %d (spares=%d)", got, want, a.sparePageN)
	}
}

// HIGH #1 + MEDIUM #3: when the last live page is a shared-slab sub-page, freeing it
// must still trim sparePages to <= 1, and BackingBytes must count spare bitmaps.
func TestSparePagesCappedWhenSharedSlabEmpties(t *testing.T) {
	a := New()
	defer a.Close()
	s1, err := a.AllocZeroed(16)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := a.AllocZeroed(64)
	if err != nil {
		t.Fatal(err)
	}
	a.CompactSnapshot()
	if a.sharedSlabPages != 2 {
		t.Fatalf("sharedSlabPages=%d, want 2", a.sharedSlabPages)
	}

	f := allocSpareFixture(t, a, 40)
	if len(f.full) < 16 {
		t.Fatalf("fixture produced only %d full pages", len(f.full))
	}
	for i := len(f.full) - 1; i >= 0; i-- {
		freeAll(a, f.full[i])
		checkSpareAccounting(t, a)
	}
	for _, p := range f.small {
		freeAll(a, p)
		checkSpareAccounting(t, a)
	}
	if a.ActivePages() != 2 || a.sparePageN > 1 {
		t.Fatalf("precondition: want 2 shared pages + <= 1 spare, got pages=%d spares=%d", a.ActivePages(), a.sparePageN)
	}

	a.Free(s1)
	a.Free(s2)
	if a.ActivePages() != 0 || a.sharedSlabPages != 0 {
		t.Fatalf("ActivePages=%d sharedSlabPages=%d, want 0", a.ActivePages(), a.sharedSlabPages)
	}
	if a.sparePageN > 1 {
		t.Fatalf("sparePageN=%d after shared slab emptied, want <= 1", a.sparePageN)
	}
	checkSpareAccounting(t, a)
	if got := a.BackingBytes(); got != PageSize+8 {
		t.Fatalf("BackingBytes=%d, want %d (1 spare page + 1-word bitmap)", got, PageSize+8)
	}
	a.TrimIdle()
	if a.sparePageN != 0 || a.BackingBytes() != 0 {
		t.Fatalf("TrimIdle left spares=%d backing=%d", a.sparePageN, a.BackingBytes())
	}
}

// PERF-EDGE #3: the spare pool scales with activePages: min(8, max(1, activePages/2)).
func TestSparePagesDynamicCap(t *testing.T) {
	t.Run("small", func(t *testing.T) {
		a := New()
		defer a.Close()
		anchor, err := a.AllocZeroed(16)
		if err != nil {
			t.Fatal(err)
		}
		f := allocSpareFixture(t, a, 12)
		for _, p := range f.small {
			freeAll(a, p)
		}
		if len(f.full) < 3 || a.ActivePages() != 1+len(f.full) {
			t.Fatalf("fixture: full=%d pages=%d", len(f.full), a.ActivePages())
		}
		for i := len(f.full) - 1; i >= 0; i-- {
			freeAll(a, f.full[i])
			wantCap := min(len(a.sparePages), max(1, a.ActivePages()/2))
			if a.sparePageN > wantCap || a.sparePageN > 1 {
				t.Fatalf("pages=%d sparePageN=%d, want <= %d (and <= 1 for small States)", a.ActivePages(), a.sparePageN, wantCap)
			}
			checkSpareAccounting(t, a)
		}
		if a.ActivePages() != 1 || a.sparePageN != 1 {
			t.Fatalf("pages=%d spares=%d, want 1/1", a.ActivePages(), a.sparePageN)
		}
		a.Free(anchor)
		if a.ActivePages() != 0 || a.sparePageN > 1 {
			t.Fatalf("empty arena: pages=%d spares=%d", a.ActivePages(), a.sparePageN)
		}
		checkSpareAccounting(t, a)
	})

	t.Run("large", func(t *testing.T) {
		a := New()
		defer a.Close()
		anchor, err := a.AllocZeroed(16)
		if err != nil {
			t.Fatal(err)
		}
		f := allocSpareFixture(t, a, 6+2*40)
		for _, p := range f.small {
			freeAll(a, p)
		}
		if len(f.full) < 40 {
			t.Fatalf("fixture produced only %d full pages", len(f.full))
		}
		// Free 9 full pages while activePages stays >= 16: pool fills to exactly 8.
		for i := range 9 {
			freeAll(a, f.full[len(f.full)-1-i])
			checkSpareAccounting(t, a)
		}
		if a.sparePageN != len(a.sparePages) {
			t.Fatalf("busy arena (pages=%d) cached %d spares, want %d", a.ActivePages(), a.sparePageN, len(a.sparePages))
		}
		backing, meta := a.BackingBytes(), a.MetadataBytes()
		// Re-allocating a full page must reuse a spare (no new Go allocation in BackingBytes).
		r1, err := a.AllocZeroed(MaxSmallSize)
		if err != nil {
			t.Fatal(err)
		}
		r2, err := a.AllocZeroed(MaxSmallSize)
		if err != nil {
			t.Fatal(err)
		}
		// The reused spare's 1-word bitmap moves from BackingBytes (spare) to MetadataBytes (active).
		if a.sparePageN != len(a.sparePages)-1 || a.BackingBytes() != backing-8 || a.MetadataBytes() != meta+8 {
			t.Fatalf("spare reuse: spares=%d backing=%d/%d meta=%d/%d",
				a.sparePageN, a.BackingBytes(), backing-8, a.MetadataBytes(), meta+8)
		}
		checkSpareAccounting(t, a)
		a.Free(r1)
		a.Free(r2)
		// Drain the rest: the pool shrinks as activePages falls, ending at <= 1.
		for i := len(f.full) - 10; i >= 0; i-- {
			freeAll(a, f.full[i])
			wantCap := min(len(a.sparePages), max(1, a.ActivePages()/2))
			if a.sparePageN > wantCap {
				t.Fatalf("pages=%d sparePageN=%d, want <= %d", a.ActivePages(), a.sparePageN, wantCap)
			}
			checkSpareAccounting(t, a)
		}
		a.Free(anchor)
		if a.ActivePages() != 0 || a.sparePageN > 1 {
			t.Fatalf("empty arena: pages=%d spares=%d", a.ActivePages(), a.sparePageN)
		}
		checkSpareAccounting(t, a)
	})
}

// Reproduces the v0.3.26 audit bug: when full 64 KiB pages are freed while enough
// non-PageSize small pages keep activePages >= 16, sparePageN fills to 8. Subsequently
// freeing those small pages down to activePages == 1 must still trim sparePageN to 1.
func TestSparePagesTrimmedWhenSmallPagesDropActivePages(t *testing.T) {
	a := New()
	defer a.Close()
	anchor, err := a.AllocZeroed(16)
	if err != nil {
		t.Fatal(err)
	}
	// Open 16+ active non-PageSize small pages (class for 128B..512B initial pages is < PageSize).
	var smallRefs []ObjRef
	var smallByPage [][]ObjRef
	seen := map[uint32]int{}
	for sz := 32; len(smallByPage) < 16 && sz <= MaxSmallSize/2; sz += 16 {
		for range 128 {
			r, err := a.AllocZeroed(sz)
			if err != nil {
				t.Fatal(err)
			}
			pid, _ := splitPageRef(r)
			if len(a.pages[pid]) == PageSize {
				a.Free(r)
				continue
			}
			if idx, ok := seen[pid]; ok {
				smallByPage[idx] = append(smallByPage[idx], r)
			} else {
				seen[pid] = len(smallByPage)
				smallByPage = append(smallByPage, []ObjRef{r})
			}
			smallRefs = append(smallRefs, r)
			break
		}
	}
	_ = smallRefs
	if len(smallByPage) < 16 {
		// Fall back to allocating distinct small-page classes (one page per class).
		t.Fatalf("expected >= 16 small pages, got %d", len(smallByPage))
	}
	f := allocSpareFixture(t, a, 24)
	for _, p := range f.small {
		freeAll(a, p)
	}
	if len(f.full) < 8 {
		t.Fatalf("expected >= 8 full pages, got %d", len(f.full))
	}
	for i := len(f.full) - 1; i >= 0; i-- {
		freeAll(a, f.full[i])
		checkSpareAccounting(t, a)
	}
	if a.sparePageN != len(a.sparePages) {
		t.Fatalf("expected 8 cached spares while %d small pages active, got %d", a.ActivePages(), a.sparePageN)
	}
	// Now free the non-PageSize small pages down to activePages == 1 (anchor only).
	for _, refs := range smallByPage {
		freeAll(a, refs)
		wantCap := min(len(a.sparePages), max(1, a.ActivePages()/2))
		if a.sparePageN > wantCap {
			t.Fatalf("after freeing small page (activePages=%d): sparePageN=%d, want <= %d", a.ActivePages(), a.sparePageN, wantCap)
		}
		checkSpareAccounting(t, a)
	}
	if a.ActivePages() != 1 || a.sparePageN != 1 {
		t.Fatalf("activePages=%d sparePageN=%d, want 1/1", a.ActivePages(), a.sparePageN)
	}
	if got := a.BackingBytes(); got > PageSize+16384 {
		t.Fatalf("BackingBytes=%d too large after shrinking to 1 active small page + 1 spare", got)
	}
	a.Free(anchor)
	if a.ActivePages() != 0 || a.sparePageN > 1 {
		t.Fatalf("empty arena: activePages=%d sparePageN=%d", a.ActivePages(), a.sparePageN)
	}
	checkSpareAccounting(t, a)
}
