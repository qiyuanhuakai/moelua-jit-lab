package arena

import "unsafe"

// Compile-time struct field offsets exported to the native JIT backends for inline
// slab allocation fast paths. All mutations strictly preserve the single-slot hysteresis
// invariant: JIT may only unlink an exhausted head page when nextAvail != 0 (leaving
// classAvail[cls] non-empty), never opens a page, never touches limits/custom resources,
// and exits to Go whenever debt reaches debtThresh.
const (
	JITOffArenaAllocBytes    = int32(unsafe.Offsetof(Arena{}.allocBytes))
	JITOffArenaLiveObjects   = int32(unsafe.Offsetof(Arena{}.liveObjects))
	JITOffArenaClassAvail    = int32(unsafe.Offsetof(Arena{}.classAvail))
	JITOffArenaGCClassAvail  = int32(unsafe.Offsetof(Arena{}.gcClassAvail))

	JITPageMetaSize          = int32(unsafe.Sizeof(pageMeta{}))
	JITOffMetaLiveBitsData   = int32(unsafe.Offsetof(pageMeta{}.liveBits))
	JITOffMetaFreeHead       = int32(unsafe.Offsetof(pageMeta{}.freeHead))
	JITOffMetaPrevAvail      = int32(unsafe.Offsetof(pageMeta{}.prevAvail))
	JITOffMetaNextAvail      = int32(unsafe.Offsetof(pageMeta{}.nextAvail))
	JITOffMetaBumpOff        = int32(unsafe.Offsetof(pageMeta{}.bumpOff))
	JITOffMetaCapWords       = int32(unsafe.Offsetof(pageMeta{}.capWords))
	JITOffMetaLiveCount      = int32(unsafe.Offsetof(pageMeta{}.liveCount))
	JITOffMetaClass          = int32(unsafe.Offsetof(pageMeta{}.class))
	JITOffMetaInAvail        = int32(unsafe.Offsetof(pageMeta{}.inAvail))

	JITOffCollectorCurrentWhite = int32(unsafe.Offsetof(Collector{}.currentWhite))
	JITOffCollectorAllGC        = int32(unsafe.Offsetof(Collector{}.allgc))
	JITOffCollectorGrayAgain    = int32(unsafe.Offsetof(Collector{}.grayAgain))
	JITOffCollectorDebt         = int32(unsafe.Offsetof(Collector{}.debt))
	JITOffCollectorDebtThresh   = int32(unsafe.Offsetof(Collector{}.debtThresh))

	JITOffLedgerLive = int32(unsafe.Offsetof(Ledger{}.live))

	JITOffGCHdrNext  = int32(unsafe.Offsetof(GCHeader{}.Next))
	JITOffGCHdrKind  = int32(unsafe.Offsetof(GCHeader{}.Kind))
	JITOffGCHdrMark  = int32(unsafe.Offsetof(GCHeader{}.Mark))
	JITOffGCHdrClass = int32(unsafe.Offsetof(GCHeader{}.Class))
	JITOffGCHdrFlags = int32(unsafe.Offsetof(GCHeader{}.Flags))
	JITOffWorkLink   = int32(unsafe.Offsetof(WorkHeader{}.link))
)

// ClassInfo returns segregated size class metadata for inline JIT slab allocation.
func ClassInfo(size int) (cls uint8, need int, words uint16, wordsInv uint32) {
	cls, need = SizeClassFor(size)
	if cls == LargeClass {
		return cls, need, 0, 0
	}
	return cls, need, classWords[cls], classWordsInv[cls]
}

// PageMetaPtr returns the base address of a.pageMeta[0] (rooted by State.arena).
func (a *Arena) PageMetaPtr() uintptr {
	return uintptr(unsafe.Pointer(unsafe.SliceData(a.pageMeta)))
}

// CanFastJITAlloc reports whether inline JIT slab allocation is permitted on c.
func (c *Collector) CanFastJITAlloc() bool {
	if c == nil || c.arena == nil {
		return false
	}
	a := c.arena
	l := a.ledger
	return a.limit == 0 && a.res == nil && l != nil && l.limit <= 0 && l.collector == c && !c.IsInternallyStopped() && c.mode == ModeIncremental
}
