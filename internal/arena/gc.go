package arena

import (
	"errors"
	"math"
	"math/bits"
	"unsafe"
)

// ErrGCStopped is returned when GC control is invoked while the collector is internally
// stopped (during GC work, a __gc finalizer, or State.Close teardown), matching PUC-Rio
// lapi.c:lua_gc returning -1 under GCSTPGC | GCSTPCLS.
var ErrGCStopped = errors.New("moelua: GC control unavailable while collector is internally stopped")

// GCState identifies the current phase of the incremental Lua 5.5.1 GC state machine
// (matching third_party/lua/lgc.h).
type GCState uint8

const (
	GCSPropagate GCState = iota
	GCSEnterAtomic
	GCSAtomic
	GCSSwpAllGC
	GCSSwpFinObj
	GCSSwpToBeFnz
	GCSSwpEnd
	GCSCallFin
	GCSPause
)

// GCMode identifies the active collection mode (matching KGC_INC / KGC_GENMINOR / KGC_GENMAJOR).
type GCMode uint8

const (
	ModeIncremental GCMode = iota
	ModeGenMinor
	ModeGenMajor
)

// WeakKind classifies a table's weak-reference mode during GC traversal.
type WeakKind uint8

const (
	WeakNone   WeakKind = iota
	WeakKeys            // ephemeron ('k')
	WeakValues          // weak values ('v')
	WeakAll             // weak keys and values ('kv')
)

// Lua 5.5.1 GC parameter indices (matching LUA_GCP*).
const (
	ParamMinorMul = iota
	ParamMajorMinor
	ParamMinorMajor
	ParamPause
	ParamStepMul
	ParamStepSize
	numGCParams
)

const (
	gcSweepMax = 20 // max objects swept per incremental singlestep (GCSWEEPMAX)
	cwuFin     = 10 // work units charged per finalizer invocation (CWUFIN)

	sweepListNone uint8 = iota
	sweepListAllGC
	sweepListFinObj
	sweepListToBeFnz
)

const (
	stepResAborted int64 = -4
	stepRes2Pause  int64 = -3
	stepResAtomic  int64 = -2
	stepRes2Minor  int64 = -1
)

// CodeGCParam encodes a GC parameter matching Lua 5.5.1 lobject.c:luaO_codeparam
// (4-bit exponent + 4-bit mantissa).
func CodeGCParam(p uint64) byte {
	const maxParam = (uint64(0x1F) << (0xF - 7 - 1)) * 100
	if p >= maxParam {
		return 0xFF
	}
	q := (p*128 + 99) / 100
	if q < 0x10 {
		return byte(q)
	}
	log := uint(bits.Len64(q) - 5)
	return byte(((q >> log) - 0x10) | (uint64(log+1) << 4))
}

// ApplyGCParam applies an encoded GC parameter to x matching Lua 5.5.1 lobject.c:luaO_applyparam.
func ApplyGCParam(p byte, x int64) int64 {
	if x <= 0 {
		return 0
	}
	m := int64(p & 0xF)
	e := int(p >> 4)
	if e > 0 {
		e--
		m += 0x10
	}
	e -= 7
	if e >= 0 {
		if x < (math.MaxInt64/0x1F)>>uint(e) {
			return (x * m) << uint(e)
		}
		return math.MaxInt64
	}
	sh := uint(-e)
	if x < math.MaxInt64/0x1F {
		return (x * m) >> sh
	}
	if (x >> sh) < math.MaxInt64/0x1F {
		return (x >> sh) * m
	}
	return math.MaxInt64
}

// Callbacks bridges object-layout-specific traversal, weak clearing, finalization,
// and cleanup into the generic Arena Lua 5.5.1 GC engine.
type Callbacks struct {
	// MarkRoots marks all root objects at the start of an incremental cycle and during atomic.
	MarkRoots func(c *Collector)

	// RemarkUpvalues re-marks captured values before traversing grayAgain.
	RemarkUpvalues func(c *Collector)

	// PreSweep optionally runs at the end of atomic() right after resurrection & weak-table
	// clearing and right before flipping currentWhite and sweeping. At this point every
	// surviving object (including resurrected finalizables and old-gen objects) is non-White
	// and every soon-to-be-freed object is White (ideal for pruning inline caches, shape
	// transition caches, and dead hash keys).
	PreSweep func(c *Collector)

	// AuxBytes optionally returns the number of auxiliary raw Arena bytes owned exclusively
	// by ref (e.g. a table's backing array/hash/slots or a thread's stack/frames) so
	// gcMarked and generational Old1 promotion accounting match Arena.AllocBytes().
	AuxBytes func(a *Arena, ref ObjRef) int64

	// Traverse marks outgoing ObjRefs from ref (which has already been popped from gray
	// and turned Black unless it is a thread or weak table). Returns work units (>= 1).
	Traverse func(c *Collector, ref ObjRef) int64

	// TraverseEphemeron propagates marks from non-white keys to values in an ephemeron table
	// and must report the table's remaining weak state via Collector.MarkEphemeron(ref, hasWW, hasClears).
	// dir alternates 0/1 across convergence passes. Returns true iff any value was marked.
	TraverseEphemeron func(c *Collector, ref ObjRef, dir int) bool

	// ClearByKeys clears entries with unmarked (non-string) keys from weak-k / all-weak table ref.
	ClearByKeys func(c *Collector, ref ObjRef)

	// ClearByValues clears entries with unmarked (non-string) values from weak-v / all-weak table ref.
	ClearByValues func(c *Collector, ref ObjRef)

	// IsThread reports whether ref is a coroutine/thread (threads remain gray on grayAgain
	// across generational cycles and are always re-traversed in atomic).
	IsThread func(ref ObjRef) bool

	// IsOpenUpval reports whether ref is an open upvalue (kept gray rather than black).
	IsOpenUpval func(ref ObjRef) bool

	// MarkLeaf optionally handles leaf objects (e.g. strings, 0-uvalue userdata, closed upvalues)
	// directly inside MarkObject without pushing them onto the gray stack. Return true if handled.
	MarkLeaf func(c *Collector, ref ObjRef) bool

	// FreeObject releases any auxiliary arena buffers, intern table entries, or GoRefs handles
	// owned by ref, and frees ref from the Arena. If nil, Collector calls a.Free(ref) directly.
	FreeObject func(a *Arena, ref ObjRef)

	// MarkAndClassify optionally replaces AuxBytes + MarkLeaf + IsOpenUpval in a single call
	// when marking ref (already resolved to ptr and hdr). Return true if ref was fully handled
	// (caller must NOT push ref onto c.gray).
	MarkAndClassify func(c *Collector, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) bool

	// FreeObjectFast optionally frees dead object ref (already resolved to ptr and hdr)
	// without immediately updating the Ledger. Return (liveFreed, true) to let the caller
	// batch Ledger updates, or (0, false) to have the caller flush pending Ledger updates
	// and fall back to FreeObject.
	FreeObjectFast func(a *Arena, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) (liveFreed int64, handled bool)

	// CanRunFinalizer optionally verifies before popping an entry from tobefnz that the VM
	// has sufficient C-call depth, CallFrames, and Lua stack slots (matching ldo.c:luaD_checkminstack).
	// Checked during normal/generational GC cycles; bypassed during FreeAll on State.Close.
	CanRunFinalizer func(c *Collector) bool

	// RunFinalizer invokes the __gc finalizer for ref (already moved back onto allgc with
	// MarkFinalized cleared). Returns true iff the running coroutine closed itself, aborting
	// remaining finalizer dispatch and leaving GCSTPGC set (matching lgc.c:GCTM longjmp).
	RunFinalizer func(c *Collector, ref ObjRef) bool

	// CheckSizes optionally shrinks internal tables (e.g. string intern table) at GCSswpend
	// when not in emergency mode.
	CheckSizes func(c *Collector)
}

// CollectorHooks is the zero-closure interface alternative to Callbacks.
// Implementations embed no per-instance function pointers, eliminating 17 heap-allocated
// bound-method closures and shrinking Collector by 120 bytes per State.
type CollectorHooks interface {
	MarkRoots(c *Collector)
	RemarkUpvalues(c *Collector)
	PreSweep(c *Collector)
	AuxBytes(a *Arena, ref ObjRef) int64
	Traverse(c *Collector, ref ObjRef, header *WorkHeader) int64
	TraverseEphemeron(c *Collector, ref ObjRef, dir int) bool
	ClearByKeys(c *Collector, ref ObjRef)
	ClearByValues(c *Collector, ref ObjRef)
	IsThread(ref ObjRef) bool
	IsOpenUpval(ref ObjRef) bool
	MarkLeaf(c *Collector, ref ObjRef) bool
	FreeObject(a *Arena, ref ObjRef)
	MarkAndClassify(c *Collector, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) bool
	FreeObjectFast(a *Arena, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) (liveFreed int64, handled bool)
	SweepWordAux(a *Arena, wordBase unsafe.Pointer, stride uintptr, pid, baseSlot uint32, cwWords uint16, deadMask uint64) (auxLiveFreed int64, slowMask uint64)
	CanRunFinalizer(c *Collector) bool
	RunFinalizer(c *Collector, ref ObjRef) bool
	CheckSizes(c *Collector)
}

type callbacksHooks struct {
	cb Callbacks
}

func (h *callbacksHooks) MarkRoots(c *Collector) {
	if h.cb.MarkRoots != nil {
		h.cb.MarkRoots(c)
	}
}
func (h *callbacksHooks) RemarkUpvalues(c *Collector) {
	if h.cb.RemarkUpvalues != nil {
		h.cb.RemarkUpvalues(c)
	}
}
func (h *callbacksHooks) PreSweep(c *Collector) {
	if h.cb.PreSweep != nil {
		h.cb.PreSweep(c)
	}
}
func (h *callbacksHooks) AuxBytes(a *Arena, ref ObjRef) int64 {
	if h.cb.AuxBytes != nil {
		return h.cb.AuxBytes(a, ref)
	}
	return 0
}
func (h *callbacksHooks) Traverse(c *Collector, ref ObjRef, header *WorkHeader) int64 {
	if h.cb.Traverse != nil {
		return h.cb.Traverse(c, ref)
	}
	return 0
}
func (h *callbacksHooks) TraverseEphemeron(c *Collector, ref ObjRef, dir int) bool {
	if h.cb.TraverseEphemeron != nil {
		return h.cb.TraverseEphemeron(c, ref, dir)
	}
	return false
}
func (h *callbacksHooks) ClearByKeys(c *Collector, ref ObjRef) {
	if h.cb.ClearByKeys != nil {
		h.cb.ClearByKeys(c, ref)
	}
}
func (h *callbacksHooks) ClearByValues(c *Collector, ref ObjRef) {
	if h.cb.ClearByValues != nil {
		h.cb.ClearByValues(c, ref)
	}
}
func (h *callbacksHooks) IsThread(ref ObjRef) bool {
	return h.cb.IsThread != nil && h.cb.IsThread(ref)
}
func (h *callbacksHooks) IsOpenUpval(ref ObjRef) bool {
	return h.cb.IsOpenUpval != nil && h.cb.IsOpenUpval(ref)
}
func (h *callbacksHooks) MarkLeaf(c *Collector, ref ObjRef) bool {
	return h.cb.MarkLeaf != nil && h.cb.MarkLeaf(c, ref)
}
func (h *callbacksHooks) FreeObject(a *Arena, ref ObjRef) {
	if h.cb.FreeObject != nil {
		h.cb.FreeObject(a, ref)
		return
	}
	a.Free(ref)
}
func (h *callbacksHooks) MarkAndClassify(c *Collector, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) bool {
	if h.cb.MarkAndClassify != nil {
		return h.cb.MarkAndClassify(c, ref, ptr, hdr)
	}
	if aux := h.AuxBytes(c.arena, ref); aux > 0 {
		c.gcMarked += aux
	}
	if h.MarkLeaf(c, ref) {
		if h.IsOpenUpval(ref) {
			hdr.SetGray()
		} else {
			hdr.SetBlack()
		}
		return true
	}
	return false
}
func (h *callbacksHooks) FreeObjectFast(a *Arena, ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) (int64, bool) {
	if h.cb.FreeObjectFast != nil {
		return h.cb.FreeObjectFast(a, ref, ptr, hdr)
	}
	return 0, false
}
func (h *callbacksHooks) SweepWordAux(a *Arena, wordBase unsafe.Pointer, stride uintptr, pid, baseSlot uint32, cwWords uint16, deadMask uint64) (int64, uint64) {
	if h.cb.FreeObject == nil && h.cb.FreeObjectFast == nil {
		return 0, 0
	}
	return 0, deadMask
}
func (h *callbacksHooks) CanRunFinalizer(c *Collector) bool {
	return h.cb.CanRunFinalizer == nil || h.cb.CanRunFinalizer(c)
}
func (h *callbacksHooks) RunFinalizer(c *Collector, ref ObjRef) bool {
	return h.cb.RunFinalizer != nil && h.cb.RunFinalizer(c, ref)
}
func (h *callbacksHooks) CheckSizes(c *Collector) {
	if h.cb.CheckSizes != nil {
		h.cb.CheckSizes(c)
	}
}

// Collector implements PUC-Rio Lua 5.5.1's per-State incremental tri-color mark-sweep
// and generational minor/major garbage collector directly over a noscan Arena.
type Collector struct {
	arena  *Arena
	ledger *Ledger
	hooks  CollectorHooks

	state         GCState
	mode          GCMode
	currentWhite  uint8
	running       bool
	inGC          bool
	gcStoppedByGC bool // PUC-Rio GCSTPGC: set during __gc, stays set if coroutine self-closes out of GCTM
	emergency     bool
	closing       bool
	freedAll      bool
	finDepth      uint16 // live call-stack nesting inside RunFinalizer (for re-entrant Close)

	// Intrusive GC object lists linked via GCHeader.Next (zero Go pointers).
	allgc   ObjRef
	finobj  ObjRef
	tobefnz ObjRef
	fixedgc ObjRef

	// Generational boundary cursors inside allgc and finobj (exact lgc.c layout).
	survival   ObjRef
	old1       ObjRef
	reallyold  ObjRef
	firstold1  ObjRef
	finobjsur  ObjRef
	finobjold1 ObjRef
	finobjrold ObjRef

	// Incremental sweep cursor (sweepPrev == NullRef points to list head).
	sweepList    uint8
	sweepPrev    ObjRef
	sweepPageID  uint32 // next isGC page ID to sweep in [1..sweepPageEnd)
	sweepPageEnd uint32 // snapshot of len(arena.pages) at enterSweep()
	sweepWordIdx uint16 // next liveBits word index within sweepPageID

	// Intrusive work lists, linked through WorkHeader.link.
	gray, grayAgain          ObjRef
	weak, allWeak, ephemeron ObjRef

	// Pacing and generational promotion accounting (exact lgc.c semantics).
	gcMarked     int64
	gcMajorMinor int64
	debt         int64
	debtThresh   int64
	params       [numGCParams]byte

	// Diagnostic counters for tests and observability.
	minorCycles uint64
	majorCycles uint64
}

// NewCollector creates a Lua 5.5.1 Collector managing GC objects inside a.
func NewCollector(a *Arena, cb Callbacks) *Collector {
	return NewCollectorWithHooks(a, &callbacksHooks{cb: cb})
}

// NewCollectorWithHooks creates a Lua 5.5.1 Collector using a zero-closure CollectorHooks implementation.
func NewCollectorWithHooks(a *Arena, hooks CollectorHooks) *Collector {
	return &Collector{
		arena:        a,
		hooks:        hooks,
		state:        GCSPause,
		mode:         ModeIncremental,
		currentWhite: MarkWhite0,
		running:      true,
		debtThresh:   9600,
		params: [numGCParams]byte{
			CodeGCParam(20),   // minormul
			CodeGCParam(50),   // majorminor
			CodeGCParam(70),   // minormajor
			CodeGCParam(250),  // pause
			CodeGCParam(200),  // stepmul
			CodeGCParam(9600), // stepsize
		},
	}
}

// State returns the current incremental GC state.
func (c *Collector) State() GCState { return c.state }

// Mode returns the current GC mode (ModeIncremental, ModeGenMinor, or ModeGenMajor).
func (c *Collector) Mode() GCMode { return c.mode }

// CurrentWhite returns the active white bit (MarkWhite0 or MarkWhite1).
func (c *Collector) CurrentWhite() uint8 { return c.currentWhite }

// OtherWhite returns the non-current (dead during sweep) white bit.
func (c *Collector) OtherWhite() uint8 { return c.currentWhite ^ MarkWhiteBits }

// IsInternallyStopped reports whether GC control is currently blocked because the
// collector is running GC work, a __gc finalizer (or coroutine self-close out of __gc),
// or State.Close teardown (matching PUC-Rio lapi.c:1175 GCSTPGC | GCSTPCLS).
func (c *Collector) IsInternallyStopped() bool {
	return c.inGC || c.gcStoppedByGC || c.closing
}

// IsRunning reports whether user-controlled automatic GC steps are enabled
// (matching !(gcstp & GCSTPUSR); callers check IsInternallyStopped separately).
func (c *Collector) IsRunning() bool { return c.running }

// Stop pauses automatic GC steps (matching lapi.c:LUA_GCSTOP).
// Returns ErrGCStopped without mutating state when internally stopped.
func (c *Collector) Stop() error {
	if c.IsInternallyStopped() {
		return ErrGCStopped
	}
	c.running = false
	return nil
}

// Restart resumes automatic GC steps and resets pacing debt to 0 (matching lapi.c:LUA_GCRESTART).
// Returns ErrGCStopped without mutating state when internally stopped.
func (c *Collector) Restart() error {
	if c.IsInternallyStopped() {
		return ErrGCStopped
	}
	c.setDebtTarget(0)
	c.running = true
	return nil
}

// InGC reports whether the collector is currently inside a GC step or full cycle.
func (c *Collector) InGC() bool { return c.inGC }

// IsEmergency reports whether the collector is currently inside an emergency GC cycle.
func (c *Collector) IsEmergency() bool { return c.emergency }

// InFinalizer reports whether a __gc finalizer callback is currently on the call stack.
func (c *Collector) InFinalizer() bool { return c.finDepth > 0 }

// IsClosing reports whether FreeAll has begun shutting down this Collector.
func (c *Collector) IsClosing() bool { return c.closing }

// ClearFinalizerGCStop clears the internal GCSTPGC bit after a __gc finalizer call returns
// and before luaE_warnerror emits finalizer-error warnings (matching PUC-Rio lgc.c:987).
// During State.Close teardown, c.closing remains true so GC control stays blocked.
func (c *Collector) ClearFinalizerGCStop() {
	c.gcStoppedByGC = false
}

// CollectorSnapshot captures the intrusive GC list heads of a quiescent Collector
// (in GCSPause, ModeIncremental) so a cloned Arena snapshot can initialize its Collector
// with zero pointer relocation or list reconstruction.
type CollectorSnapshot struct {
	AllGC        ObjRef
	FinObj       ObjRef
	FixedGC      ObjRef
	CurrentWhite uint8
}

// Snapshot returns the current intrusive list heads for template cloning.
func (c *Collector) Snapshot() CollectorSnapshot {
	c.demoteGCPagesToAllGC()
	return CollectorSnapshot{
		AllGC:        c.allgc,
		FinObj:       c.finobj,
		FixedGC:      c.fixedgc,
		CurrentWhite: c.currentWhite,
	}
}

// UnlinkAllGC removes every object matching pred from c.allgc.
// Callers must invoke this only while c is quiescent in GCSPause/ModeIncremental
// (e.g. during Template finalization).
func (c *Collector) UnlinkAllGC(pred func(ObjRef) bool) {
	c.demoteGCPagesToAllGC()
	var prev ObjRef
	a := c.arena
	for cur := c.allgc; cur != NullRef; {
		hdr := a.HeaderFast(cur)
		next := hdr.Next
		if pred(cur) {
			if prev == NullRef {
				c.allgc = next
			} else {
				a.HeaderFast(prev).Next = next
			}
			hdr.Next = NullRef
		} else {
			prev = cur
		}
		cur = next
	}
}

// RestoreSnapshot initializes a fresh Collector from a cloned Arena's template snapshot.
func (c *Collector) RestoreSnapshot(snap CollectorSnapshot) {
	c.allgc = snap.AllGC
	c.finobj = snap.FinObj
	c.fixedgc = snap.FixedGC
	c.tobefnz = NullRef
	c.currentWhite = snap.CurrentWhite
	if c.currentWhite != MarkWhite0 && c.currentWhite != MarkWhite1 {
		c.currentWhite = MarkWhite0
	}
	c.state = GCSPause
	c.mode = ModeIncremental
	c.gcStoppedByGC = false
	c.finDepth = 0
	c.closing = false
	c.freedAll = false
	c.survival, c.old1, c.reallyold, c.firstold1 = NullRef, NullRef, NullRef, NullRef
	c.finobjsur, c.finobjold1, c.finobjrold = NullRef, NullRef, NullRef
	c.sweepList = sweepListNone
	c.sweepPrev = NullRef
	c.sweepPageID = 0
	c.sweepPageEnd = 0
	c.sweepWordIdx = 0
	c.clearGrayLists()
	c.gcMarked = c.liveBytes()
	c.gcMajorMinor = c.gcMarked
	c.setPause()
}

func (c *Collector) totalBytes() int64 {
	if c.ledger != nil {
		return c.ledger.GCBytes()
	}
	return c.arena.AllocBytes()
}

func (c *Collector) liveBytes() int64 {
	if c.ledger != nil {
		return c.ledger.Live()
	}
	return c.arena.AllocBytes()
}

// IsWhite reports whether ref is currently white (unmarked / dead during atomic weak clearing & PreSweep).
func (c *Collector) IsWhite(ref ObjRef) bool {
	return ref != NullRef && AsFast[GCHeader](c.arena, ref).IsWhite()
}

// MinorCycles returns the total number of generational minor collections completed.
func (c *Collector) MinorCycles() uint64 { return c.minorCycles }

// MajorCycles returns the total number of full/incremental atomic cycles completed.
func (c *Collector) MajorCycles() uint64 { return c.majorCycles }

// MarkedBytes returns bytes marked in the last/current cycle (or added old bytes in minor mode).
func (c *Collector) MarkedBytes() int64 { return c.gcMarked }

// SetParam reads (update == false) or updates (update == true) GC parameter idx,
// returning the previous decoded value (matching Lua 5.5 lua_gc(LUA_GCPARAM)) or
// ErrGCStopped when internally stopped. Callers must pass a valid 0 <= idx < numGCParams.
func (c *Collector) SetParam(idx int, val uint64, update bool) (uint64, error) {
	if c.IsInternallyStopped() {
		return 0, ErrGCStopped
	}
	prev := uint64(ApplyGCParam(c.params[idx], 100))
	if update {
		c.params[idx] = CodeGCParam(val)
	}
	return prev, nil
}

// AddDebt records bytes of allocation/growth debt toward the next automatic GC step.
func (c *Collector) AddDebt(bytes int64) {
	if bytes > 0 {
		if c.debt <= math.MaxInt64-bytes {
			c.debt += bytes
		} else {
			c.debt = math.MaxInt64
		}
	}
}

// AdjustDebt applies a signed allocation/reallocation/free byte delta to GC pacing debt
// (matching third_party/lua/lmem.c:154,187,212). Positive deltas advance toward the next
// automatic GC step; negative deltas credit freed bytes back.
func (c *Collector) AdjustDebt(delta int64) {
	next := c.debt + delta
	if (delta >= 0) == (next >= c.debt) {
		c.debt = next
	} else if delta > 0 {
		c.debt = math.MaxInt64
	} else {
		c.debt = math.MinInt64
	}
}

// NeedsStep reports whether automatic GC pacing is due at an official Lua allocation
// safepoint (matching lgc.h:luaC_condGC). When stopped by the user, Step resets debt
// to 20000 bytes once per 20000 bytes allocated (matching lgc.c:1744-1745).
func (c *Collector) NeedsStep() bool {
	return c.debt >= c.debtThresh && !c.inGC && !c.gcStoppedByGC && !c.closing
}

func (c *Collector) setDebtTarget(target int64) {
	if target < 0 {
		target = 0
	}
	c.debt = 0
	c.debtThresh = target
}

func (c *Collector) keepInvariant() bool {
	return c.state <= GCSAtomic
}

func (c *Collector) isSweepPhase() bool {
	return c.state >= GCSSwpAllGC && c.state <= GCSSwpEnd
}

func (c *Collector) useGCPage() bool {
	a := c.arena
	return c.mode == ModeIncremental && a.limit == 0 && a.res == nil && (a.ledger == nil || a.ledger.limit <= 0)
}

// Alloc allocates a zeroed GC-managed object of at least size bytes in the Arena,
// initializes its GCHeader with currentWhite and AgeNew, links it onto allgc (or
// onto a segregated isGC slab page in incremental mode), and records debt.
// Objects not handled by MarkLeaf must start with WorkHeader.
func (c *Collector) Alloc(size int, kind uint8) (ObjRef, error) {
	if size < int(unsafe.Sizeof(GCHeader{})) || size > MaxAllocSize {
		return NullRef, ErrOutOfMemory
	}
	cls, need := SizeClassFor(size)
	if cls != LargeClass && c.useGCPage() {
		ref, err := c.arena.allocGCClass(cls, need, true)
		if err != nil {
			return NullRef, err
		}
		return c.initGCPageObject(ref, AsFast[GCHeader](c.arena, ref), cls, need, kind), nil
	}
	ref, err := c.arena.allocClass(size, cls, need, true)
	if err != nil {
		return NullRef, err
	}
	// Read c.currentWhite AFTER allocClass so an emergency GC triggered inside
	// allocation cannot leave a stale white bit on the newly allocated object.
	return c.linkNewGCObject(ref, AsFast[GCHeader](c.arena, ref), cls, need, kind), nil
}

// TryAllocActive links a small object only when the current page can supply it
// without growing metadata, calling a resource, or running emergency GC.
func (c *Collector) TryAllocActive(size int, kind uint8) ObjRef {
	if size < int(unsafe.Sizeof(GCHeader{})) || size > MaxAllocSize {
		return NullRef
	}
	cls, need := SizeClassFor(size)
	if cls != LargeClass && c.useGCPage() {
		ref := c.arena.tryActiveGCSlot(cls, need, true)
		if ref == NullRef {
			return NullRef
		}
		return c.initGCPageObject(ref, AsFast[GCHeader](c.arena, ref), cls, need, kind)
	}
	ref := c.arena.tryActiveSlot(cls, need, true)
	if ref == NullRef {
		return NullRef
	}
	return c.linkNewGCObject(ref, AsFast[GCHeader](c.arena, ref), cls, need, kind)
}

// TryAllocActivePair obtains one zeroed GC object and one uninitialized
// raw buffer using existing slab pages. Both allocations commit together.
// Reject misses, limited accounting and any allocation
// that would reach the next automatic GC safepoint.
func (c *Collector) TryAllocActivePair(size int, kind uint8, bufSize int) (ObjRef, ObjRef) {
	if size < int(unsafe.Sizeof(GCHeader{})) || size > MaxSmallSize || bufSize <= 0 || bufSize > MaxSmallSize {
		return NullRef, NullRef
	}
	a := c.arena
	l := a.ledger
	if l == nil || l.collector != c || l.limit > 0 || a.limit > 0 {
		return NullRef, NullRef
	}
	cls, need := SizeClassFor(size)
	bcls, bneed := SizeClassFor(bufSize)
	total := int64(need + bneed)
	if c.mode == ModeIncremental && a.res == nil {
		if a.gcClassAvail[cls] == 0 || a.classAvail[bcls] == 0 ||
			a.allocBytes > math.MaxInt64-total || c.debt >= c.debtThresh-total {
			return NullRef, NullRef
		}
		ref := a.allocSmallFromPage(a.gcClassAvail[cls], cls, need, true)
		buf := a.allocSmallFromPage(a.classAvail[bcls], bcls, bneed, false)
		l.addLiveFast(total)
		c.initGCPageObject(ref, AsFast[GCHeader](a, ref), cls, need, kind)
		return ref, buf
	}
	if a.classAvail[cls] == 0 || a.classAvail[bcls] == 0 ||
		a.allocBytes > math.MaxInt64-total || c.debt >= c.debtThresh-total {
		return NullRef, NullRef
	}
	// If the two requests share a size class, the head page must have
	// two slots (free or unallocated), or another available page must
	// follow it. capWords also covers ramp pages and compact clones.
	if cls == bcls {
		page := &a.pageMeta[a.classAvail[cls]]
		if page.nextAvail == 0 && (uint32(page.liveCount)+2)*uint32(classWords[cls]) > uint32(page.capWords) {
			return NullRef, NullRef
		}
	}
	// Read the head again for the second request. Filling the last
	// slot on the first page unlinks it from classAvail.
	ref := a.allocSmallFromPage(a.classAvail[cls], cls, need, true)
	buf := a.allocSmallFromPage(a.classAvail[bcls], bcls, bneed, false)
	l.addLiveFast(total)
	c.linkNewGCObject(ref, AsFast[GCHeader](a, ref), cls, need, kind)
	return ref, buf
}

// AllocInTx allocates a zeroed GC-managed object inside an active ReserveTx,
// linking it onto allgc with the fresh post-allocation currentWhite.
func (c *Collector) AllocInTx(tx *ReserveTx, size int, kind uint8) (ObjRef, error) {
	if size < int(unsafe.Sizeof(GCHeader{})) || size > MaxAllocSize {
		return NullRef, ErrOutOfMemory
	}
	ref, err := c.arena.AllocInTx(tx, size, true)
	if err != nil {
		return NullRef, err
	}
	return c.LinkNewGCObject(ref, size, kind), nil
}

// LinkNewGCObject initializes hdr on an already-allocated zeroed Arena object and links
// it onto allgc with the current post-allocation white bit and AgeNew.
func (c *Collector) LinkNewGCObject(ref ObjRef, size int, kind uint8) ObjRef {
	cls, need := SizeClassFor(size)
	return c.linkNewGCObject(ref, AsFast[GCHeader](c.arena, ref), cls, need, kind)
}

func (c *Collector) initGCPageObject(ref ObjRef, hdr *GCHeader, cls uint8, need int, kind uint8) ObjRef {
	hdr.Kind = kind
	hdr.Class = cls
	hdr.Mark = (c.currentWhite & MarkWhiteBits) | (AgeNew << AgeShift)
	hdr.Next = NullRef
	if c.arena.ledger == nil {
		c.AddDebt(int64(need))
	}
	return ref
}

func (c *Collector) linkNewGCObject(ref ObjRef, hdr *GCHeader, cls uint8, need int, kind uint8) ObjRef {
	hdr.Kind = kind
	hdr.Class = cls
	hdr.Mark = (c.currentWhite & MarkWhiteBits) | (AgeNew << AgeShift)
	hdr.Next = c.allgc
	c.allgc = ref
	if c.arena.ledger == nil {
		c.AddDebt(int64(need))
	}
	return ref
}

// AddMarked adds auxiliary owned bytes to the collector's marked-byte counter
// during MarkAndClassify callbacks.
func (c *Collector) AddMarked(bytes int64) {
	if bytes > 0 {
		c.gcMarked += bytes
	}
}

// Fix moves the most recently allocated object onto fixedgc so it is never swept
// until FreeAll() (matching luaC_fix).
func (c *Collector) Fix(ref ObjRef) {
	if ref == NullRef {
		return
	}
	if c.arena.isGCPageRef(ref) {
		hdr := c.arena.HeaderFast(ref)
		if hdr.IsFixed() {
			return
		}
		hdr.SetGray()
		hdr.SetAge(AgeOld)
		hdr.SetFixed()
		hdr.Next = c.fixedgc
		c.fixedgc = ref
		return
	}
	if c.allgc != ref {
		return
	}
	hdr := c.arena.HeaderFast(ref)
	c.allgc = hdr.Next
	hdr.SetGray()
	hdr.SetAge(AgeOld)
	hdr.SetFixed()
	hdr.Next = c.fixedgc
	c.fixedgc = ref
}

// MarkObject reports whether it marked a previously white object.
func (c *Collector) MarkObject(ref ObjRef) bool {
	if ref == NullRef {
		return false
	}
	ptr := c.arena.PtrFast(ref)
	hdr := (*GCHeader)(ptr)
	if !hdr.IsWhite() {
		return false
	}
	c.reallyMarkObjectPtr(ref, ptr, hdr)
	return true
}

// MarkRefFast marks ref gray if white using a caller-cached pagePtrs slice
// (valid while no arena page allocation occurs).
func (c *Collector) MarkRefFast(ref ObjRef, pagePtrs []unsafe.Pointer) bool {
	if ref == NullRef {
		return false
	}
	if ref.IsLarge() {
		return c.MarkObject(ref)
	}
	ptr := PtrInPages(pagePtrs, ref)
	hdr := (*GCHeader)(ptr)
	if hdr.Mark&MarkWhiteBits == 0 {
		return false
	}
	c.reallyMarkObjectPtr(ref, ptr, hdr)
	return true
}

// MarkKnownWhitePtr marks a resolved small white object (already verified non-large and white).
func (c *Collector) MarkKnownWhitePtr(ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) {
	c.reallyMarkObjectPtr(ref, ptr, hdr)
}

// MarkWorkPtr marks a resolved small white work object with zero auxiliary bytes
// directly onto c.gray without invoking hooks.MarkAndClassify.
func (c *Collector) MarkWorkPtr(ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) {
	c.gcMarked += int64(classSizes[hdr.Class])
	obj := (*WorkHeader)(ptr)
	obj.SetGray()
	obj.link, c.gray = c.gray, ref
}

// MarkLeafBlackPtr marks a resolved small white leaf object directly black
// without invoking hooks.MarkAndClassify.
func (c *Collector) MarkLeafBlackPtr(hdr *GCHeader) {
	c.gcMarked += int64(classSizes[hdr.Class])
	hdr.SetBlack()
}

func (c *Collector) work(ref ObjRef) *WorkHeader {
	return AsFast[WorkHeader](c.arena, ref)
}

func (c *Collector) link(ref ObjRef, head *ObjRef) {
	obj := c.work(ref)
	obj.SetGray()
	obj.link, *head = *head, ref
}

func (c *Collector) reallyMarkObject(ref ObjRef) {
	ptr := c.arena.PtrFast(ref)
	c.reallyMarkObjectPtr(ref, ptr, (*GCHeader)(ptr))
}

func (c *Collector) reallyMarkObjectPtr(ref ObjRef, ptr unsafe.Pointer, hdr *GCHeader) {
	c.gcMarked += c.arena.slotSizeFromClass(ref, hdr.Class)
	if c.hooks != nil && c.hooks.MarkAndClassify(c, ref, ptr, hdr) {
		return
	}
	obj := (*WorkHeader)(ptr)
	obj.SetGray()
	obj.link, c.gray = c.gray, ref
}

// A weak table or thread may have already linked itself during traversal.
// Only objects still black need generational processing.
func (c *Collector) finishTraversal(ref ObjRef, obj *WorkHeader) {
	if !obj.IsBlack() {
		return
	}
	switch obj.Age() {
	case AgeTouched1:
		c.link(ref, &c.grayAgain)
	case AgeTouched2:
		obj.SetAge(AgeOld)
	}
}

// MarkGrayAgain transitions a black object back to gray and places it on grayAgain
// (used by Traverse for threads or tables requiring re-traversal in atomic).
func (c *Collector) MarkGrayAgain(ref ObjRef) {
	if ref == NullRef {
		return
	}
	hdr := c.arena.HeaderFast(ref)
	if hdr.IsGray() {
		return
	}
	c.link(ref, &c.grayAgain)
}

// MarkWeakValues links a weak-value table to the appropriate list after traversing its keys
// (matching lgc.c:traverseweakvalue).
func (c *Collector) MarkWeakValues(ref ObjRef, hasClears bool) {
	if ref == NullRef {
		return
	}
	if c.state == GCSPropagate {
		c.MarkGrayAgain(ref)
	} else if hasClears {
		c.link(ref, &c.weak)
	}
}

// MarkEphemeron links an ephemeron (weak-key) table to the appropriate list after traversal
// (matching lgc.c:traverseephemeron).
func (c *Collector) MarkEphemeron(ref ObjRef, hasWW, hasClears bool) {
	if ref == NullRef {
		return
	}
	if c.state == GCSPropagate {
		c.MarkGrayAgain(ref)
	} else if hasWW {
		c.link(ref, &c.ephemeron)
	} else if hasClears {
		c.link(ref, &c.allWeak)
	}
}

// MarkAllWeak links a weak-key+weak-value table to the appropriate list (matching lgc.c:traversetable case 3).
func (c *Collector) MarkAllWeak(ref ObjRef) {
	if ref == NullRef {
		return
	}
	if c.state == GCSPropagate {
		c.MarkGrayAgain(ref)
	} else {
		c.link(ref, &c.allWeak)
	}
}

// Barrier preserves the marking and generational invariants when a black
// parent acquires a live child (lgc.c:luaC_barrier_). Callers already hold
// the parent header and must check its color before calling.
func (c *Collector) Barrier(parent *GCHeader, child ObjRef) {
	ch := AsFast[GCHeader](c.arena, child)
	if !ch.IsWhite() {
		return
	}
	if c.keepInvariant() {
		c.reallyMarkObject(child)
		if parent.IsOld() {
			ch.SetAge(AgeOld0)
		}
	} else if c.mode != ModeGenMinor {
		parent.SetWhite(c.currentWhite)
	}
}

// BarrierBack implements the backward write barrier for tables (matching luaC_barrierback_):
// call whenever a black table is mutated to store a white key or value.
func (c *Collector) BarrierBack(tbl ObjRef) {
	if tbl == NullRef {
		return
	}
	hdr := c.arena.HeaderFast(tbl)
	if !hdr.IsBlack() {
		return
	}
	if hdr.Age() == AgeTouched2 {
		// Already present in grayAgain; paint gray to mark touched in this cycle.
		hdr.SetGray()
	} else {
		c.link(tbl, &c.grayAgain)
	}
	if hdr.IsOld() {
		hdr.SetAge(AgeTouched1)
	}
}

// RegisterFinalizer marks ref for __gc finalization and moves it from allgc to finobj
// (matching luaC_checkfinalizer). Preserves strict LIFO order and generational cursors.
func (c *Collector) RegisterFinalizer(ref ObjRef) {
	if ref == NullRef || c.closing {
		return
	}
	hdr := c.arena.HeaderFast(ref)
	if hdr.IsFinalized() || hdr.IsFixed() {
		return
	}
	if c.isSweepPhase() {
		hdr.SetWhite(c.currentWhite)
		hdr.SetAge(AgeNew)
	} else {
		c.correctAllGCPointers(ref, hdr.Next)
	}
	if c.arena.isGCPageRef(ref) {
		hdr.Next = c.finobj
		c.finobj = ref
		hdr.SetFinalized()
		return
	}

	// Unlink ref from allgc.
	var prev ObjRef
	found := false
	for cur := c.allgc; cur != NullRef; {
		if cur == ref {
			found = true
			break
		}
		prev = cur
		cur = c.arena.HeaderFast(cur).Next
	}
	if !found {
		return
	}
	if c.sweepList == sweepListAllGC && c.sweepPrev == ref {
		// Advance sweep past ref before unlinking it so incremental sweep stays anchored.
		c.sweepPrev = prev
	}
	if prev == NullRef {
		c.allgc = hdr.Next
	} else {
		c.arena.HeaderFast(prev).Next = hdr.Next
	}
	hdr.Next = c.finobj
	c.finobj = ref
	hdr.SetFinalized()
}

func (c *Collector) correctAllGCPointers(removed, next ObjRef) {
	if c.survival == removed {
		c.survival = next
	}
	if c.old1 == removed {
		c.old1 = next
	}
	if c.reallyold == removed {
		c.reallyold = next
	}
	if c.firstold1 == removed {
		c.firstold1 = next
	}
}

func (c *Collector) freeObj(ref ObjRef) {
	if c.hooks != nil {
		c.hooks.FreeObject(c.arena, ref)
		return
	}
	c.arena.Free(ref)
}

func (c *Collector) clearGrayLists() {
	c.gray, c.grayAgain = NullRef, NullRef
	c.weak, c.allWeak, c.ephemeron = NullRef, NullRef, NullRef
}

func (c *Collector) restartCollection(markExtra func(*Collector)) {
	c.clearGrayLists()
	c.gcMarked = 0
	if c.hooks != nil {
		c.hooks.MarkRoots(c)
	}
	if markExtra != nil {
		markExtra(c)
	}
	c.markBeingFnz()
}

func (c *Collector) propagateOne() int64 {
	ref := c.gray
	hdr := c.work(ref)
	c.gray = hdr.link
	hdr.SetBlack()
	var work int64 = 1
	if c.hooks != nil {
		if w := c.hooks.Traverse(c, ref, hdr); w > 0 {
			work = w
		}
	}
	c.finishTraversal(ref, hdr)
	return work
}

func (c *Collector) propagateAll() {
	for c.gray != NullRef {
		c.propagateOne()
	}
}

func (c *Collector) convergeEphemerons() {
	for dir := 0; c.ephemeron != NullRef; dir ^= 1 {
		list := c.ephemeron
		c.ephemeron = NullRef
		changed := false
		for list != NullRef {
			ref := list
			obj := c.work(ref)
			list = obj.link
			obj.SetBlack()
			marked := c.hooks != nil && c.hooks.TraverseEphemeron(c, ref, dir)
			c.finishTraversal(ref, obj)
			if marked {
				changed = true
				c.propagateAll()
			}
		}
		if !changed {
			return
		}
	}
}

func (c *Collector) separateToBeFnz(all bool) {
	// Find tail of tobefnz to append newly separated objects while preserving LIFO order.
	var tail ObjRef
	for cur := c.tobefnz; cur != NullRef; cur = c.arena.HeaderFast(cur).Next {
		tail = cur
	}
	limit := c.finobjold1
	if all {
		limit = NullRef
	}
	var prev ObjRef
	cur := c.finobj
	for cur != limit && cur != NullRef {
		hdr := c.arena.HeaderFast(cur)
		next := hdr.Next
		if !all && !hdr.IsWhite() {
			prev = cur
			cur = next
			continue
		}
		if cur == c.finobjsur {
			c.finobjsur = next
		}
		if cur == c.finobjold1 {
			c.finobjold1 = next
		}
		if cur == c.finobjrold {
			c.finobjrold = next
		}
		if prev == NullRef {
			c.finobj = next
		} else {
			c.arena.HeaderFast(prev).Next = next
		}
		hdr.Next = NullRef
		if tail == NullRef {
			c.tobefnz = cur
		} else {
			c.arena.HeaderFast(tail).Next = cur
		}
		tail = cur
		cur = next
	}
}

func (c *Collector) markBeingFnz() {
	for cur := c.tobefnz; cur != NullRef; cur = c.arena.HeaderFast(cur).Next {
		c.MarkObject(cur)
	}
}

func (c *Collector) clearWeakKeys(head, stop ObjRef) {
	if c.hooks == nil {
		return
	}
	for ref := head; ref != stop; ref = c.work(ref).link {
		c.hooks.ClearByKeys(c, ref)
	}
}

func (c *Collector) clearWeakValues(head, stop ObjRef) {
	if c.hooks == nil {
		return
	}
	for ref := head; ref != stop; ref = c.work(ref).link {
		c.hooks.ClearByValues(c, ref)
	}
}

func (c *Collector) atomic(markExtra func(*Collector)) {
	pending := c.grayAgain
	c.grayAgain = NullRef
	c.state = GCSAtomic
	if c.hooks != nil {
		c.hooks.MarkRoots(c)
	}
	if markExtra != nil {
		markExtra(c)
	}
	c.propagateAll()
	if c.hooks != nil {
		c.hooks.RemarkUpvalues(c)
		c.propagateAll()
	}

	c.gray = pending
	c.propagateAll()
	c.convergeEphemerons()
	c.clearWeakValues(c.weak, NullRef)
	c.clearWeakValues(c.allWeak, NullRef)

	// Finalizers can resurrect objects and expose additional weak tables.
	// Save the heads so the second pass stops at the original tables.
	origWeak, origAll := c.weak, c.allWeak
	c.separateToBeFnz(false)
	c.markBeingFnz()
	c.propagateAll()
	c.convergeEphemerons()
	c.clearWeakKeys(c.ephemeron, NullRef)
	c.clearWeakKeys(c.allWeak, NullRef)
	c.clearWeakValues(c.weak, origWeak)
	c.clearWeakValues(c.allWeak, origAll)
	if c.hooks != nil {
		c.hooks.PreSweep(c)
	}

	// Flip current white for the upcoming sweep phase.
	c.currentWhite = c.OtherWhite()
	c.majorCycles++
}

func (c *Collector) listHeadPtr(listID uint8) *ObjRef {
	switch listID {
	case sweepListAllGC:
		return &c.allgc
	case sweepListFinObj:
		return &c.finobj
	case sweepListToBeFnz:
		return &c.tobefnz
	default:
		return nil
	}
}

// sweepListStep sweeps at most count objects starting at (listID, prev).
// Returns (nextPrev, done). When done is true, the entire list has been swept.
func (c *Collector) sweepListStep(listID uint8, prev ObjRef, count int) (ObjRef, bool) {
	ow := c.OtherWhite()
	cw := c.currentWhite
	a := c.arena
	// Keep the incoming link only for this step. It belongs to the list
	// head or a surviving object, never to the object being freed.
	ptr := c.listHeadPtr(listID)
	if prev != NullRef {
		ptr = &a.HeaderFast(prev).Next
	}
	if ptr == nil {
		return NullRef, true
	}
	pagePtrs := a.pagePtrs
	hooks := c.hooks
	l := a.ledger
	var batchLive int64
	deadRun := false
	cur := *ptr
	for count > 0 && cur != NullRef {
		var curPtr unsafe.Pointer
		if !cur.IsLarge() {
			curPtr = PtrInPages(pagePtrs, cur)
		} else {
			curPtr = a.PtrFast(cur)
		}
		hdr := (*GCHeader)(curPtr)
		next := hdr.Next
		if hdr.IsDead(ow) {
			deadRun = true
			if hooks != nil {
				if freed, batched := hooks.FreeObjectFast(a, cur, curPtr, hdr); batched {
					batchLive += freed
					cur = next
					count--
					continue
				}
			}
			*ptr = next
			deadRun = false
			if batchLive > 0 && l != nil {
				l.subLiveFast(batchLive)
				batchLive = 0
			}
			c.freeObj(cur)
			pagePtrs = a.pagePtrs
			cur = *ptr
		} else {
			if deadRun {
				*ptr = cur
				deadRun = false
			}
			hdr.Mark = (hdr.Mark &^ (MarkColorMask | AgeMask)) | cw
			prev = cur
			ptr = &hdr.Next
			cur = next
		}
		count--
	}
	if deadRun {
		*ptr = cur
	}
	if batchLive > 0 && l != nil {
		l.subLiveFast(batchLive)
	}
	if cur == NullRef {
		return NullRef, true
	}
	return prev, false
}

// sweepToLive sweeps elements from the head of listID until a live element becomes sweepPrev
// (or the list empties), matching lgc.c:sweeptolive so objects allocated during sweep are not revisited.
func (c *Collector) sweepToLive(listID uint8) {
	c.sweepList = listID
	c.sweepPrev = NullRef
	for {
		prev, done := c.sweepListStep(listID, c.sweepPrev, 1)
		if done {
			c.sweepList = sweepListNone
			c.sweepPrev = NullRef
			return
		}
		if prev != NullRef {
			c.sweepPrev = prev
			return
		}
	}
}

func (c *Collector) enterSweep() {
	c.state = GCSSwpAllGC
	if c.arena.gcPages > 0 {
		c.sweepPageID = 1
		c.sweepPageEnd = uint32(len(c.arena.pages))
		c.sweepWordIdx = 0
		c.sweepList = sweepListNone
		c.sweepPrev = NullRef
		return
	}
	c.sweepPageID = 0
	c.sweepPageEnd = 0
	c.sweepWordIdx = 0
	if c.allgc != NullRef {
		c.sweepToLive(sweepListAllGC)
	} else {
		c.sweepList = sweepListNone
		c.sweepPrev = NullRef
	}
}

const _ = uint(64 - ((PageSize/16 + 63) / 64))

// sweepGCPagesStep linearly sweeps up to limit live/dead slots across dedicated
// isGC slab pages, batching auxiliary cleanup per 64-slot bitmap word, deferring
// free-list linking so all-dead pages reclaim with zero slot writes, and batching
// ledger updates across pages.
func (c *Collector) sweepGCPagesStep(limit int) (scanned int, done bool) {
	ow := c.OtherWhite()
	cw := c.currentWhite
	a := c.arena
	hooks := c.hooks
	l := a.ledger
	var batchLive int64
	var pageFastMasks [64]uint64
	pid := c.sweepPageID
	end := c.sweepPageEnd
	if int(end) > len(a.pages) {
		end = uint32(len(a.pages))
	}
	wordIdx := c.sweepWordIdx
	for pid < end && scanned < limit {
		meta := &a.pageMeta[pid]
		if !meta.active || !meta.isGC || meta.liveCount == 0 {
			pid++
			wordIdx = 0
			continue
		}
		base := a.pagePtrs[pid]
		cls := meta.class
		cwWords := classWords[cls]
		stride := uintptr(cwWords) << AlignShift
		slotSize := int64(cwWords) << AlignShift
		bitsSlice := meta.liveBits
		nWords := len(bitsSlice)
		var pageFreed uint16
		firstFast := nWords
		lastFast := -1
		pageReclaimed := false
		for int(wordIdx) < nWords && scanned < limit {
			w := bitsSlice[wordIdx]
			if w == 0 {
				wordIdx++
				continue
			}
			origW := w
			var deadMask uint64
			baseSlot := uint32(wordIdx) << 6
			wordBase := unsafe.Add(base, uintptr(baseSlot)*stride)
			if w == ^uint64(0) {
				for b := uint32(0); b < 64; b++ {
					curPtr := unsafe.Add(wordBase, uintptr(b)*stride)
					hdr := (*GCHeader)(curPtr)
					m := hdr.Mark
					if m&(MarkFinalized|MarkFixed) == 0 {
						scanned++
						if m&ow != 0 {
							deadMask |= uint64(1) << b
						} else if m != cw {
							hdr.Mark = (m &^ (MarkColorMask | AgeMask)) | cw
						}
					}
				}
			} else {
				for w != 0 {
					b := uint32(bits.TrailingZeros64(w))
					w &= w - 1
					curPtr := unsafe.Add(wordBase, uintptr(b)*stride)
					hdr := (*GCHeader)(curPtr)
					m := hdr.Mark
					if m&(MarkFinalized|MarkFixed) != 0 {
						continue
					}
					scanned++
					if m&ow != 0 {
						deadMask |= uint64(1) << b
					} else if m != cw {
						hdr.Mark = (m &^ (MarkColorMask | AgeMask)) | cw
					}
				}
			}
			if deadMask != 0 {
				var slowMask uint64
				if hooks != nil {
					auxFreed, sm := hooks.SweepWordAux(a, wordBase, stride, pid, baseSlot, cwWords, deadMask)
					batchLive += auxFreed
					slowMask = sm
				}
				fastDead := deadMask &^ slowMask
				if fastDead != 0 {
					bitsSlice[wordIdx] = origW &^ fastDead
					pageFreed += uint16(bits.OnesCount64(fastDead))
					wi := int(wordIdx)
					if firstFast > wi {
						firstFast = wi
					}
					for k := lastFast + 1; k < wi; k++ {
						pageFastMasks[k] = 0
					}
					pageFastMasks[wi] = fastDead
					lastFast = wi
				}
				if slowMask != 0 {
					if pageFreed > 0 {
						freedBytes := int64(pageFreed) * slotSize
						meta.liveCount -= pageFreed
						a.allocBytes -= freedBytes
						a.liveObjects -= int64(pageFreed)
						batchLive += freedBytes
						freeHead := meta.freeHead
						for wi := firstFast; wi <= lastFast; wi++ {
							fm := pageFastMasks[wi]
							if fm == 0 {
								continue
							}
							bs := uint32(wi) << 6
							wb := unsafe.Add(base, uintptr(bs)*stride)
							for fm != 0 {
								b := uint32(bits.TrailingZeros64(fm))
								fm &= fm - 1
								curRef := makePageRef(pid, uint16(bs+b)*cwWords)
								*(*ObjRef)(unsafe.Add(wb, uintptr(b)*stride)) = freeHead
								freeHead = curRef
							}
						}
						meta.freeHead = freeHead
						if !meta.inAvail {
							a.linkAvail(pid)
						}
						pageFreed = 0
						firstFast = nWords
						lastFast = -1
					}
					if batchLive > 0 && l != nil {
						l.subLiveFast(batchLive)
						batchLive = 0
					}
					for slowMask != 0 {
						b := uint32(bits.TrailingZeros64(slowMask))
						slowMask &= slowMask - 1
						curRef := makePageRef(pid, uint16(baseSlot+b)*cwWords)
						c.freeObj(curRef)
						if !meta.active || !meta.isGC {
							pageReclaimed = true
							break
						}
					}
					if pageReclaimed {
						break
					}
				}
			}
			wordIdx++
		}
		if pageReclaimed {
			pid++
			wordIdx = 0
			continue
		}
		if pageFreed > 0 {
			freedBytes := int64(pageFreed) * slotSize
			meta.liveCount -= pageFreed
			a.allocBytes -= freedBytes
			a.liveObjects -= int64(pageFreed)
			batchLive += freedBytes
			if meta.liveCount == 0 {
				if batchLive > 0 && l != nil {
					l.subLiveFast(batchLive)
					batchLive = 0
				}
				metaFreed := a.reclaimEmptyPage(pid, meta)
				if metaFreed != 0 && l != nil {
					l.applyDelta(0, -metaFreed, true)
				}
				pid++
				wordIdx = 0
				continue
			}
			freeHead := meta.freeHead
			for wi := firstFast; wi <= lastFast; wi++ {
				fm := pageFastMasks[wi]
				if fm == 0 {
					continue
				}
				bs := uint32(wi) << 6
				wb := unsafe.Add(base, uintptr(bs)*stride)
				for fm != 0 {
					b := uint32(bits.TrailingZeros64(fm))
					fm &= fm - 1
					curRef := makePageRef(pid, uint16(bs+b)*cwWords)
					*(*ObjRef)(unsafe.Add(wb, uintptr(b)*stride)) = freeHead
					freeHead = curRef
				}
			}
			meta.freeHead = freeHead
			if !meta.inAvail {
				a.linkAvail(pid)
			}
		}
		if int(wordIdx) >= nWords {
			pid++
			wordIdx = 0
		}
	}
	if batchLive > 0 && l != nil {
		l.subLiveFast(batchLive)
	}
	c.sweepPageID = pid
	c.sweepWordIdx = wordIdx
	return scanned, pid >= end
}

func (c *Collector) demoteGCPagesToAllGC() {
	a := c.arena
	for pid := uint32(1); int(pid) < len(a.pages); pid++ {
		meta := &a.pageMeta[pid]
		if !meta.active || !meta.isGC {
			continue
		}
		wasAvail := meta.inAvail
		if wasAvail {
			a.unlinkAvail(pid)
		}
		meta.isGC = false
		if wasAvail {
			a.linkAvail(pid)
		}
		base := a.pagePtrs[pid]
		cwWords := classWords[meta.class]
		stride := uintptr(cwWords) << AlignShift
		for wi, w := range meta.liveBits {
			if w == 0 {
				continue
			}
			baseSlot := uint32(wi) << 6
			wordBase := unsafe.Add(base, uintptr(baseSlot)*stride)
			for w != 0 {
				b := uint32(bits.TrailingZeros64(w))
				w &^= uint64(1) << b
				hdr := (*GCHeader)(unsafe.Add(wordBase, uintptr(b)*stride))
				if hdr.Mark&(MarkFinalized|MarkFixed) != 0 {
					continue
				}
				ref := makePageRef(pid, uint16(baseSlot+b)*cwWords)
				hdr.Next = c.allgc
				c.allgc = ref
			}
		}
	}
	a.gcPages = 0
	c.sweepPageID = 0
	c.sweepPageEnd = 0
	c.sweepWordIdx = 0
}

func (c *Collector) sweepStep(nextState GCState, nextList uint8, fast bool) {
	if c.state == GCSSwpAllGC && c.sweepPageID < c.sweepPageEnd {
		limit := gcSweepMax
		if fast {
			limit = math.MaxInt
		}
		if _, done := c.sweepGCPagesStep(limit); !done {
			return
		}
		if c.allgc != NullRef {
			c.sweepToLive(sweepListAllGC)
			if !fast && c.sweepList != sweepListNone {
				return
			}
		}
	}
	if c.sweepList != sweepListNone {
		limit := gcSweepMax
		if fast {
			limit = math.MaxInt
		}
		prev, done := c.sweepListStep(c.sweepList, c.sweepPrev, limit)
		if done {
			c.sweepList = sweepListNone
			c.sweepPrev = NullRef
		} else {
			c.sweepPrev = prev
		}
		return
	}
	c.state = nextState
	if nextList != sweepListNone {
		c.sweepList = nextList
		c.sweepPrev = NullRef
	}
}

func (c *Collector) popFinalizer() ObjRef {
	ref := c.tobefnz
	hdr := c.arena.HeaderFast(ref)
	c.tobefnz = hdr.Next
	hdr.ClearFinalized()
	if c.arena.isGCPageRef(ref) {
		hdr.Next = NullRef
	} else {
		hdr.Next = c.allgc
		c.allgc = ref
	}
	if c.isSweepPhase() {
		hdr.SetWhite(c.currentWhite)
		hdr.SetAge(AgeNew)
	} else if hdr.Age() == AgeOld1 {
		c.firstold1 = ref
	}
	return ref
}

func (c *Collector) runOneFinalizer() bool {
	ref := c.popFinalizer()
	if c.hooks != nil {
		savedInGC := c.inGC
		savedGCStop := c.gcStoppedByGC
		c.inGC = false
		c.gcStoppedByGC = true
		c.finDepth++
		aborted := c.hooks.RunFinalizer(c, ref)
		c.finDepth--
		c.inGC = savedInGC
		if !aborted {
			c.gcStoppedByGC = savedGCStop
		}
		return aborted
	}
	return false
}

func (c *Collector) callAllPendingFinalizers() bool {
	for c.tobefnz != NullRef && !c.emergency {
		if c.runOneFinalizer() {
			return true
		}
	}
	return false
}

// --- Generational collector (exact Lua 5.5.1 lgc.c) ---

var genNextAge = [...]uint8{
	AgeNew:      AgeSurvival,
	AgeSurvival: AgeOld1,
	AgeOld0:     AgeOld1,
	AgeOld1:     AgeOld,
	AgeOld:      AgeOld,
	AgeTouched1: AgeTouched1,
	AgeTouched2: AgeTouched2,
}

func (c *Collector) sweep2Old(head *ObjRef) {
	for *head != NullRef {
		cur := *head
		hdr := AsFast[GCHeader](c.arena, cur)
		if hdr.IsWhite() {
			*head = hdr.Next
			c.freeObj(cur)
			continue
		}
		hdr.SetAge(AgeOld)
		if c.hooks != nil && c.hooks.IsThread(cur) {
			c.link(cur, &c.grayAgain)
		} else if c.hooks != nil && c.hooks.IsOpenUpval(cur) {
			hdr.SetGray()
		} else {
			hdr.SetBlack()
		}
		head = &hdr.Next
	}
}

// sweepGen sweeps objects in [start..limit) for generational minor mode.
// Returns the prev ObjRef pointing to the slot holding limit (NullRef means *head).
func (c *Collector) sweepGen(head *ObjRef, startPrev ObjRef, limit ObjRef, firstOld1 *ObjRef, addedOld *int64) ObjRef {
	prev := startPrev
	cw := c.currentWhite
	a := c.arena
	if prev != NullRef {
		head = &a.HeaderFast(prev).Next
	}
	pagePtrs := a.pagePtrs
	hooks := c.hooks
	l := a.ledger
	var batchLive int64
	for *head != limit && *head != NullRef {
		cur := *head
		var curPtr unsafe.Pointer
		if !cur.IsLarge() {
			curPtr = PtrInPages(pagePtrs, cur)
		} else {
			curPtr = a.PtrFast(cur)
		}
		hdr := (*GCHeader)(curPtr)
		if hdr.IsWhite() {
			*head = hdr.Next
			if hooks != nil {
				if freed, batched := hooks.FreeObjectFast(a, cur, curPtr, hdr); batched {
					batchLive += freed
					continue
				}
			}
			if batchLive > 0 && l != nil {
				l.subLiveFast(batchLive)
				batchLive = 0
			}
			c.freeObj(cur)
			pagePtrs = a.pagePtrs
			continue
		}
		age := hdr.Age()
		if age == AgeNew {
			hdr.Mark = (hdr.Mark &^ (MarkColorMask | AgeMask)) | cw | (AgeSurvival << AgeShift)
		} else {
			nextAge := genNextAge[age]
			hdr.SetAge(nextAge)
			if nextAge == AgeOld1 {
				*addedOld += a.slotSizeFromClass(cur, hdr.Class)
				if hooks != nil {
					if aux := hooks.AuxBytes(a, cur); aux > 0 {
						*addedOld += aux
					}
				}
				if firstOld1 != nil && *firstOld1 == NullRef {
					*firstOld1 = cur
				}
			}
		}
		prev = cur
		head = &hdr.Next
	}
	if batchLive > 0 && l != nil {
		l.subLiveFast(batchLive)
	}
	return prev
}

func (c *Collector) nextOf(head ObjRef, prev ObjRef) ObjRef {
	if prev == NullRef {
		return head
	}
	return c.arena.HeaderFast(prev).Next
}

func (c *Collector) correctGrayLists() {
	// Stitch the survivors together in Lua's list order. The tail always
	// points to the link that will receive the next survivor.
	tail := &c.grayAgain
	for _, head := range [...]ObjRef{c.grayAgain, c.weak, c.allWeak, c.ephemeron} {
		for ref := head; ref != NullRef; {
			obj := c.work(ref)
			next := obj.link
			switch {
			case obj.IsWhite():
			case obj.Age() == AgeTouched1:
				obj.SetBlack()
				obj.SetAge(AgeTouched2)
				*tail, tail = ref, &obj.link
			case c.hooks != nil && c.hooks.IsThread(ref):
				*tail, tail = ref, &obj.link
			default:
				if obj.Age() == AgeTouched2 {
					obj.SetAge(AgeOld)
				}
				obj.SetBlack()
			}
			ref = next
		}
	}
	*tail = NullRef
	c.weak, c.allWeak, c.ephemeron = NullRef, NullRef, NullRef
}

func (c *Collector) markOld(from, to ObjRef) {
	for cur := from; cur != to && cur != NullRef; {
		ptr := c.arena.PtrFast(cur)
		hdr := (*GCHeader)(ptr)
		next := hdr.Next
		if hdr.Age() == AgeOld1 {
			hdr.SetAge(AgeOld)
			if hdr.IsBlack() {
				c.reallyMarkObjectPtr(cur, ptr, hdr)
			}
		}
		cur = next
	}
}

func (c *Collector) canRunFinalizer() bool {
	return c.hooks == nil || c.hooks.CanRunFinalizer(c)
}

func (c *Collector) finishGenCycle() bool {
	c.correctGrayLists()
	if !c.emergency && c.hooks != nil {
		c.hooks.CheckSizes(c)
	}
	c.state = GCSPropagate
	if c.tobefnz != NullRef && !c.emergency && c.canRunFinalizer() {
		return c.callAllPendingFinalizers()
	}
	return false
}

func (c *Collector) minor2Inc(kind GCMode) {
	c.gcMajorMinor = c.gcMarked
	c.mode = kind
	c.reallyold, c.old1, c.survival, c.firstold1 = NullRef, NullRef, NullRef, NullRef
	c.finobjrold, c.finobjold1, c.finobjsur = NullRef, NullRef, NullRef
	c.enterSweep()
	c.setDebtTarget(ApplyGCParam(c.params[ParamStepSize], 100))
}

func (c *Collector) checkMinorMajor() bool {
	if c.params[ParamMinorMajor] == 0 {
		return false // special case: minormajor == 0 disables automatic major collections
	}
	limit := ApplyGCParam(c.params[ParamMinorMajor], c.gcMajorMinor)
	if limit == 0 {
		return c.gcMarked > 0
	}
	return c.gcMarked >= limit
}

func (c *Collector) checkMajorMinor() int64 {
	if c.mode == ModeGenMajor {
		numBytes := c.totalBytes()
		addedBytes := numBytes - c.gcMajorMinor
		limit := ApplyGCParam(c.params[ParamMajorMinor], addedBytes)
		toBeCollected := numBytes - c.gcMarked
		if toBeCollected > limit {
			if c.atomic2Gen() {
				return stepResAborted
			}
			c.setMinorDebt()
			return stepRes2Minor
		}
	}
	c.gcMajorMinor = c.gcMarked
	return 0
}

func (c *Collector) setMinorDebt() {
	target := ApplyGCParam(c.params[ParamMinorMul], c.gcMajorMinor)
	if target == 0 && c.params[ParamMinorMul] != 0 {
		target = ApplyGCParam(c.params[ParamStepSize], 100)
	}
	c.setDebtTarget(target)
}

func (c *Collector) setPause() {
	threshold := ApplyGCParam(c.params[ParamPause], c.gcMarked)
	wait := threshold - c.totalBytes()
	if wait < 0 {
		wait = 0
	}
	c.setDebtTarget(wait)
}

func (c *Collector) atomic2Gen() bool {
	c.clearGrayLists()
	c.state = GCSSwpAllGC
	c.sweep2Old(&c.allgc)
	c.reallyold = c.allgc
	c.old1 = c.allgc
	c.survival = c.allgc
	c.firstold1 = NullRef

	c.sweep2Old(&c.finobj)
	c.finobjrold = c.finobj
	c.finobjold1 = c.finobj
	c.finobjsur = c.finobj

	c.sweep2Old(&c.tobefnz)

	c.mode = ModeGenMinor
	c.gcMajorMinor = c.gcMarked
	c.gcMarked = 0
	return c.finishGenCycle()
}

func (c *Collector) youngCollection() bool {
	var addedOld1 int64
	marked := c.gcMarked
	if c.firstold1 != NullRef {
		c.markOld(c.firstold1, c.reallyold)
		c.firstold1 = NullRef
	}
	c.markOld(c.finobj, c.finobjrold)
	c.markOld(c.tobefnz, NullRef)

	c.atomic(nil)

	// Sweep nursery [allgc..survival) and survival [survival..old1).
	c.state = GCSSwpAllGC
	psurvival := c.sweepGen(&c.allgc, NullRef, c.survival, &c.firstold1, &addedOld1)
	c.sweepGen(&c.allgc, psurvival, c.old1, &c.firstold1, &addedOld1)
	c.reallyold = c.old1
	c.old1 = c.nextOf(c.allgc, psurvival)
	c.survival = c.allgc

	// Sweep finobj nursery & survival.
	pfinSur := c.sweepGen(&c.finobj, NullRef, c.finobjsur, nil, &addedOld1)
	c.sweepGen(&c.finobj, pfinSur, c.finobjold1, nil, &addedOld1)
	c.finobjrold = c.finobjold1
	c.finobjold1 = c.nextOf(c.finobj, pfinSur)
	c.finobjsur = c.finobj

	// Sweep tobefnz.
	c.sweepGen(&c.tobefnz, NullRef, NullRef, nil, &addedOld1)

	c.gcMarked = marked + addedOld1
	c.minorCycles++

	if c.checkMinorMajor() {
		c.minor2Inc(ModeGenMajor)
		c.gcMarked = 0
		return false
	}
	return c.finishGenCycle()
}

func (c *Collector) singleStep(fast bool, markExtra func(*Collector)) int64 {
	var res int64
	switch c.state {
	case GCSPause:
		c.restartCollection(markExtra)
		c.state = GCSPropagate
		res = 1
	case GCSPropagate:
		if fast || c.gray == NullRef {
			c.state = GCSEnterAtomic
			res = 1
		} else {
			res = c.propagateOne()
		}
	case GCSEnterAtomic:
		c.atomic(markExtra)
		if cmr := c.checkMajorMinor(); cmr != 0 {
			res = cmr
		} else {
			c.enterSweep()
			res = stepResAtomic
		}
	case GCSSwpAllGC:
		c.sweepStep(GCSSwpFinObj, sweepListFinObj, fast)
		res = gcSweepMax
	case GCSSwpFinObj:
		c.sweepStep(GCSSwpToBeFnz, sweepListToBeFnz, fast)
		res = gcSweepMax
	case GCSSwpToBeFnz:
		c.sweepStep(GCSSwpEnd, sweepListNone, fast)
		res = gcSweepMax
	case GCSSwpEnd:
		if !c.emergency && c.hooks != nil {
			c.hooks.CheckSizes(c)
		}
		c.state = GCSCallFin
		res = gcSweepMax
	case GCSCallFin:
		if c.tobefnz != NullRef && !c.emergency && c.canRunFinalizer() {
			if c.runOneFinalizer() {
				return stepResAborted
			}
			res = cwuFin
		} else {
			c.state = GCSPause
			res = stepRes2Pause
		}
	}
	return res
}

func (c *Collector) runUntilState(target GCState, fast bool, markExtra func(*Collector)) bool {
	for c.state != target {
		if c.singleStep(fast, markExtra) == stepResAborted {
			return true
		}
	}
	return false
}

func (c *Collector) incStep(stepSize int64) bool {
	work2Do := ApplyGCParam(c.params[ParamStepMul], stepSize/8)
	fast := work2Do == 0
	for {
		if c.state == GCSPropagate && !fast && c.mode == ModeIncremental {
			hooks := c.hooks
			pagePtrs := c.arena.pagePtrs
			for c.gray != NullRef && work2Do > 0 {
				ref := c.gray
				var hdr *WorkHeader
				if !ref.IsLarge() {
					hdr = (*WorkHeader)(PtrInPages(pagePtrs, ref))
				} else {
					hdr = c.work(ref)
				}
				c.gray = hdr.link
				hdr.SetBlack()
				var w int64 = 1
				if hooks != nil {
					if tw := hooks.Traverse(c, ref, hdr); tw > 0 {
						w = tw
					}
				}
				if hdr.Mark&AgeMask != 0 {
					c.finishTraversal(ref, hdr)
				}
				work2Do -= w
			}
			if c.gray == NullRef {
				c.state = GCSEnterAtomic
				work2Do--
			}
			if work2Do <= 0 {
				break
			}
			continue
		}
		if c.state == GCSSwpAllGC && c.sweepPageID < c.sweepPageEnd {
			budget := int(work2Do)
			if fast {
				budget = math.MaxInt
			} else if budget < gcSweepMax {
				budget = gcSweepMax
			}
			scanned, done := c.sweepGCPagesStep(budget)
			if done {
				if c.allgc != NullRef {
					c.sweepToLive(sweepListAllGC)
				}
				if c.sweepList == sweepListNone {
					c.state = GCSSwpFinObj
					c.sweepList = sweepListFinObj
					c.sweepPrev = NullRef
				}
			}
			if !fast {
				if scanned < gcSweepMax {
					scanned = gcSweepMax
				}
				work2Do -= int64(scanned)
				if work2Do <= 0 {
					break
				}
			}
			continue
		}
		stres := c.singleStep(fast, nil)
		if stres == stepResAborted {
			return true
		}
		if stres == stepRes2Minor {
			return false
		}
		if stres == stepRes2Pause {
			break
		}
		if stres == stepResAtomic && !fast {
			break
		}
		if stres > 0 {
			work2Do -= stres
		}
		if !fast && work2Do <= 0 {
			break
		}
	}
	if c.state == GCSPause {
		c.setPause()
	} else {
		c.setDebtTarget(ApplyGCParam(c.params[ParamStepSize], 100))
	}
	return false
}

func (c *Collector) enterGen(markExtra func(*Collector)) {
	if c.runUntilState(GCSPause, true, markExtra) {
		return
	}
	if c.runUntilState(GCSPropagate, true, markExtra) {
		return
	}
	c.atomic(markExtra)
	c.demoteGCPagesToAllGC()
	if c.atomic2Gen() {
		return
	}
	c.setMinorDebt()
}

// SetMode switches between ModeIncremental and ModeGenMinor (matching luaC_changemode),
// returning the previous mode or ErrGCStopped when internally stopped.
func (c *Collector) SetMode(newMode GCMode) (GCMode, error) {
	if c.IsInternallyStopped() {
		return c.mode, ErrGCStopped
	}
	prev := c.mode
	c.inGC = true
	defer func() { c.inGC = false }()
	c.setModeLocked(newMode)
	return prev, nil
}

func (c *Collector) setModeLocked(newMode GCMode) {
	if c.mode == ModeGenMajor {
		c.mode = ModeIncremental
	}
	if newMode == ModeGenMajor {
		newMode = ModeGenMinor
	}
	if newMode == c.mode {
		return
	}
	if newMode == ModeIncremental {
		c.minor2Inc(ModeIncremental)
	} else {
		c.enterGen(nil)
	}
}

func (c *Collector) stepModeLocked() bool {
	switch c.mode {
	case ModeIncremental, ModeGenMajor:
		stepSize := ApplyGCParam(c.params[ParamStepSize], 100)
		return c.incStep(stepSize)
	case ModeGenMinor:
		if c.youngCollection() {
			return true
		}
		// Match lgc.c:1753-1755: luaC_step always runs setminordebt after youngcollection,
		// including when youngcollection transitioned the collector into KGC_GENMAJOR.
		c.setMinorDebt()
	}
	return false
}

// Step performs one automatic GC step according to the active mode (matching luaC_step).
func (c *Collector) Step() {
	if c.IsInternallyStopped() {
		return
	}
	if !c.running {
		c.setDebtTarget(20000)
		return
	}
	c.inGC = true
	defer func() { c.inGC = false }()
	c.stepModeLocked()
}

// runExplicitStep executes one explicit GC step with user-stop temporarily cleared
// (matching PUC-Rio lapi.c:1203-1218: g->gcstp = 0; ...; g->gcstp = oldstp) and reports
// whether GC work ran and ended a collection cycle in GCSPause.
func (c *Collector) runExplicitStep() bool {
	if c.debt < c.debtThresh {
		return false
	}
	savedRunning := c.running
	c.running = true
	c.inGC = true
	aborted := false
	defer func() {
		c.inGC = false
		if !aborted {
			c.running = savedRunning
		}
	}()
	if c.stepModeLocked() {
		aborted = true
		return false
	}
	return c.state == GCSPause
}

// StepBytes performs an explicit GC step (matching Lua 5.5.1 lapi.c:LUA_GCSTEP):
//   - stepBytes <= 0 forces one basic step immediately;
//   - stepBytes > 0 advances GC debt by stepBytes and runs one basic step only when debt
//     reaches the threshold, using the configured ParamStepSize (never passing small n
//     directly into incStep where n/8 == 0 would trigger a full collection);
//   - returns (true, nil) iff work was performed and the collector ended in GCSPause,
//     or (false, ErrGCStopped) when internally stopped.
func (c *Collector) StepBytes(stepBytes int64) (bool, error) {
	if c.IsInternallyStopped() {
		return false, ErrGCStopped
	}
	if stepBytes <= 0 {
		if c.debt < c.debtThresh {
			c.debt = c.debtThresh
		}
	} else if c.debt <= math.MaxInt64-stepBytes {
		c.debt += stepBytes
	} else {
		c.debt = math.MaxInt64
	}
	return c.runExplicitStep(), nil
}

// StepIfDue runs one explicit GC step (ignoring user stop while honoring internal stop)
// when accumulated debt has already reached debtThresh, matching luaL_pushresult's
// lua_gc(L, LUA_GCSTEP, len) after the boxed result string has charged its allocation debt.
func (c *Collector) StepIfDue() {
	if !c.NeedsStep() {
		return
	}
	c.runExplicitStep()
}

// Full executes a complete garbage collection cycle (matching luaC_fullgc) and reports
// whether the collection ran. Non-emergency collections are ignored (returning false)
// while already inside GC, closing, or executing a __gc finalizer (matching Lua 5.5
// GCSTPGC/GCSTPCLS). When emergency is true, finalizers and cache shrinking are
// suppressed so allocation recovery never re-enters Lua code.
func (c *Collector) Full(emergency bool) bool {
	return c.FullWithRoots(emergency, nil)
}

// FullWithRoots behaves like Full while also invoking markExtra during root marking
// without retaining markExtra on Collector so caller-owned root slices never heap-escape.
func (c *Collector) FullWithRoots(emergency bool, markExtra func(*Collector)) bool {
	if c.inGC || c.closing || (c.gcStoppedByGC && !emergency) {
		return false
	}
	c.inGC = true
	prevEmergency := c.emergency
	c.emergency = emergency
	defer func() {
		c.emergency = prevEmergency
		c.inGC = false
	}()

	switch c.mode {
	case ModeGenMinor:
		c.minor2Inc(ModeIncremental)
		c.enterGen(markExtra)
	case ModeIncremental:
		c.fullInc(markExtra)
	case ModeGenMajor:
		c.mode = ModeIncremental
		if !c.fullInc(markExtra) {
			c.mode = ModeGenMajor
		}
	}
	return true
}

func (c *Collector) fullInc(markExtra func(*Collector)) bool {
	if c.keepInvariant() {
		// Turn existing black objects back to white before starting a fresh cycle.
		c.enterSweep()
	}
	if c.runUntilState(GCSPause, true, markExtra) {
		return true
	}
	if c.runUntilState(GCSCallFin, true, markExtra) {
		return true
	}
	if c.runUntilState(GCSPause, true, markExtra) {
		return true
	}
	c.setPause()
	return false
}

// FreeAll runs all remaining __gc finalizers in strict LIFO order and frees every
// arena object on allgc, tobefnz, and fixedgc (matching luaC_freeallobjects on State.Close).
func (c *Collector) FreeAll() {
	if c.freedAll {
		return
	}
	wasInFin := c.InFinalizer()
	if c.closing {
		if wasInFin {
			c.callAllPendingFinalizers()
			return
		}
	}
	c.closing = true
	c.inGC = true
	defer func() { c.inGC = false }()

	c.setModeLocked(ModeIncremental)
	c.separateToBeFnz(true)
	c.inGC = false
	c.callAllPendingFinalizers()
	if wasInFin {
		return
	}
	c.inGC = true

	freeList := func(head *ObjRef) {
		for *head != NullRef {
			cur := *head
			*head = c.arena.HeaderFast(cur).Next
			c.freeObj(cur)
		}
	}
	a := c.arena
	savedLedger := a.ledger
	var beforeLive, beforeMeta int64
	if savedLedger != nil {
		beforeLive = a.allocBytes
		beforeMeta = a.MetadataBytes()
		a.ledger = nil
	}
	freeList(&c.allgc)
	freeList(&c.finobj)
	freeList(&c.tobefnz)
	freeList(&c.fixedgc)
	for pid := uint32(1); int(pid) < len(a.pages); pid++ {
		meta := &a.pageMeta[pid]
		if !meta.active || !meta.isGC {
			continue
		}
		cwWords := classWords[meta.class]
		for wi := 0; wi < len(meta.liveBits) && meta.active; wi++ {
			for meta.active {
				w := meta.liveBits[wi]
				if w == 0 {
					break
				}
				b := uint32(bits.TrailingZeros64(w))
				ref := makePageRef(pid, uint16((uint32(wi)<<6)+b)*cwWords)
				c.freeObj(ref)
			}
		}
	}
	if savedLedger != nil {
		a.ledger = savedLedger
		savedLedger.applyDelta(a.allocBytes-beforeLive, a.MetadataBytes()-beforeMeta, false)
	}
	c.clearGrayLists()
	c.sweepList = sweepListNone
	c.sweepPrev = NullRef
	c.sweepPageID = 0
	c.sweepPageEnd = 0
	c.sweepWordIdx = 0
	c.freedAll = true
}
