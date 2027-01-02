//go:build (arm64 || amd64) && !moeluanojit && !moeluafloatnil && !moeluafaithful && !moeluaregcheck

package vm

import (
	"encoding/binary"
	"math"
	"runtime"
	"slices"
	"sync"
	"weak"

	"github.com/yuchanns/moelua/bytecode"
	"github.com/yuchanns/moelua/internal/jit/ir"
)

const (
	// maxStructuralCacheEntries caps the number of distinct compiled Tier-1 protos kept
	// in the structural-fingerprint LRU (deduplicating repeated DoString parses across VMs).
	maxStructuralCacheEntries = 64
	// maxStructuralProtoCodeLen skips structural-LRU snapshot storage for huge chunks
	// (those still share via the O(1) weak.Pointer[*bytecode.Proto] map when loaded as a Chunk).
	maxStructuralProtoCodeLen = 4096
)

type protoWeakKey struct {
	wp       weak.Pointer[bytecode.Proto]
	simd     bool
	algFlags ir.AlgFlags
}

type cachedTier1Entry struct {
	code         *jitCode
	hasFeedbackQ bool
}

// protoStructSig captures every immutable bytecode.Proto field read by Tier-1 baseline/SSA
// compilation so structural LRU matches are verified for exact equality without strongly
// retaining the original *bytecode.Proto or its child sub-proto tree.
type protoStructSig struct {
	simd       bool
	algFlags   ir.AlgFlags
	numParams  uint8
	maxStack   uint8
	isVararg   bool
	code       []bytecode.Instruction
	consts     []bytecode.Constant
	icSlot     []int32
	upvalNames []string
	subUpvals  [][]bytecode.UpvalDesc
}

type structuralCacheNode struct {
	hash  [16]byte
	sig   protoStructSig
	entry cachedTier1Entry
	prev  *structuralCacheNode
	next  *structuralCacheNode
}

type jitCodeCache struct {
	mu      sync.Mutex
	byProto map[protoWeakKey]cachedTier1Entry
	byHash  map[[16]byte][]*structuralCacheNode
	lruHead *structuralCacheNode // most recently used
	lruTail *structuralCacheNode // least recently used
	lruLen  int
}

var globalJITCache = &jitCodeCache{
	byProto: make(map[protoWeakKey]cachedTier1Entry, 64),
	byHash:  make(map[[16]byte][]*structuralCacheNode, maxStructuralCacheEntries),
}

// getOrCompileSharedTier1 returns a State-owned jitFunc backed by a shared, reference-counted
// Tier-1 jitCode for bp.proto. Independent States loading the same *bytecode.Proto (or parsing
// identical Lua source via DoString) share a single sealed RX executable mapping.
func getOrCompileSharedTier1(bp *boundProto, enableSIMD bool, algFlags ir.AlgFlags, algSink *ir.AlgReport) (*jitFunc, error) {
	p := bp.proto
	fb := &ir.Feedback{EnableSIMD: enableSIMD, AlgFlags: algFlags, AlgSink: algSink}
	if p == nil || len(p.Code) == 0 || algSink != nil || algFlags&(ir.AlgDryRun|ir.AlgTrace) != 0 {
		compiled, err := compileBaselineNative(bp, fb)
		if err == nil && compiled != nil && p != nil {
			compiled.hasFeedbackQ = protoNeedsFeedback(p)
		}
		return compiled, err
	}
	wk := protoWeakKey{wp: weak.Make(p), simd: enableSIMD, algFlags: algFlags}

	// Fast path 1: exact *bytecode.Proto pointer hit (O(1), zero hashing).
	globalJITCache.mu.Lock()
	if ent, ok := globalJITCache.byProto[wk]; ok {
		ent.code.retain()
		globalJITCache.mu.Unlock()
		return &jitFunc{
			proto:        p,
			code:         ent.code,
			pcEntries:    ent.code.pcEntries,
			tier:         1,
			hasFeedbackQ: ent.hasFeedbackQ,
		}, nil
	}

	// Fast path 2: structural fingerprint hit for identical DoString parses across States.
	// Skip fixed-buffer ('B') protos because snapshotProtoSig shallow-copies constant/upvalue
	// strings that alias caller-owned buffers and would pin them after the State closes;
	// fixed protos still share via the weak *bytecode.Proto map while live.
	canStruct := !p.IsFixed() && len(p.Code) <= maxStructuralProtoCodeLen
	var fp [16]byte
	if canStruct {
		fp = fingerprintProto(p, enableSIMD, algFlags)
		if node := globalJITCache.findStructuralLocked(fp, p, enableSIMD, algFlags); node != nil {
			globalJITCache.touchLocked(node)
			ent := node.entry
			globalJITCache.insertWeakLocked(p, wk, ent)
			ent.code.retain() // caller's ref
			globalJITCache.mu.Unlock()
			return &jitFunc{
				proto:        p,
				code:         ent.code,
				pcEntries:    ent.code.pcEntries,
				tier:         1,
				hasFeedbackQ: ent.hasFeedbackQ,
			}, nil
		}
	}
	globalJITCache.mu.Unlock()

	// Compile outside the mutex so concurrent VMs never serialize on codegen/execmem.
	compiled, err := compileBaselineNative(bp, fb)
	if err != nil || compiled == nil || compiled.code == nil {
		return compiled, err
	}
	compiled.hasFeedbackQ = protoNeedsFeedback(p)
	newEnt := cachedTier1Entry{
		code:         compiled.code,
		hasFeedbackQ: compiled.hasFeedbackQ,
	}

	globalJITCache.mu.Lock()
	// Re-check in case another goroutine finished compiling the same proto concurrently.
	if ent, ok := globalJITCache.byProto[wk]; ok {
		ent.code.retain()
		globalJITCache.mu.Unlock()
		compiled.free() // release duplicate compiled region
		return &jitFunc{
			proto:        p,
			code:         ent.code,
			pcEntries:    ent.code.pcEntries,
			tier:         1,
			hasFeedbackQ: ent.hasFeedbackQ,
		}, nil
	}
	var evicted *jitCode
	if canStruct {
		if node := globalJITCache.findStructuralLocked(fp, p, enableSIMD, algFlags); node != nil {
			globalJITCache.touchLocked(node)
			ent := node.entry
			globalJITCache.insertWeakLocked(p, wk, ent)
			ent.code.retain()
			globalJITCache.mu.Unlock()
			compiled.free() // release duplicate compiled region
			return &jitFunc{
				proto:        p,
				code:         ent.code,
				pcEntries:    ent.code.pcEntries,
				tier:         1,
				hasFeedbackQ: ent.hasFeedbackQ,
			}, nil
		}
		evicted = globalJITCache.insertStructuralLocked(fp, snapshotProtoSig(p, enableSIMD, algFlags), newEnt)
	}
	globalJITCache.insertWeakLocked(p, wk, newEnt)
	globalJITCache.mu.Unlock()
	if evicted != nil {
		evicted.release()
	}

	return compiled, nil
}

func (c *jitCodeCache) insertWeakLocked(p *bytecode.Proto, wk protoWeakKey, ent cachedTier1Entry) {
	if _, exists := c.byProto[wk]; exists {
		return
	}
	ent.code.retain()
	c.byProto[wk] = ent
	runtime.AddCleanup(p, cleanupSharedProtoEntry, wk)
}

func cleanupSharedProtoEntry(wk protoWeakKey) {
	globalJITCache.mu.Lock()
	ent, ok := globalJITCache.byProto[wk]
	if ok {
		delete(globalJITCache.byProto, wk)
	}
	globalJITCache.mu.Unlock()
	if ok && ent.code != nil {
		ent.code.release()
	}
}

type staticCallHints uint16

const (
	hintPCall staticCallHints = 1 << iota
	hintSub
	hintByte
	hintFloor
	hintSqrt
	hintAbs
	hintMax
	hintAssert
	hintSelect
	hintToString
	hintChar
)

// staticNativeHintBit returns the call-hint bit for an exact runtime-resolved
// static builtin identity on s, or 0 for any other value.
func (s *State) staticNativeHintBit(v Value) uint16 {
	if v.tag != tagStaticNative || s == nil {
		return 0
	}
	idx := uint32(v.bits)
	if idx == 0 {
		return 0
	}
	switch idx {
	case uint32(s.natives.pcallIdx):
		return uint16(hintPCall)
	case uint32(s.natives.strSubIdx):
		return uint16(hintSub)
	case uint32(s.natives.strByteIdx):
		return uint16(hintByte)
	case uint32(s.natives.strCharIdx):
		return uint16(hintChar)
	case uint32(s.natives.floorIdx):
		return uint16(hintFloor)
	case uint32(s.natives.sqrtIdx):
		return uint16(hintSqrt)
	case uint32(s.natives.absIdx):
		return uint16(hintAbs)
	case uint32(s.natives.maxIdx):
		return uint16(hintMax)
	case uint32(s.natives.assertIdx):
		return uint16(hintAssert)
	case uint32(s.nativeSelectIdx()):
		return uint16(hintSelect)
	case uint32(s.nativeToStringIdx()):
		return uint16(hintToString)
	}
	return 0
}

// scanStaticCallHints derives static-native OP_CALL inline hints strictly from
// runtime-resolved Tier-2 feedback (never from variable names, upvalue names, or
// string constants). When fb is nil (Tier-1), no speculative fast paths are emitted;
// omitted fast paths always fall through safely to the Go cold path.
func scanStaticCallHints(p *bytecode.Proto, fb *ir.Feedback) staticCallHints {
	if p == nil || fb == nil {
		return 0
	}
	h := staticCallHints(fb.ObservedNatives)
	if len(fb.AssertCalls) > 0 {
		h |= hintAssert
	}
	for _, ic := range fb.IntrinsicCalls {
		switch ic.Kind {
		case ir.IntrinsicSqrt:
			h |= hintSqrt
		case ir.IntrinsicAbs:
			h |= hintAbs
		}
	}
	return h
}

func (c *jitCodeCache) findStructuralLocked(fp [16]byte, p *bytecode.Proto, simd bool, algFlags ir.AlgFlags) *structuralCacheNode {
	bucket := c.byHash[fp]
	for _, node := range bucket {
		if sigMatchesProto(&node.sig, p, simd, algFlags) {
			return node
		}
	}
	return nil
}

func (c *jitCodeCache) insertStructuralLocked(fp [16]byte, sig protoStructSig, ent cachedTier1Entry) *jitCode {
	ent.code.retain()
	node := &structuralCacheNode{
		hash:  fp,
		sig:   sig,
		entry: ent,
	}
	c.byHash[fp] = append(c.byHash[fp], node)
	c.pushFrontLocked(node)
	c.lruLen++
	if c.lruLen > maxStructuralCacheEntries {
		ev := c.lruTail
		c.removeNodeLocked(ev)
		c.lruLen--
		bucket := c.byHash[ev.hash]
		for i, n := range bucket {
			if n == ev {
				bucket[i] = bucket[len(bucket)-1]
				bucket = bucket[:len(bucket)-1]
				break
			}
		}
		if len(bucket) == 0 {
			delete(c.byHash, ev.hash)
		} else {
			c.byHash[ev.hash] = bucket
		}
		return ev.entry.code
	}
	return nil
}

func (c *jitCodeCache) touchLocked(node *structuralCacheNode) {
	if c.lruHead == node {
		return
	}
	c.removeNodeLocked(node)
	c.pushFrontLocked(node)
}

func (c *jitCodeCache) pushFrontLocked(node *structuralCacheNode) {
	node.prev = nil
	node.next = c.lruHead
	if c.lruHead != nil {
		c.lruHead.prev = node
	} else {
		c.lruTail = node
	}
	c.lruHead = node
}

func (c *jitCodeCache) removeNodeLocked(node *structuralCacheNode) {
	if node.prev != nil {
		node.prev.next = node.next
	} else {
		c.lruHead = node.next
	}
	if node.next != nil {
		node.next.prev = node.prev
	} else {
		c.lruTail = node.prev
	}
	node.prev = nil
	node.next = nil
}

// clearSharedJITCodeCache releases all cached references held by the global cache (for tests).
// Live States retain their own references and continue executing safely until closed.
func clearSharedJITCodeCache() {
	globalJITCache.mu.Lock()
	var toRelease []*jitCode
	for k, ent := range globalJITCache.byProto {
		delete(globalJITCache.byProto, k)
		if ent.code != nil {
			toRelease = append(toRelease, ent.code)
		}
	}
	for n := globalJITCache.lruHead; n != nil; n = n.next {
		if n.entry.code != nil {
			toRelease = append(toRelease, n.entry.code)
		}
	}
	clear(globalJITCache.byHash)
	globalJITCache.lruHead = nil
	globalJITCache.lruTail = nil
	globalJITCache.lruLen = 0
	globalJITCache.mu.Unlock()
	for _, code := range toRelease {
		code.release()
	}
}

// fingerprintProto computes a fast zero-allocation 128-bit structural hash of p.
// Exact equality is always verified by sigMatchesProto on hash lookup.
func fingerprintProto(p *bytecode.Proto, simd bool, algFlags ir.AlgFlags) [16]byte {
	const (
		p1 = uint64(0x9e3779b97f4a7c15)
		p2 = uint64(0xbf58476d1ce4e5b9)
		p3 = uint64(0x94d049bb133111eb)
	)
	h1 := uint64(14695981039346656037)
	h2 := uint64(0x6c62272e07bb0142)
	mix := func(v uint64) {
		h1 ^= v
		h1 *= p2
		h1 ^= h1 >> 31
		h2 ^= v + p1
		h2 *= p3
		h2 ^= h2 >> 29
	}
	mixStr := func(s string) {
		mix(uint64(len(s)))
		i := 0
		for ; i+8 <= len(s); i += 8 {
			w := uint64(s[i]) | uint64(s[i+1])<<8 | uint64(s[i+2])<<16 | uint64(s[i+3])<<24 |
				uint64(s[i+4])<<32 | uint64(s[i+5])<<40 | uint64(s[i+6])<<48 | uint64(s[i+7])<<56
			mix(w)
		}
		if i < len(s) {
			var tail uint64
			for shift := uint(0); i < len(s); i, shift = i+1, shift+8 {
				tail |= uint64(s[i]) << shift
			}
			mix(tail)
		}
	}

	var hdr uint64 = uint64(algFlags) << 32
	if simd {
		hdr |= 1
	}
	if p.IsVararg() {
		hdr |= 2
	}
	hdr |= uint64(p.NumParams)<<8 | uint64(p.MaxStackSize)<<16
	mix(hdr)

	mix(uint64(len(p.Code)))
	for _, w := range p.Code {
		mix(uint64(w))
	}
	mix(uint64(len(p.Consts)))
	for _, k := range p.Consts {
		switch k.Kind {
		case bytecode.ConstInt:
			mix(uint64(k.Kind))
			mix(uint64(k.Int))
		case bytecode.ConstFloat:
			mix(uint64(k.Kind))
			mix(math.Float64bits(k.Float))
		case bytecode.ConstString:
			mix(uint64(k.Kind))
			mixStr(k.Str)
		default:
			mix(uint64(k.Kind))
		}
	}
	mix(uint64(len(p.ICSlot)))
	for _, s := range p.ICSlot {
		mix(uint64(uint32(s)))
	}
	mix(uint64(len(p.Upvalues)))
	for _, uv := range p.Upvalues {
		mixStr(uv.Name)
	}
	mix(uint64(len(p.Protos)))
	for _, sub := range p.Protos {
		mix(uint64(len(sub.Upvalues)))
		for _, uv := range sub.Upvalues {
			mix(uint64(uv.InStack) | uint64(uv.Idx)<<8 | uint64(uv.Kind)<<16)
		}
	}
	var out [16]byte
	binary.LittleEndian.PutUint64(out[0:8], h1)
	binary.LittleEndian.PutUint64(out[8:16], h2)
	return out
}

func snapshotProtoSig(p *bytecode.Proto, simd bool, algFlags ir.AlgFlags) protoStructSig {
	upNames := make([]string, len(p.Upvalues))
	for i, uv := range p.Upvalues {
		upNames[i] = uv.Name
	}
	var subUpvals [][]bytecode.UpvalDesc
	if len(p.Protos) > 0 {
		subUpvals = make([][]bytecode.UpvalDesc, len(p.Protos))
		for i, sub := range p.Protos {
			subUpvals[i] = slices.Clone(sub.Upvalues)
		}
	}
	return protoStructSig{
		simd:       simd,
		algFlags:   algFlags,
		numParams:  p.NumParams,
		maxStack:   p.MaxStackSize,
		isVararg:   p.IsVararg(),
		code:       slices.Clone(p.Code),
		consts:     slices.Clone(p.Consts),
		icSlot:     slices.Clone(p.ICSlot),
		upvalNames: upNames,
		subUpvals:  subUpvals,
	}
}

func sigMatchesProto(sig *protoStructSig, p *bytecode.Proto, simd bool, algFlags ir.AlgFlags) bool {
	if sig.simd != simd ||
		sig.algFlags != algFlags ||
		sig.numParams != p.NumParams ||
		sig.maxStack != p.MaxStackSize ||
		sig.isVararg != p.IsVararg() ||
		len(sig.code) != len(p.Code) ||
		len(sig.consts) != len(p.Consts) ||
		len(sig.icSlot) != len(p.ICSlot) ||
		len(sig.upvalNames) != len(p.Upvalues) {
		return false
	}
	if !slices.Equal(sig.code, p.Code) || !slices.Equal(sig.icSlot, p.ICSlot) {
		return false
	}
	for i, k := range p.Consts {
		sk := sig.consts[i]
		if sk.Kind != k.Kind {
			return false
		}
		switch k.Kind {
		case bytecode.ConstInt:
			if sk.Int != k.Int {
				return false
			}
		case bytecode.ConstFloat:
			if math.Float64bits(sk.Float) != math.Float64bits(k.Float) {
				return false
			}
		case bytecode.ConstString:
			if sk.Str != k.Str {
				return false
			}
		}
	}
	for i, uv := range p.Upvalues {
		if sig.upvalNames[i] != uv.Name {
			return false
		}
	}
	if len(sig.subUpvals) != len(p.Protos) {
		return false
	}
	for i, sub := range p.Protos {
		if len(sig.subUpvals[i]) != len(sub.Upvalues) {
			return false
		}
		for j, uv := range sub.Upvalues {
			suv := sig.subUpvals[i][j]
			if suv.InStack != uv.InStack || suv.Idx != uv.Idx || suv.Kind != uv.Kind {
				return false
			}
		}
	}
	return true
}
