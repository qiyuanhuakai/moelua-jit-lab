// Command moelua-slim is a non-interactive Lua 5.5.1 CLI built without
// github.com/chzyer/readline (and therefore without net/dnsmessage).
//
// Supported: arg table, script file, --, - (stdin), piped stdin, -e, -l, -E,
// -W, -v, -jit, LUA_INIT_5_5/LUA_INIT, error formatting, exit codes, and SIGINT.
// Explicitly rejected (exit 1): -i and interactive TTY startup with no script/-e/-v.
// Build with -tags moelualibbase to open only vm.LibBase (library pruning).
package main

import (
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"unsafe"

	"github.com/yuchanns/moelua/vm"
)

const luaReleaseBanner = "MoeLua Slim (Lua 5.5.1, " + slimLibName + ")  Copyright (C) 2026 MoeLua Contributors"

type cliFlags struct {
	hasE    bool
	hasI    bool
	hasV    bool
	hasNoE  bool
	hasJIT  bool
	script  int
	badOpt  string
	needArg string
}

func collectArgs(argv []string) cliFlags {
	var f cliFlags
	for i := 1; i < len(argv); i++ {
		arg := argv[i]
		if !strings.HasPrefix(arg, "-") {
			f.script = i
			return f
		}
		if arg == "--" {
			if i+1 < len(argv) {
				f.script = i + 1
			}
			return f
		}
		if arg == "-" {
			f.script = i
			return f
		}
		if arg == "-jit" {
			f.hasJIT = true
			continue
		}
		switch arg[1] {
		case 'E':
			if len(arg) > 2 {
				f.badOpt = arg
				return f
			}
			f.hasNoE = true
		case 'W':
			if len(arg) > 2 {
				f.badOpt = arg
				return f
			}
		case 'i':
			if len(arg) > 2 {
				f.badOpt = arg
				return f
			}
			f.hasI = true
			return f
		case 'v':
			if len(arg) > 2 {
				f.badOpt = arg
				return f
			}
			f.hasV = true
		case 'e':
			f.hasE = true
			if len(arg) == 2 {
				i++
				if i >= len(argv) || strings.HasPrefix(argv[i], "-") {
					f.needArg = "-e"
					return f
				}
			}
		case 'l':
			if len(arg) == 2 {
				i++
				if i >= len(argv) || strings.HasPrefix(argv[i], "-") {
					f.needArg = "-l"
					return f
				}
			}
		default:
			f.badOpt = arg
			return f
		}
	}
	return f
}

func printUsage(progName, badOpt, needArg string) {
	if needArg != "" {
		fmt.Fprintf(os.Stderr, "%s: '%s' needs argument\n", progName, needArg)
	} else if badOpt != "" {
		fmt.Fprintf(os.Stderr, "%s: unrecognized option '%s'\n", progName, badOpt)
	}
	fmt.Fprintf(os.Stderr, "usage: %s [options] [script [args]]\n"+
		"Available options are:\n"+
		"  -e stat   execute string 'stat'\n"+
		"  -l mod    require library 'mod' into global 'mod'\n"+
		"  -l g=mod  require library 'mod' into global 'g'\n"+
		"  -v        show version information\n"+
		"  -E        ignore environment variables\n"+
		"  -W        turn warnings on\n"+
		"  -jit      enable native JIT backend (when compiled in)\n"+
		"  --        stop handling options\n"+
		"  -         stop handling options and execute stdin\n"+
		"Note: interactive REPL (-i) is not supported in moelua-slim.\n", progName)
}

func isStdinTerminal() bool {
	info, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}

func createArgTable(s *vm.State, argv []string, script int) error {
	narg := max(0, len(argv)-(script+1))
	argTbl, err := s.NewTable(narg, script+1)
	if err != nil {
		return err
	}
	mark := s.PinTempMark()
	if err := s.PinTemp(vm.TableValue(argTbl)); err != nil {
		s.UnpinTemp(mark)
		return err
	}
	for i := 0; i < len(argv); i++ {
		str1, err := s.Intern(argv[i])
		if err != nil {
			return err
		}
		if err := argTbl.RawSetInt(s, int64(i-script), vm.StringValue(str1)); err != nil {
			return err
		}
	}
	if err := s.Unprotected().SetGlobalMM("arg", vm.TableValue(argTbl)); err != nil {
		return err
	}
	s.UnpinTemp(mark)
	return nil
}

var intrFlag atomic.Bool

func armInterruptHandler(s *vm.State) func() {
	intrFlag.Store(false)
	sigCh := make(chan os.Signal, 2)
	done := make(chan struct{})
	signal.Notify(sigCh, os.Interrupt)
	s.SetInterruptFlag(&intrFlag)
	go func() {
		gotFirst := false
		for {
			select {
			case <-done:
				return
			case <-sigCh:
				if s.InChildExec() {
					continue
				}
				if gotFirst {
					os.Exit(130)
				}
				gotFirst = true
				intrFlag.Store(true)
			}
		}
	}()
	return func() {
		s.SetInterruptFlag(nil)
		signal.Stop(sigCh)
		close(done)
		intrFlag.Store(false)
	}
}

func lMessage(progName, msg string) {
	if progName != "" {
		fmt.Fprintf(os.Stderr, "%s: %s\n", progName, msg)
	} else {
		fmt.Fprintf(os.Stderr, "%s\n", msg)
	}
}

func formatLuaError(s *vm.State, err error, nonString string) string {
	var le *vm.LuaError
	if errors.As(err, &le) {
		if le.Val.IsString() || le.Val.IsNumber() {
			return s.FormatValue(le.Val)
		}
		return nonString
	}
	return err.Error()
}

func reportError(s *vm.State, err error) string {
	return formatLuaError(s, err, "(error message not a string)")
}

func msghandler(s *vm.State, errVal vm.Value) (vm.Value, error) {
	var msg string
	if errVal.IsString() || errVal.IsNumber() {
		msg = s.FormatValue(errVal)
	} else {
		if res, ok, err := s.Unprotected().CallToStringMeta(errVal); err != nil {
			return vm.NilValue(), err
		} else if ok && res.IsString() {
			return res, nil
		}
		msg = fmt.Sprintf("(error object is a %s value)", errVal.TypeName())
	}
	return s.Unprotected().Traceback(nil, msg, true, 1)
}

type cliState struct {
	s        *vm.State
	progName string
}

func newCLIState(noEnv, jit bool) (*cliState, error) {
	s, err := vm.NewOneShotStateWithLibs(slimLibMask, noEnv, 0, nil)
	if err != nil {
		return nil, err
	}
	if jit {
		s.SetJITEnabled(true)
	}
	if _, err := s.SetGCMode(vm.GCGenerational); err != nil {
		s.Close()
		return nil, err
	}
	return &cliState{s: s}, nil
}

func (c *cliState) doCall(progName string, fn vm.Value, args ...vm.Value) ([]vm.Value, bool) {
	disarm := armInterruptHandler(c.s)
	defer disarm()
	res, err := c.s.CallProtectedWithHandler(fn, msghandler, args...)
	if err != nil {
		lMessage(progName, reportError(c.s, err))
		return nil, false
	}
	return res, true
}

func (c *cliState) doChunkString(progName, chunkName, src string) bool {
	fn, err := c.s.LoadChunk([]byte(src), chunkName, vm.LoadOptions{HasMode: true, Mode: "t"})
	if err != nil {
		lMessage(progName, c.s.FormatError(err))
		return false
	}
	_, ok := c.doCall(progName, fn)
	return ok
}

func (c *cliState) doChunkFile(progName, path string, literalFile, passArgs bool) (bool, error) {
	var fn vm.Value
	var err error
	if path == "-" && !literalFile {
		if slimLibMask&vm.LibIO != 0 {
			fn, err = c.s.LoadFileReader(c.s.StdinReader(), "=stdin")
		} else {
			fn, err = c.s.LoadFileReader(os.Stdin, "=stdin")
		}
	} else {
		f, oerr := os.Open(path)
		if oerr != nil {
			reason := oerr.Error()
			var pe *os.PathError
			if errors.As(oerr, &pe) {
				reason = pe.Err.Error()
			}
			lMessage(progName, fmt.Sprintf("cannot open %s: %s", path, reason))
			return false, nil
		}
		if info, serr := f.Stat(); serr == nil && info.IsDir() {
			_ = f.Close()
			lMessage(progName, fmt.Sprintf("cannot read %s", path))
			return false, nil
		}
		fn, err = c.s.LoadFileReader(f, "@"+path)
		_ = f.Close()
		if err != nil {
			var pe *os.PathError
			if errors.As(err, &pe) {
				lMessage(progName, fmt.Sprintf("cannot read %s: %s", path, pe.Err.Error()))
				return false, nil
			}
		}
	}
	if err != nil {
		lMessage(progName, c.s.FormatError(err))
		return false, nil
	}
	var args []vm.Value
	if passArgs {
		mark := c.s.PinTempMark()
		var perr error
		args, perr = c.pushArgs(fn)
		if perr != nil {
			return false, perr
		}
		c.s.UnpinTemp(mark)
	}
	_, ok := c.doCall(progName, fn, args...)
	return ok, nil
}

func (c *cliState) pushArgs(fn vm.Value) ([]vm.Value, error) {
	if err := c.s.PinTemp(fn); err != nil {
		return nil, err
	}
	u := c.s.Unprotected()
	argVal, gerr := u.GetGlobalMM("arg")
	if gerr != nil {
		return nil, gerr
	}
	if !argVal.IsTable() {
		return nil, fmt.Errorf("'arg' is not a table")
	}
	if err := c.s.PinTemp(argVal); err != nil {
		return nil, err
	}
	rawLen, lerr := u.TableLen(argVal)
	if lerr != nil {
		return nil, lerr
	}
	n := int32(rawLen)
	if err := c.s.CheckStack(int64(n)+5, "too many arguments to script"); err != nil {
		return nil, err
	}
	if n <= 0 {
		return nil, nil
	}
	argTbl := c.s.AsTable(argVal)
	args := make([]vm.Value, n)
	for i := int32(1); i <= n; i++ {
		args[i-1] = argTbl.RawGetInt(c.s, int64(i))
	}
	return args, nil
}

func (c *cliState) doLibrary(progName, spec string) (bool, error) {
	globName := spec
	modName := spec
	if eq := strings.IndexByte(spec, '='); eq >= 0 {
		globName = spec[:eq]
		modName = spec[eq+1:]
	} else if dash := strings.IndexByte(globName, '-'); dash >= 0 {
		globName = globName[:dash]
	}
	u := c.s.Unprotected()
	reqFn, gerr := u.GetGlobalMM("require")
	if gerr != nil {
		return false, gerr
	}
	module, err := c.s.Intern(modName)
	if err != nil {
		return false, err
	}
	res, ok := c.doCall(progName, reqFn, vm.StringValue(module))
	if !ok {
		return false, nil
	}
	val := vm.NilValue()
	if len(res) > 0 {
		val = res[0]
	}
	mark := c.s.PinTempMark()
	if err := c.s.PinTemp(val); err != nil {
		return false, err
	}
	if serr := u.SetGlobalMM(globName, val); serr != nil {
		return false, serr
	}
	c.s.UnpinTemp(mark)
	return true, nil
}

func (c *cliState) handleLuaInit(progName string) (bool, error) {
	name := "LUA_INIT_5_5"
	val, ok := os.LookupEnv(name)
	if !ok {
		name = "LUA_INIT"
		val, ok = os.LookupEnv(name)
	}
	if !ok || val == "" {
		return true, nil
	}
	if strings.HasPrefix(val, "@") {
		return c.doChunkFile(progName, val[1:], true, false)
	}
	return c.doChunkString(progName, "="+name, val), nil
}

func (c *cliState) runArgs(progName string, argv []string, n int) (bool, error) {
	c.s.Warning("@off", false)
	for i := 1; i < n; i++ {
		arg := argv[i]
		if !strings.HasPrefix(arg, "-") {
			continue
		}
		if arg == "--" || arg == "-" {
			break
		}
		if arg == "-jit" {
			continue
		}
		switch arg[1] {
		case 'W':
			c.s.Warning("@on", false)
		case 'e':
			chunk := arg[2:]
			if chunk == "" {
				i++
				chunk = argv[i]
			}
			if !c.doChunkString(progName, "=(command line)", chunk) {
				return false, nil
			}
		case 'l':
			spec := arg[2:]
			if spec == "" {
				i++
				spec = argv[i]
			}
			ok, err := c.doLibrary(progName, spec)
			if err != nil {
				return false, err
			}
			if !ok {
				return false, nil
			}
		}
	}
	return true, nil
}

func (c *cliState) pmain(argv []string, flags cliFlags) (bool, error) {
	s := c.s
	progName := c.progName
	if flags.hasV {
		fmt.Fprintln(os.Stdout, luaReleaseBanner)
	}

	if err := createArgTable(s, argv, flags.script); err != nil {
		return false, err
	}

	if !flags.hasNoE {
		ok, err := c.handleLuaInit(progName)
		if err != nil {
			return false, err
		}
		if !ok {
			return false, nil
		}
	}

	optEnd := flags.script
	if optEnd == 0 {
		optEnd = len(argv)
	}
	if ok, err := c.runArgs(progName, argv, optEnd); err != nil {
		return false, err
	} else if !ok {
		return false, nil
	}

	if flags.script > 0 {
		literalFile := flags.script > 1 && argv[flags.script-1] == "--"
		if ok, err := c.doChunkFile(progName, argv[flags.script], literalFile, true); err != nil {
			return false, err
		} else if !ok {
			return false, nil
		}
	} else if !flags.hasE && !flags.hasV {
		if isStdinTerminal() {
			lMessage(progName, "interactive REPL is not supported in moelua-slim; pass a script, -e, or pipe stdin")
			return false, nil
		}
		if _, err := c.doChunkFile(progName, "-", false, false); err != nil {
			return false, err
		}
	}
	return true, nil
}

func main() {
	argv := os.Args
	progName := "moelua-slim"
	if len(argv) > 0 && argv[0] != "" {
		progName = argv[0]
	}

	flags := collectArgs(argv)
	if flags.hasI {
		lMessage(progName, "'-i' (interactive REPL) is not supported in moelua-slim")
		os.Exit(1)
	}
	if flags.badOpt != "" || flags.needArg != "" {
		printUsage(progName, flags.badOpt, flags.needArg)
		os.Exit(1)
	}

	c, cerr := newCLIState(flags.hasNoE, flags.hasJIT)
	if cerr != nil {
		lMessage(progName, cerr.Error())
		os.Exit(1)
	}
	c.progName = progName
	s := c.s

	var argvToken uint64 = 1
	if len(argv) > 0 {
		argvToken = uint64(uintptr(unsafe.Pointer(&argv[0])))
	}
	pmainFn, nerr := s.NewNative(&vm.NativeFunc{
		Fn: func(_ *vm.State, _ []vm.Value) ([]vm.Value, error) {
			ok, perr := c.pmain(argv, flags)
			if perr != nil {
				return nil, perr
			}
			if !ok {
				return nil, nil
			}
			return []vm.Value{vm.BoolValue(true)}, nil
		},
	})
	if nerr != nil {
		lMessage(c.progName, reportError(s, nerr))
		s.Close()
		os.Exit(1)
	}
	pmainMark := s.PinTempMark()
	res, callErr := s.CallProtected1(pmainFn, vm.NilValue(), vm.IntValue(int64(len(argv))), vm.LightUD(argvToken))
	s.UnpinTemp(pmainMark)
	if callErr != nil {
		lMessage(c.progName, reportError(s, callErr))
		s.Close()
		os.Exit(1)
	}
	result := !res.IsFalsy()

	s.Close()
	if !result {
		os.Exit(1)
	}
}
