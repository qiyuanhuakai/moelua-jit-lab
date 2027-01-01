"""Profile callback allocation opportunities with a temporary Go build overlay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
COUNTERS = "Created Direct Proven Bounds Empty PendingGC Observable Candidate ClosureSlotBytes".split()
ORACLE = """
local f, n, o = ...
N = assert(math.tointeger(n))
local v = table.pack(assert(loadfile(f))())
assert(v.n == 1 and (type(v[1]) == "string" or math.type(v[1]) == "integer"))
local out = assert(io.open(o, "wb"))
assert(out:write(type(v[1]), "\\n", tostring(v[1])))
assert(out:close())
"""


def build_probe(src, build):
    overlay = {}

    def emit(path, text):
        dst = build / Path(path).name
        dst.write_bytes(text.encode())
        overlay[str(src / path)] = str(dst)

    def insert(path, anchor, addition):
        text = (src / path).read_text("utf8")
        if text.count(anchor) != 1:
            raise RuntimeError(f"overlay source mismatch in {path} for {anchor}")
        emit(path, text.replace(anchor, anchor + "\n" + addition))

    insert("vm/state.go", "type State struct {", " lazySites map[lazyKey]*LazySite")
    insert("vm/interp_cold.go", "regs[w.A()] = ClosureValue(cl)",
           " s.observeLazy(th, ev.bp, ipc, w, regs, cl)")
    emit("vm/lazy_probe.go", (HERE / "probe.go.txt").read_text("utf8"))
    config = build / "overlay.json"
    config.write_text(json.dumps({"Replace": overlay}), encoding="utf8")
    main = build / "main.go"
    main.write_bytes((HERE / "main.go.txt").read_bytes())
    exe = build / "probe.exe"
    subprocess.run(["go", "build", "-overlay", config, "-o", exe, main],
                   check=True, cwd=src, env=dict(os.environ, CGO_ENABLED="0", GOWORK="off"))
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=HERE.parents[1], help="MoeLua checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--lua", type=Path, required=True, help="PUC Lua 5.5.1 executable")
    parser.add_argument("scripts", nargs="+", type=Path)
    a = parser.parse_args()
    if len({s.stem.casefold() for s in a.scripts}) != len(a.scripts):
        parser.error("script names must have distinct stems")
    lua = a.lua.resolve()
    version = subprocess.check_output([lua, "-v"], text=True, stderr=subprocess.STDOUT)
    if version.split()[:2] != ["Lua", "5.5.1"]:
        parser.error("requires PUC Lua 5.5.1")
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        build = Path(td).resolve()
        exe = build_probe(a.src.resolve(), build)
        ref = build / "oracle.lua"
        ref.write_bytes(ORACLE.encode())
        for i, script in enumerate(a.scripts):
            gold = build / f"gold-{i}"
            raw = build / f"raw-{i}.json"
            subprocess.run([lua, "-E", ref, script.resolve(), str(a.n), gold], check=True)
            subprocess.run([exe, script.resolve(), str(a.n), raw], check=True)
            result = json.loads(raw.read_bytes())
            if (result["type"] + "\n" + result["value"]).encode() != gold.read_bytes():
                raise RuntimeError(f"PUC mismatch for {script}")
            result.update(sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                          n=a.n, puc_match=True)
            result["totals"] = {k: sum(s[k] for s in result["sites"]) for k in COUNTERS}
            print(script.name, result["totals"], flush=True)
            (a.out / (script.stem + ".json")).write_text(json.dumps(result, indent=2),
                                                         encoding="utf8")


if __name__ == "__main__":
    main()
