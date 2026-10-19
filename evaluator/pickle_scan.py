"""Static scan of PyTorch checkpoints for dangerous pickle imports (no unpickling is performed).

A `.pt` file is a ZIP archive containing `*/data.pkl`. We walk the pickle opcodes and collect every
GLOBAL / STACK_GLOBAL reference. References to modules that can execute code or touch the OS are rejected.
"""
import pickletools
import zipfile

DENY_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "ctypes", "importlib", "runpy", "pty",
    "webbrowser", "http", "urllib", "ftplib", "smtplib", "telnetlib", "pickle", "marshal", "code", "codeop",
    "multiprocessing", "threading", "asyncio", "requests", "builtins_eval", "commands", "popen2", "platform",
    "tempfile", "glob", "pathlib_exec", "signal", "resource", "pdb", "timeit", "cProfile", "profile",
}
DENY_BUILTINS = {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals",
                 "setattr", "delattr", "vars", "getattr_exec"}
KNOWN_OK_PREFIXES = ("torch", "torchvision", "collections", "numpy", "ultralytics", "copyreg", "_codecs",
                     "typing", "types", "functools", "pathlib", "argparse", "dataclasses", "enum", "datetime",
                     "_operator", "operator", "re", "math", "builtins", "__builtin__", "_pickle", "yaml")


class ScanResult:
    def __init__(self):
        self.globals: list[str] = []
        self.dangerous: list[str] = []
        self.unknown: list[str] = []

    @property
    def safe(self) -> bool:
        return not self.dangerous


def _classify(module: str, name: str, res: ScanResult):
    ref = f"{module}.{name}"
    if ref not in res.globals:
        res.globals.append(ref)
    root = module.split(".")[0]
    if root in DENY_MODULES or (root in ("builtins", "__builtin__") and name in DENY_BUILTINS):
        res.dangerous.append(ref)
    elif not module.startswith(KNOWN_OK_PREFIXES):
        res.unknown.append(ref)


def scan_pickle_bytes(data: bytes, res: ScanResult):
    memo: dict[int, str] = {}
    recent: list[str] = []  # most recent string pushes (for STACK_GLOBAL)
    for op, arg, _pos in pickletools.genops(data):
        n = op.name
        if n in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8", "SHORT_BINSTRING", "BINSTRING", "STRING"):
            recent.append(str(arg))
            recent = recent[-4:]
        elif n == "MEMOIZE":
            if recent:
                memo[len(memo)] = recent[-1]
        elif n in ("BINPUT", "LONG_BINPUT"):
            if recent:
                memo[arg] = recent[-1]
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            if arg in memo:
                recent.append(memo[arg])
                recent = recent[-4:]
        elif n == "GLOBAL":
            module, name = str(arg).split(" ", 1)
            _classify(module, name, res)
        elif n == "STACK_GLOBAL":
            if len(recent) >= 2:
                _classify(recent[-2], recent[-1], res)
            else:
                res.dangerous.append("<unresolvable STACK_GLOBAL>")


def scan_checkpoint(path) -> ScanResult:
    res = ScanResult()
    if not zipfile.is_zipfile(path):
        res.dangerous.append("<not a PyTorch zip checkpoint>")
        return res
    with zipfile.ZipFile(path) as z:
        pkls = [n for n in z.namelist() if n.endswith(".pkl")]
        if not pkls:
            res.dangerous.append("<no pickle payload found>")
        for n in pkls:
            info = z.getinfo(n)
            if info.file_size > 512 * 1024 * 1024:
                res.dangerous.append(f"<oversized pickle {n}>")
                continue
            scan_pickle_bytes(z.read(n), res)
    return res
