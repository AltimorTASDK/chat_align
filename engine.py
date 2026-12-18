"""Inference: llama.cpp's official CUDA build, driven through ctypes.

The replies share one KV prefix and are decoded as one batch, with sampling on the GPU. The same
process also trains: `Engine.tensors` holds the device addresses of llama.cpp's quantized weights,
KV cache and LoRA tensors, which train.py wraps as torch tensors. Both libraries use the same CUDA
context, so there is one copy of the weights and an optimizer step is live in the next decode.

The struct layouts below belong to RELEASE. Re-check them against llama.h before changing it.
"""

import codecs
import ctypes as C
import hashlib
import os
import random
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch  # loaded before ggml-cuda.dll, which then shares torch's CUDA runtime DLLs

RELEASE = "b13418"
ARCHIVE = f"llama-{RELEASE}-bin-win-cuda-12.4-x64.zip"
ARCHIVE_SHA256 = "cf3b381c1ecfa6bbbc8b77b981eb7c2086aec6a9a7db4ed8962a9ec1e2be0e1b"
LIB_DIR = Path(__file__).resolve().parent / ".cache" / "llama.cpp" / RELEASE
MODEL = ("mradermacher/Open-Reasoner-Zero-7B-i1-GGUF", "Open-Reasoner-Zero-7B.i1-Q4_K_M.gguf")

CONTEXT = 32768  # tokens the conversation may use
CELLS = 45056  # KV cells: the conversation plus room for the parallel replies
BATCH = 512

GGML_F16 = 1


# ---------------------------------------------------------------- bindings


class ModelParams(C.Structure):
    _fields_ = [
        ("devices", C.c_void_p),
        ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32),
        ("split_mode", C.c_int),
        ("load_mode", C.c_int),
        ("lazy_mode", C.c_int),
        ("main_gpu", C.c_int32),
        ("tensor_split", C.c_void_p),
        ("progress_callback", C.c_void_p),
        ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p),
        ("vocab_only", C.c_bool),
        ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool),
        ("no_host", C.c_bool),
        ("no_alloc", C.c_bool),
        ("load_mtp", C.c_bool),
    ]


class ContextParams(C.Structure):
    _fields_ = [
        ("n_ctx", C.c_uint32),
        ("n_batch", C.c_uint32),
        ("n_ubatch", C.c_uint32),
        ("n_seq_max", C.c_uint32),
        ("n_rs_seq", C.c_uint32),
        ("n_outputs_max", C.c_uint32),
        ("n_outputs_max_per_seq", C.c_uint32),
        ("n_threads", C.c_int32),
        ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int),
        ("rope_scaling_type", C.c_int),
        ("pooling_type", C.c_int),
        ("attention_type", C.c_int),
        ("flash_attn_type", C.c_int),
        ("rope_freq_base", C.c_float),
        ("rope_freq_scale", C.c_float),
        ("yarn_ext_factor", C.c_float),
        ("yarn_attn_factor", C.c_float),
        ("yarn_beta_fast", C.c_float),
        ("yarn_beta_slow", C.c_float),
        ("yarn_orig_ctx", C.c_uint32),
        ("cb_eval", C.c_void_p),
        ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int),
        ("type_v", C.c_int),
        ("moe_cache_size", C.c_size_t),
        ("moe_cache_cpu_share", C.c_float),
        ("abort_callback", C.c_void_p),
        ("abort_callback_data", C.c_void_p),
        ("embeddings", C.c_bool),
        ("offload_kqv", C.c_bool),
        ("no_perf", C.c_bool),
        ("op_offload", C.c_bool),
        ("swa_full", C.c_bool),
        ("kv_unified", C.c_bool),
        ("samplers", C.c_void_p),
        ("n_samplers", C.c_size_t),
        ("ctx_other", C.c_void_p),
    ]


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.c_void_p),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


class SamplerChainParams(C.Structure):
    _fields_ = [("no_perf", C.c_bool)]


class GgmlTensor(C.Structure):
    pass


GgmlTensor._fields_ = [
    ("type", C.c_int),
    ("buffer", C.c_void_p),
    ("ne", C.c_int64 * 4),
    ("nb", C.c_size_t * 4),
    ("op", C.c_int),
    ("op_params", C.c_int32 * 16),
    ("flags", C.c_int32),
    ("src", C.POINTER(GgmlTensor) * 10),
    ("view_src", C.POINTER(GgmlTensor)),
    ("view_offs", C.c_size_t),
    ("data", C.c_void_p),
    ("name", C.c_char * 64),
    ("extra", C.c_void_p),
    ("padding", C.c_char * 8),
]

LogCallback = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)
EvalCallback = C.CFUNCTYPE(C.c_bool, C.POINTER(GgmlTensor), C.c_bool, C.c_void_p)

P, I32, U32, F32 = C.c_void_p, C.c_int32, C.c_uint32, C.c_float
API = {
    "llama_backend_init": (None, []),
    "llama_log_set": (None, [LogCallback, P]),
    "llama_model_default_params": (ModelParams, []),
    "llama_context_default_params": (ContextParams, []),
    "llama_model_load_from_file": (P, [C.c_char_p, ModelParams]),
    "llama_init_from_model": (P, [P, ContextParams]),
    "llama_free": (None, [P]),
    "llama_model_free": (None, [P]),
    "llama_model_get_vocab": (P, [P]),
    "llama_get_memory": (P, [P]),
    "llama_memory_clear": (None, [P, C.c_bool]),
    "llama_memory_seq_rm": (C.c_bool, [P, I32, I32, I32]),
    "llama_memory_seq_cp": (None, [P, I32, I32, I32, I32]),
    "llama_adapter_lora_init": (P, [P, C.c_char_p]),
    "llama_set_adapters_lora": (I32, [P, C.POINTER(P), C.c_size_t, C.POINTER(F32)]),
    "llama_tokenize": (I32, [P, C.c_char_p, I32, C.POINTER(I32), I32, C.c_bool, C.c_bool]),
    "llama_token_to_piece": (I32, [P, I32, C.c_char_p, I32, I32, C.c_bool]),
    "llama_vocab_is_eog": (C.c_bool, [P, I32]),
    "llama_batch_init": (Batch, [I32, I32, I32]),
    "llama_decode": (I32, [P, Batch]),
    "llama_synchronize": (None, [P]),
    "llama_set_sampler": (C.c_bool, [P, I32, P]),
    "llama_get_sampled_token_ith": (I32, [P, I32]),
    "llama_get_logits_ith": (C.POINTER(F32), [P, I32]),
    "llama_sampler_chain_init": (P, [SamplerChainParams]),
    "llama_sampler_chain_add": (None, [P, P]),
    "llama_sampler_init_greedy": (P, []),
    "llama_sampler_init_dist": (P, [U32]),
    "llama_sampler_init_top_k": (P, [I32]),
    "llama_sampler_init_top_p": (P, [F32, C.c_size_t]),
    "llama_sampler_init_temp": (P, [F32]),
}


def fetch_model() -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(*MODEL, local_files_only=True)
    except FileNotFoundError:
        return hf_hub_download(*MODEL)


def fetch_library():
    if (LIB_DIR / "llama.dll").exists():
        return
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    archive = LIB_DIR / ARCHIVE
    print(f"Downloading {ARCHIVE} ...", flush=True)
    urllib.request.urlretrieve(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ARCHIVE}", archive
    )
    with open(archive, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        archive.unlink()
        raise RuntimeError(f"{ARCHIVE} has an unexpected SHA-256: {digest}")
    with zipfile.ZipFile(archive) as z:
        dlls = [n for n in z.namelist() if n.endswith(".dll") and "/" not in n]
        # llama.dll last: its presence marks a complete install
        z.extractall(LIB_DIR, sorted(dlls, key=lambda n: n == "llama.dll"))
    archive.unlink()


def load_library(log) -> C.CDLL:
    fetch_library()
    # torch and ggml-cpu each bring an OpenMP runtime, and the second to start aborts the process
    # unless this is set. Here ggml's CPU backend only looks up token embeddings, on one thread
    # (see n_threads), so it never opens a parallel region and the two cannot interfere.
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    # The release ships Turing kernels as PTX. The driver compiles them once, which takes about two
    # minutes, and caches the result here.
    os.environ.setdefault("CUDA_CACHE_PATH", str(LIB_DIR.parent / "jit"))
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
    torch.cuda.init()
    os.add_dll_directory(str(LIB_DIR))
    lib = C.CDLL(str(LIB_DIR / "llama.dll"))
    for name, (restype, argtypes) in API.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes
    lib.llama_log_set(log, None)  # before loading the backends, which would write to the terminal
    ggml = C.CDLL(str(LIB_DIR / "ggml.dll"))
    ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
    ggml.ggml_backend_load_all_from_path.restype = None
    ggml.ggml_backend_load_all_from_path(str(LIB_DIR).encode())
    return lib


@dataclass
class TensorInfo:
    data: int
    type: int
    ne: tuple
    nb: tuple


class EvalHook:
    """Finds the device addresses of llama.cpp's tensors.

    llama.cpp fixes its graph-eval callback at context creation and calls it for every node. A
    Python callback there would cost milliseconds per token, so the callback is a 3-byte
    trampoline, `jmp [user_data]`. Its slot normally points at a native `return false`, and at a
    Python function only during the one decode that captures the addresses.
    """

    def __init__(self):
        k32 = C.WinDLL("kernel32")
        k32.VirtualAlloc.restype = P
        k32.VirtualAlloc.argtypes = [P, C.c_size_t, C.c_uint32, C.c_uint32]
        k32.VirtualProtect.argtypes = [P, C.c_size_t, C.c_uint32, C.POINTER(C.c_uint32)]
        code = b"\x41\xff\x20" + b"\x31\xc0\xc3"  # jmp [r8]; xor eax, eax; ret
        self.address = k32.VirtualAlloc(None, 4096, 0x3000, 0x04)  # commit | reserve, read-write
        C.memmove(self.address, code, len(code))
        k32.VirtualProtect(self.address, 4096, 0x20, C.byref(C.c_uint32()))  # execute-read
        self.slot = P(self.address + 3)
        self.user_data = C.addressof(self.slot)

    def capture(self, decode) -> dict[str, TensorInfo]:
        found = {}

        def visit(t, ask, _):
            for ref in t.contents.src:
                while ref:
                    s = ref.contents
                    name = s.name.decode(errors="replace")
                    if s.op == 0 and name.startswith(("blk.", "output", "cache_")):
                        found[name] = TensorInfo(s.data, s.type, tuple(s.ne), tuple(s.nb))
                    ref = s.view_src
            return False

        callback = EvalCallback(visit)
        self.slot.value = C.cast(callback, P).value
        try:
            decode()
        finally:
            self.slot.value = self.address + 3
        return found


# ---------------------------------------------------------------- engine


@dataclass
class Sampling:
    top_k: int = 64
    top_p: float = 0.95
    temperature: float = 1.0


@dataclass
class Branch:
    """One of the sequences sampled in parallel after the shared prefix."""

    seq: int
    pending: list[int]  # tokens to decode next; sampling continues after the last one
    pos: int  # position of pending[0]
    limit: int  # most tokens to sample
    stop: Callable[[str], int | None]  # text so far -> length to cut it to, once it should stop
    ids: list[int] = field(default_factory=list)  # sampled tokens, with the end token if any
    ends: list[int] = field(default_factory=list)  # len(text) after each of ids
    text: str = ""
    finish: str = ""  # "end", "stop" or "length"

    def __post_init__(self):
        self.first = self.pos + len(self.pending)  # position of ids[0]
        self.sampled = 0
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, adapter: Path, choices: int, sampling: Sampling, cells=CELLS, kv_type=GGML_F16):
        self.log_tail = []
        self._log = LogCallback(self._on_log)
        self.lib = lib = load_library(self._log)
        lib.llama_backend_init()

        mp = lib.llama_model_default_params()
        mp.n_gpu_layers = 999
        self.gguf = fetch_model()
        self.model = self._check(lib.llama_model_load_from_file(self.gguf.encode(), mp))
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.lora = self._check(lib.llama_adapter_lora_init(self.model, str(adapter).encode()))

        self.hook = EvalHook()
        cp = lib.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch = cells, BATCH, BATCH
        cp.n_seq_max = choices + 1  # sequence 0 is the trunk
        cp.n_threads = cp.n_threads_batch = 1
        cp.n_outputs_max, cp.n_outputs_max_per_seq = choices + 1, 1
        cp.flash_attn_type = 1
        cp.kv_unified = True
        cp.type_k = cp.type_v = kv_type
        cp.cb_eval, cp.cb_eval_user_data = self.hook.address, self.hook.user_data
        self.ctx = self._check(lib.llama_init_from_model(self.model, cp))
        self.mem = lib.llama_get_memory(self.ctx)
        self.set_lora(True)

        self.cells, self.choices = cells, choices
        self.batch = lib.llama_batch_init(BATCH, 0, 1)
        self.trunk: list[int] = []  # tokens whose KV is in cells 0..len-1 of sequence 0
        self.tensors = self.hook.capture(lambda: self.decode([0, 0], [0, 1], [0, 0], [1]))
        self.reset()
        if sampling:
            self.set_sampling(sampling)

    def _on_log(self, level, text, _):
        self.log_tail = (self.log_tail + [text.decode(errors="replace")])[-40:]

    def _check(self, handle):
        if not handle:
            raise RuntimeError("llama.cpp failed:\n" + "".join(self.log_tail))
        return handle

    def set_sampling(self, s: Sampling):
        lib = self.lib
        for seq in range(1, self.choices + 1):
            chain = lib.llama_sampler_chain_init(SamplerChainParams(True))
            if s.temperature <= 0:
                stages = [lib.llama_sampler_init_greedy()]
            else:
                # Temperature does not change which tokens are in the top k, so top-k can go
                # first: the later stages then see k candidates, not the whole vocabulary.
                stages = [lib.llama_sampler_init_top_k(s.top_k)] if s.top_k > 0 else []
                stages.append(lib.llama_sampler_init_temp(s.temperature))
                if s.top_p < 1:
                    stages.append(lib.llama_sampler_init_top_p(s.top_p, 1))
                stages.append(lib.llama_sampler_init_dist(random.getrandbits(32)))
            for stage in stages:
                lib.llama_sampler_chain_add(chain, stage)
            if not lib.llama_set_sampler(self.ctx, seq, chain):
                raise RuntimeError("llama.cpp could not place the sampler on the GPU")

    def set_lora(self, enabled: bool):
        self.lib.llama_set_adapters_lora(self.ctx, (P * 1)(self.lora), int(enabled), (F32 * 1)(1.0))

    def close(self):
        self.lib.llama_free(self.ctx)
        self.lib.llama_model_free(self.model)

    # -- tokens

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8", "replace")
        buf = (I32 * (len(raw) + 1))()
        n = self.lib.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, False)
        if n < 0:
            raise RuntimeError("tokenization failed")
        return buf[:n]

    def piece(self, token: int) -> bytes:
        buf = C.create_string_buffer(256)
        n = self.lib.llama_token_to_piece(self.vocab, token, buf, 256, 0, False)
        return buf.raw[: max(n, 0)]

    def is_end(self, token: int) -> bool:
        return self.lib.llama_vocab_is_eog(self.vocab, token)

    # -- decoding

    def decode(self, tokens, positions, seqs, outputs):
        """Decode up to BATCH tokens; `outputs` are the indices to compute logits or samples for."""
        b, n = self.batch, len(tokens)
        b.n_tokens = n
        C.memset(b.logits, 0, n)
        for i in range(n):
            b.token[i], b.pos[i], b.n_seq_id[i], b.seq_id[i][0] = tokens[i], positions[i], 1, seqs[i]
        for i in outputs:
            b.logits[i] = 1
        status = self.lib.llama_decode(self.ctx, b)
        if status:
            raise RuntimeError(f"llama_decode returned {status}:\n" + "".join(self.log_tail[-5:]))

    def synchronize(self):
        self.lib.llama_synchronize(self.ctx)

    def reset(self):
        """Forget the cache, as is necessary whenever the weights change."""
        self.lib.llama_memory_clear(self.mem, False)
        self.trunk = []

    def prefill(self, tokens: list[int], cancelled=lambda: False) -> bool:
        """Make the trunk hold exactly `tokens`, reusing the common prefix. False if cancelled."""
        for seq in range(1, self.choices + 1):
            self.lib.llama_memory_seq_rm(self.mem, seq, -1, -1)
        keep = 0
        for a, b in zip(self.trunk, tokens):
            if a != b:
                break
            keep += 1
        if keep < len(self.trunk):
            self.lib.llama_memory_seq_rm(self.mem, 0, keep, -1)
            del self.trunk[keep:]
        while len(self.trunk) < len(tokens):
            if cancelled():
                return False
            start = len(self.trunk)
            part = tokens[start : start + BATCH]
            self.decode(part, range(start, start + len(part)), [0] * len(part), [])
            self.synchronize()
            self.trunk += part
        return True

    def fork(self, last_token: int, limit: int, stop) -> list[Branch]:
        """Start the replies. The trunk lacks the prompt's last token: each reply decodes it
        itself, because that is the token its first sample comes from."""
        branches = []
        for seq in range(1, self.choices + 1):
            self.lib.llama_memory_seq_cp(self.mem, 0, seq, -1, -1)
            branches.append(Branch(seq, [last_token], len(self.trunk), limit, stop))
        return branches

    def extend(self, old: Branch, suffix: list[int], limit: int, stop) -> Branch:
        """Append `suffix` to a finished branch and sample on from there."""
        kept = [t for t in old.ids if not self.is_end(t)]
        cached = min(len(kept), old.sampled - 1)  # the last sample was never decoded
        self.lib.llama_memory_seq_rm(self.mem, old.seq, old.first + cached, -1)
        return Branch(old.seq, kept[cached:] + suffix, old.first + cached, limit, stop)

    def run(self, branches: list[Branch], on_step=lambda: None, cancelled=lambda: False):
        """Sample all branches in parallel until each has finished."""
        while active := [b for b in branches if not b.finish]:
            if cancelled():
                raise Cancelled
            rows = []
            for b in active:
                rows += [(t, b.pos + i, b.seq, None) for i, t in enumerate(b.pending[:-1])]
                rows.append((b.pending[-1], b.pos + len(b.pending) - 1, b.seq, b))
            for start in range(0, len(rows), BATCH):
                part = rows[start : start + BATCH]
                tokens, positions, seqs, owners = zip(*part)
                outputs = [i for i, b in enumerate(owners) if b]
                self.decode(tokens, positions, seqs, outputs)
                for i in outputs:
                    self._accept(owners[i], self.lib.llama_get_sampled_token_ith(self.ctx, i))
            on_step()

    def _accept(self, b: Branch, token: int):
        if token < 0:
            raise RuntimeError("llama.cpp returned no sample")
        b.pos += len(b.pending)
        b.pending = [token]
        b.ids.append(token)
        b.sampled += 1
        if self.is_end(token):
            b.finish = "end"
        else:
            b.text += b.utf8.decode(self.piece(token))
        b.ends.append(len(b.text))
        if b.finish:
            return
        cut = b.stop(b.text)
        if cut is not None:
            b.finish = "stop"
            b.text = b.text[:cut]
            while b.ids and b.ends[-1] > cut:
                b.ids.pop()
                b.ends.pop()
        elif b.sampled >= b.limit:
            b.finish = "length"
