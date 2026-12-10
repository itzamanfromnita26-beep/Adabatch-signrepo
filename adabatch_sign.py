#!/usr/bin/env python3
"""
AdaBatch-Sign: reference implementation and evaluation script
=============================================================
Paper: "AdaBatch-Sign: An Edge-Assisted, Context-Adaptive Batch Signing
        Framework for Lightweight Post-Quantum Authentication in IoT"

This single script implements the three layers described in the paper and
regenerates every number and plot of the Results section:

  1. Batch construction layer  (Eq. 1-3, Algorithm 1)  - Merkle batch signing
  2. Context-adaptive policy   (Eq. 4-5, Algorithm 3)  - offline policy table
  3. Edge verification layer   (Algorithm 2)           - gateway + re-attestation

WHAT IS REAL AND WHAT IS MODELLED  (read this before quoting any number)
------------------------------------------------------------------------
REAL (executed here):
  * SHA-256 hashing, Merkle tree, authentication paths, path folding.
  * Ed25519 signing and verification (Python `cryptography` package).
  * Device (Alg. 1) and gateway (Alg. 2) logic, including all nine attacks
    (9 attacks x 500 trials = 4,500 attempts) and 13,500 honest batches.
  * Measured per-reading overhead with real Ed25519 signatures.

EXACT ARITHMETIC on standardized sizes (not executed):
  * Signature sizes: Ed25519 64 B, Falcon-512 666 B (padded), ML-DSA-44
    2,420 B, SLH-DSA-128s 7,856 B; 32-byte digests.

PUBLISHED CORTEX-M4 CYCLE COUNTS (pqm4, as tabulated in the MAYO poster;
NOT measured by this script): signing = 4,093 kcycles (Dilithium2, the
pre-standard name of ML-DSA-44), 39,014 kcycles (Falcon-512) and
7,495,604 kcycles (SPHINCS+-SHA256-128s-simple).

STATED ASSUMPTIONS (Table II of the paper): hash cost <= 1e4 cycles,
0.5 nJ/cycle, link energy 1.6 / 5 / 30 uJ/B (good / medium / poor),
L_max = 30 s, M_buf = 4 KiB.

Post-quantum signatures (ML-DSA, Falcon, SLH-DSA) are NOT executed by this
script. They enter only through the sizes and cycle counts above. Energy
results are model-based, not measured on hardware.

Usage:
    python adabatch_sign.py                    # everything
    python adabatch_sign.py --trials 100       # quicker attack suite
    python adabatch_sign.py --no-plots         # skip matplotlib figures
    python adabatch_sign.py --outdir results   # output folder

Requires: Python >= 3.9, `cryptography`; `matplotlib` only for the plots.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import struct
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HASH_LEN = 32                  # SHA-256 output, bytes
LEAF_PREFIX = b"\x00"          # domain separation, Eq. (1)
NODE_PREFIX = b"\x01"          # domain separation, Eq. (2)
ATTEST_PREFIX = b"\x02"        # domain separation for gateway re-attestation

# Stated assumptions (Table II)
CPU_J_PER_CYCLE = 0.5e-9       # 0.5 nJ / cycle
HASH_CYCLES = 1e4              # upper bound for one hash call
BETA = {"good": 1.6e-6, "medium": 5e-6, "poor": 30e-6}   # J per byte
L_MAX = 30.0                   # seconds
M_BUF = 4096                   # bytes (4 KiB) -> N <= 128


# ---------------------------------------------------------------------------
# Scheme parameters (sizes: standards; cycles: published pqm4 numbers)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SchemeModel:
    name: str
    tag: int                       # 1-byte scheme tag bound into the signature
    sig_bytes: int                 # S
    sign_cycles: Optional[float]   # C_sign on Cortex-M4 (None = not used in paper)
    post_quantum: bool

    @property
    def sign_energy(self) -> Optional[float]:
        """E_S in joules (CPU energy only)."""
        return None if self.sign_cycles is None else self.sign_cycles * CPU_J_PER_CYCLE


ED25519 = SchemeModel("Ed25519", 0, 64, None, False)
FALCON512 = SchemeModel("Falcon-512", 1, 666, 39_014e3, True)
MLDSA44 = SchemeModel("ML-DSA-44", 2, 2420, 4_093e3, True)
SLHDSA128S = SchemeModel("SLH-DSA-128s", 3, 7856, 7_495_604e3, True)

ALL_SCHEMES = [ED25519, FALCON512, MLDSA44, SLHDSA128S]
PQ_SCHEMES = [MLDSA44, FALCON512, SLHDSA128S]          # S_ok for long-lived data


# ---------------------------------------------------------------------------
# Hash and encoding helpers
# ---------------------------------------------------------------------------
def H(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def enc_id(dev_id: bytes) -> bytes:
    """Length-prefixed device identity (unambiguous encoding)."""
    if len(dev_id) > 0xFFFF:
        raise ValueError("device id too long")
    return struct.pack(">H", len(dev_id)) + dev_id


def leaf_hash(dev_id: bytes, c: int, i: int, m: bytes) -> bytes:
    """Eq. (1): l_i = H(0x00 || id || c || i || m_i)."""
    return H(LEAF_PREFIX, enc_id(dev_id), struct.pack(">QI", c, i), m)


def node_hash(left: bytes, right: bytes) -> bytes:
    """Eq. (2): node = H(0x01 || left || right)."""
    return H(NODE_PREFIX, left, right)


def signed_message(dev_id: bytes, c: int, n: int, tag: int, root: bytes) -> bytes:
    """Eq. (3) message: id || c || N || tag || root."""
    return enc_id(dev_id) + struct.pack(">QIB", c, n, tag) + root


def is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# Merkle tree over N = 2^k leaves
# ---------------------------------------------------------------------------
def build_tree(leaves: Sequence[bytes]) -> Tuple[bytes, List[List[bytes]]]:
    """Return (root, paths). paths[i] lists the sibling hashes from leaf to root."""
    n = len(leaves)
    if not is_pow2(n):
        raise ValueError("number of leaves must be a power of two")
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        levels.append([node_hash(prev[j], prev[j + 1]) for j in range(0, len(prev), 2)])
    root = levels[-1][0]
    paths: List[List[bytes]] = []
    for i in range(n):
        idx, path = i, []
        for lvl in levels[:-1]:
            path.append(lvl[idx ^ 1])
            idx >>= 1
        paths.append(path)
    return root, paths


def fold(leaf: bytes, i: int, path: Sequence[bytes]) -> bytes:
    """Recompute the root from a leaf, its position and its authentication path."""
    h = leaf
    for sib in path:
        h = node_hash(sib, h) if (i & 1) else node_hash(h, sib)
        i >>= 1
    return h


# ---------------------------------------------------------------------------
# Signature back-ends (the batch layer is generic over these)
# ---------------------------------------------------------------------------
class Ed25519Signer:
    """Real Ed25519 signer (executed)."""

    def __init__(self) -> None:
        self._sk = Ed25519PrivateKey.generate()
        self.model = ED25519

    def sign(self, msg: bytes) -> bytes:
        return self._sk.sign(msg)

    def verifier(self) -> "Ed25519Verifier":
        return Ed25519Verifier(self._sk.public_key())


class Ed25519Verifier:
    def __init__(self, pk: Ed25519PublicKey) -> None:
        self._pk = pk

    def verify(self, msg: bytes, sig: bytes) -> bool:
        try:
            self._pk.verify(sig, msg)
            return True
        except InvalidSignature:
            return False


# ---------------------------------------------------------------------------
# Packets, device (Algorithm 1)
# ---------------------------------------------------------------------------
@dataclass
class Packet:
    dev_id: bytes
    c: int
    i: int
    m: bytes
    path: List[bytes]
    sigma: bytes
    tag: int
    n: int

    def copy(self, **kw) -> "Packet":
        d = dict(dev_id=self.dev_id, c=self.c, i=self.i, m=self.m,
                 path=list(self.path), sigma=self.sigma, tag=self.tag, n=self.n)
        d.update(kw)
        return Packet(**d)


class Device:
    """Algorithm 1: Merkle batch signing on the device."""

    def __init__(self, dev_id: bytes, signer: Ed25519Signer, tag: Optional[int] = None):
        self.dev_id = dev_id
        self.signer = signer
        self.tag = signer.model.tag if tag is None else tag
        self.c = 0                                        # batch counter

    def sign_batch(self, readings: Sequence[bytes]) -> Tuple[bytes, List[Packet]]:
        n = len(readings)
        if not is_pow2(n):
            raise ValueError("batch size N must be a power of two")
        leaves = [leaf_hash(self.dev_id, self.c, i, m) for i, m in enumerate(readings)]
        root, paths = build_tree(leaves)
        sigma = self.signer.sign(signed_message(self.dev_id, self.c, n, self.tag, root))
        packets = [Packet(self.dev_id, self.c, i, m, paths[i], sigma, self.tag, n)
                   for i, m in enumerate(readings)]
        self.c += 1
        return sigma, packets


# ---------------------------------------------------------------------------
# Gateway (Algorithm 2) with re-attestation
# ---------------------------------------------------------------------------
@dataclass
class _DevState:
    c: int
    root: bytes
    n: int
    tag: int
    seen: Set[int] = field(default_factory=set)


class Gateway:
    """Algorithm 2: gateway verification, replay protection and re-attestation."""

    def __init__(self) -> None:
        self.verifiers: Dict[bytes, Ed25519Verifier] = {}
        self.state: Dict[bytes, _DevState] = {}
        self.queue: List[Tuple[bytes, int, int, int, bytes]] = []   # verified roots
        self.sig_verifications = 0

    def register(self, dev_id: bytes, verifier: Ed25519Verifier) -> None:
        self.verifiers[dev_id] = verifier

    def process(self, p: Packet) -> Tuple[bool, str]:
        # sanity checks (lines 1-3)
        if p.dev_id not in self.verifiers:
            return False, "unknown id"
        if not (isinstance(p.n, int) and is_pow2(p.n)):
            return False, "bad window size"
        if not (0 <= p.i < p.n):
            return False, "index out of range"
        if len(p.path) != p.n.bit_length() - 1:
            return False, "bad path length"
        if any(len(s) != HASH_LEN for s in p.path):
            return False, "bad path element"
        if not (0 <= p.c < 2 ** 64 and 0 <= p.tag < 256):
            return False, "bad counter or tag"

        # line 4: fold the path to root'
        root = fold(leaf_hash(p.dev_id, p.c, p.i, p.m), p.i, p.path)

        st = self.state.get(p.dev_id)
        if st is not None and p.c < st.c:                      # lines 5-7
            return False, "replay of an old batch"
        if st is not None and p.c == st.c:                     # lines 8-13
            if (p.n, p.tag) != (st.n, st.tag) or p.i in st.seen or root != st.root:
                return False, "mismatch with cached batch or duplicate"
            st.seen.add(p.i)
            return True, "ok (cached batch)"

        # lines 14-16: new batch -> verify the signature exactly once
        self.sig_verifications += 1
        msg = signed_message(p.dev_id, p.c, p.n, p.tag, root)
        if not self.verifiers[p.dev_id].verify(msg, p.sigma):
            return False, "signature invalid"

        # lines 17-18: cache and queue the root for re-attestation
        self.state[p.dev_id] = _DevState(p.c, root, p.n, p.tag, {p.i})
        self.queue.append((p.dev_id, p.c, p.n, p.tag, root))
        return True, "ok (new batch)"

    # ---- re-attestation of verified roots for the cloud ------------------
    @staticmethod
    def attestation_message(entries: Sequence[Tuple[bytes, int, int, int, bytes]]) -> bytes:
        body = b"".join(enc_id(d) + struct.pack(">QIB", c, n, t) + r
                        for d, c, n, t, r in entries)
        return ATTEST_PREFIX + struct.pack(">I", len(entries)) + body

    def reattest(self, gateway_signer: Ed25519Signer):
        """Sign one super-batch of verified roots; returns (entries, signature)."""
        entries, self.queue = self.queue, []
        return entries, gateway_signer.sign(self.attestation_message(entries))


def cloud_verify(entries, signature: bytes, gw_verifier: Ed25519Verifier) -> bool:
    """Cloud verifier: one signature check per super-batch."""
    return gw_verifier.verify(Gateway.attestation_message(entries), signature)


# ---------------------------------------------------------------------------
# Functional tests: Merkle layer, honest operation, nine attacks
# ---------------------------------------------------------------------------
def test_merkle() -> None:
    rng = random.Random(1)
    for k in range(0, 8):                                   # N = 1 ... 128
        n = 2 ** k
        leaves = [os.urandom(32) for _ in range(n)]
        root, paths = build_tree(leaves)
        assert all(len(p) == k for p in paths)
        assert all(fold(leaves[i], i, paths[i]) == root for i in range(n))
        if n > 1:                                           # tampering must change root
            i = rng.randrange(n)
            assert fold(os.urandom(32), i, paths[i]) != root


def measure_overhead(n: int) -> float:
    """Measured per-reading authentication bytes with REAL Ed25519 (no payload)."""
    dev = Device(b"dev-overhead", Ed25519Signer())
    sigma, pkts = dev.sign_batch([os.urandom(16) for _ in range(n)])
    return (len(sigma) + sum(len(h) for p in pkts for h in p.path)) / n


ATTACKS = [
    "modified reading",
    "reading moved to another position",
    "reading moved to another batch",
    "reading moved to another device",
    "replay of an old batch",
    "duplicate packet",
    "scheme-tag substitution",
    "window-size / path-length tampering",
    "forged signature",
]


def _attack_packets(name: str, rng: random.Random, ctx) -> Tuple[List[Packet], List[Packet]]:
    """Return (setup_packets that must be accepted, attack_packets that must be rejected)."""
    old_batches, new_pkts, dev2_id = ctx
    n = new_pkts[0].n
    i = rng.randrange(n)
    p = new_pkts[i]
    if name == "modified reading":
        m = bytearray(p.m)
        m[rng.randrange(len(m))] ^= 1 << rng.randrange(8)
        return [], [p.copy(m=bytes(m))]
    if name == "reading moved to another position":
        j = rng.choice([x for x in range(n) if x != i])
        return [], [p.copy(i=j)]
    if name == "reading moved to another batch":
        return [], [p.copy(c=p.c + 1)]
    if name == "reading moved to another device":
        return [], [p.copy(dev_id=dev2_id)]
    if name == "replay of an old batch":
        b = rng.choice(old_batches)
        return [], [rng.choice(b)]
    if name == "duplicate packet":
        return [p], [p.copy()]
    if name == "scheme-tag substitution":
        other = rng.choice([t for t in range(4) if t != p.tag])
        return [], [p.copy(tag=other)]
    if name == "window-size / path-length tampering":
        mode = rng.choice(["double N", "halve N", "truncate path"])
        if mode == "double N":
            return [], [p.copy(n=2 * n)]
        if mode == "halve N":
            return [], [p.copy(n=n // 2)]
        return [], [p.copy(path=p.path[:-1])]
    if name == "forged signature":
        return [], [p.copy(sigma=os.urandom(64))]
    raise KeyError(name)


def run_attack_suite(trials_per_attack: int, seed: int) -> Dict[str, object]:
    """9 attacks x `trials_per_attack`; every trial uses fresh keys, random N in
    {4,8,16,32,64} and three honest batches that must all be accepted."""
    rng = random.Random(seed)
    rejected = {a: 0 for a in ATTACKS}
    honest_batches = honest_accepted = 0
    for name in ATTACKS:
        for _ in range(trials_per_attack):
            n = rng.choice([4, 8, 16, 32, 64])
            signer1, signer2 = Ed25519Signer(), Ed25519Signer()
            id1, id2 = os.urandom(8), os.urandom(8)
            gw = Gateway()
            gw.register(id1, signer1.verifier())
            gw.register(id2, signer2.verifier())
            dev = Device(id1, signer1)

            old = []
            for _b in range(3):                               # honest batches c = 0,1,2
                _, pk = dev.sign_batch([os.urandom(16) for _ in range(n)])
                old.append(pk)
                order = pk[:]
                rng.shuffle(order)                            # out-of-order delivery
                honest_batches += 1
                if all(gw.process(x)[0] for x in order):
                    honest_accepted += 1
            _, new_pkts = dev.sign_batch([os.urandom(16) for _ in range(n)])   # c = 3

            setup, attack = _attack_packets(name, rng, (old, new_pkts, id2))
            for s in setup:
                assert gw.process(s)[0], "setup packet unexpectedly rejected"
            if all(not gw.process(a)[0] for a in attack):
                rejected[name] += 1
    return dict(rejected=rejected, attempts=trials_per_attack * len(ATTACKS),
                honest_batches=honest_batches, honest_accepted=honest_accepted)


def test_reattestation() -> None:
    gw_signer = Ed25519Signer()
    dev_signer = Ed25519Signer()
    gw = Gateway()
    gw.register(b"d1", dev_signer.verifier())
    dev = Device(b"d1", dev_signer)
    for _ in range(3):
        _, pk = dev.sign_batch([os.urandom(8) for _ in range(8)])
        assert all(gw.process(x)[0] for x in pk)
    entries, sig = gw.reattest(gw_signer)
    assert len(entries) == 3 and gw.sig_verifications == 3      # 1 verification per batch
    assert cloud_verify(entries, sig, gw_signer.verifier())
    assert not cloud_verify(entries[:-1], sig, gw_signer.verifier())


# ---------------------------------------------------------------------------
# Analytical model: bytes (Eq. 7), break-even (Eq. 6), cycles, energy (Eq. 4)
# ---------------------------------------------------------------------------
def overhead_bytes(S: float, n: int) -> float:
    """Eq. (7): B(S,N) = S/N + 32 log2 N  (N = 1 -> S)."""
    return S / n + HASH_LEN * math.log2(n)


def breaks_even(S: float, n: int) -> bool:
    """Eq. (6): batching reduces bytes iff S (1 - 1/N) > 32 log2 N."""
    return S * (1 - 1 / n) > HASH_LEN * math.log2(n)


def n_star(S: float) -> float:
    """Continuous minimiser of B(S,N): N* ~ S ln2 / 32."""
    return S * math.log(2) / HASH_LEN


def sign_cycles_per_reading(C: float, n: int) -> float:
    """C_sign/N + (2 - 1/N) * 1e4 cycles for N > 1; C_sign for N = 1."""
    return C if n == 1 else C / n + (2 - 1 / n) * HASH_CYCLES


def energy_per_reading(s: SchemeModel, n: int, beta: float) -> float:
    """Eq. (4); N = 1 is plain signing E_S + beta*S. Joules per reading."""
    if s.sign_energy is None:
        raise ValueError(f"{s.name}: no signing-cycle figure in the paper")
    E_S, E_H = s.sign_energy, HASH_CYCLES * CPU_J_PER_CYCLE
    if n == 1:
        return E_S + beta * s.sig_bytes
    return E_S / n + (2 - 1 / n) * E_H + beta * (s.sig_bytes / n + HASH_LEN * math.log2(n))


def latency(n: int, rate: float) -> float:
    """Worst-case wait of the first reading in a window: (N-1)/lambda seconds."""
    return (n - 1) / rate


# ---------------------------------------------------------------------------
# Algorithm 3: offline policy table
# ---------------------------------------------------------------------------
Band = Tuple[str, float]     # (link name, rate lambda in readings/s)


def build_policy_table(schemes: Sequence[SchemeModel], bands: Sequence[Band],
                       l_max: float = L_MAX, m_buf: int = M_BUF
                       ) -> Dict[Band, Tuple[SchemeModel, int]]:
    table: Dict[Band, Tuple[SchemeModel, int]] = {}
    kmax = int(math.floor(math.log2(m_buf / HASH_LEN)))
    for band in bands:
        link, rate = band
        beta = BETA[link]
        best = math.inf
        for s in schemes:
            for k in range(kmax + 1):
                n = 2 ** k
                if latency(n, rate) <= l_max:
                    e = energy_per_reading(s, n, beta)
                    if e < best:                       # strict '<', as in Alg. 3
                        best, table[band] = e, (s, n)
    return table


# ---------------------------------------------------------------------------
# 24-hour scenario
# ---------------------------------------------------------------------------
# Rates: 0.1 / 1 / 5 readings/s for 9 / 9 / 6 hourly slots (slots 1-9, 10-18, 19-24).
# Link: good 15 h, medium 6 h, poor 3 h.  The paper does not list WHICH slots are
# poor/medium; we use poor = {8, 9, 24} (as in Fig. 3b) and medium = {10..15}.
# Any 6 of the nine rate-1 slots as 'medium' give identical totals.
SLOT_RATE = [0.1] * 9 + [1.0] * 9 + [5.0] * 6
SLOT_LINK = (["good"] * 7 + ["poor"] * 2 + ["medium"] * 6 + ["good"] * 3
             + ["good"] * 5 + ["poor"])
assert len(SLOT_RATE) == len(SLOT_LINK) == 24
READINGS_PER_SLOT = [r * 3600 for r in SLOT_RATE]


def adaptive_day(schemes=PQ_SCHEMES):
    bands = sorted(set(zip(SLOT_LINK, SLOT_RATE)))
    table = build_policy_table(schemes, bands)
    total, plan = 0.0, []
    for k in range(24):
        s, n = table[(SLOT_LINK[k], SLOT_RATE[k])]
        total += READINGS_PER_SLOT[k] * energy_per_reading(s, n, BETA[SLOT_LINK[k]])
        plan.append((s, n))
    return total, plan


def fixed_day(s: SchemeModel, n: int) -> Tuple[float, int]:
    total = sum(READINGS_PER_SLOT[k] * energy_per_reading(s, n, BETA[SLOT_LINK[k]])
                for k in range(24))
    viol = sum(1 for k in range(24) if latency(n, SLOT_RATE[k]) > L_MAX)
    return total, viol


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
_fail = 0


def check(label: str, got: float, paper: float, tol: float) -> None:
    """Compare a recomputed value with the value printed in the paper."""
    global _fail
    ok = abs(got - paper) <= tol
    _fail += 0 if ok else 1
    print(f"   [{'OK ' if ok else 'DIFF'}] {label}: computed {got:.4g}  | paper {paper:g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--trials", type=int, default=500, help="trials per attack (paper: 500)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="adabatch_out")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---- 1. functional correctness (real SHA-256 + real Ed25519) ---------
    print("=" * 74)
    print("1. FUNCTIONAL TESTS  (real SHA-256 and Ed25519; PQ schemes not executed)")
    print("=" * 74)
    test_merkle()
    print("   Merkle tree / path folding for N = 1..128 .............. passed")
    test_reattestation()
    print("   Gateway re-attestation, 1 signature check per batch .... passed")
    res = run_attack_suite(args.trials, args.seed)
    print(f"   Attack suite ({len(ATTACKS)} attacks x {args.trials} trials, random N in "
          f"{{4,8,16,32,64}}, fresh keys):")
    for a in ATTACKS:
        print(f"      {a:<40s} rejected {res['rejected'][a]:>4d} / {args.trials}")
    tot_rej = sum(res["rejected"].values())
    print(f"   Attacks rejected: {tot_rej} / {res['attempts']}")
    print(f"   Honest batches accepted: {res['honest_accepted']} / {res['honest_batches']}")
    all_ok = tot_rej == res["attempts"] and res["honest_accepted"] == res["honest_batches"]
    print("   ->", "ALL ATTACKS REJECTED, ALL HONEST BATCHES ACCEPTED" if all_ok
          else "FAILURE: see counts above")

    print("\n   Measured overhead with real Ed25519 (bytes per reading, no payload):")
    for n, paper in [(2, 64), (8, 104), (16, 132), (64, 193)]:
        meas = measure_overhead(n)
        check(f"N={n}: measured == Eq.(7)", meas, overhead_bytes(64, n), 1e-9)
        check(f"N={n}: measured vs paper", meas, paper, 0.5)

    # ---- 2. bandwidth, break-even, signing work (Table III) --------------
    print("\n" + "=" * 74)
    print("2. BANDWIDTH AND SIGNING WORK  (Eq. 6-7, Table III)   N=1: existing | N>1: AdaBatch-Sign")
    print("=" * 74)
    print(f"{'Scheme':<14}{'N=1':>8}{'N=8':>8}{'N=16':>8}{'N=64':>8}{'chg@64':>9}"
          f"{'kc N=1':>11}{'kc N=64':>12}{'speedup':>9}")
    for s in ALL_SCHEMES:
        B = [overhead_bytes(s.sig_bytes, n) for n in (1, 8, 16, 64)]
        chg = (B[3] / B[0] - 1) * 100
        if s.sign_cycles:
            c1 = s.sign_cycles / 1e3
            c64 = sign_cycles_per_reading(s.sign_cycles, 64) / 1e3
            tail = f"{c1:>11,.0f}{c64:>12,.1f}{c1 / c64:>8.1f}x"
        else:
            tail = f"{'--':>11}{'--':>12}{'--':>9}"
        print(f"{s.name:<14}{B[0]:>8.0f}{B[1]:>8.0f}{B[2]:>8.0f}{B[3]:>8.0f}{chg:>+8.1f}%{tail}")

    print("\n   Break-even (Eq. 6):")
    for n, paper in [(8, 110), (16, 137)]:
        thr = HASH_LEN * math.log2(n) / (1 - 1 / n)
        check(f"N={n}: S must exceed (bytes)", thr, paper, 0.7)
    print(f"   Ed25519 (S=64 B) breaks even at N>=4? "
          f"{[breaks_even(64, n) for n in (2, 4, 8, 16)]}  (must be all False for N>=4)")
    for s, paper in [(FALCON512, 14), (MLDSA44, 52), (SLHDSA128S, 170)]:
        check(f"N* for {s.name}", n_star(s.sig_bytes), paper, 0.5)
    print("\n   Fig. 2(a) values (bytes/reading), N = 1,2,4,...,128:")
    for s in ALL_SCHEMES:
        print(f"      {s.name:<13}", [round(overhead_bytes(s.sig_bytes, 2 ** k), 1) for k in range(8)])
    check("ML-DSA-44 at N=128", overhead_bytes(2420, 128), 242.9, 0.1)
    check("SLH-DSA-128s at N=128", overhead_bytes(7856, 128), 285.4, 0.1)

    # ---- 3. energy (Eq. 4) -----------------------------------------------
    print("\n" + "=" * 74)
    print("3. MODELLED ENERGY PER READING, good link  (Eq. 4)   N=1: existing | N>1: AdaBatch-Sign")
    print("=" * 74)
    e = {s.name: [energy_per_reading(s, 2 ** k, BETA["good"]) for k in range(8)] for s in PQ_SCHEMES}
    for s in PQ_SCHEMES:
        print(f"   {s.name:<13} mJ:", [round(x * 1e3, 4) for x in e[s.name]])
    check("ML-DSA-44 N=1 (mJ)", e["ML-DSA-44"][0] * 1e3, 5.918, 0.001)
    check("ML-DSA-44 N=64 (mJ)", e["ML-DSA-44"][6] * 1e3, 0.4096, 0.0001)
    check("ML-DSA-44 saving at N=64 (%)", (1 - e["ML-DSA-44"][6] / e["ML-DSA-44"][0]) * 100, 93.1, 0.05)
    check("Falcon-512 N=1 (mJ)", e["Falcon-512"][0] * 1e3, 20.57, 0.01)
    check("Falcon-512 N=64 (mJ)", e["Falcon-512"][6] * 1e3, 0.6386, 0.0001)
    check("SLH-DSA-128s N=1 (J)", e["SLH-DSA-128s"][0], 3.76, 0.005)
    check("SLH-DSA-128s N=64 (mJ)", e["SLH-DSA-128s"][6] * 1e3, 59.07, 0.01)
    # Falcon vs ML-DSA cross-over in beta (independent of N)
    cross = (FALCON512.sign_energy - MLDSA44.sign_energy) / (MLDSA44.sig_bytes - FALCON512.sig_bytes)
    check("Falcon/ML-DSA cross-over (uJ/B)", cross * 1e6, 9.95, 0.01)

    # ---- 4. adaptive policy and 24-hour scenario -------------------------
    print("\n" + "=" * 74)
    print("4. ADAPTIVE POLICY (Alg. 3) AND 24-HOUR SCENARIO")
    print("=" * 74)
    bands = sorted(set(zip(SLOT_LINK, SLOT_RATE)))
    table = build_policy_table(PQ_SCHEMES, bands)
    print("   Policy table T[(link, rate)] -> (scheme, N):")
    for b in bands:
        print(f"      {b[0]:<7} lambda={b[1]:<4g} -> {table[b][0].name}, N={table[b][1]}")
    ada, plan = adaptive_day(PQ_SCHEMES)
    check("readings per day", sum(READINGS_PER_SLOT), 143640, 0.5)
    check("adaptive energy (J/day)", ada, 197.6, 0.05)
    base1, _ = fixed_day(MLDSA44, 1)
    check("ML-DSA-44 N=1 (J/day)", base1, 2314.4, 0.05)
    check("adaptive saving vs ML-DSA N=1 (%)", (1 - ada / base1) * 100, 91.5, 0.05)
    fal1, _ = fixed_day(FALCON512, 1)
    check("Falcon-512 N=1 (J/day)", fal1, 3358.0, 0.5)
    # largest fixed window meeting L_max in every slot
    feas = [2 ** k for k in range(8) if all(latency(2 ** k, r) <= L_MAX for r in SLOT_RATE)]
    nfix = max(feas)
    e4, v4 = fixed_day(MLDSA44, nfix)
    check("largest always-feasible fixed N", nfix, 4, 0)
    check(f"ML-DSA-44 N={nfix} (J/day)", e4, 633.3, 0.05)
    check("adaptive saving vs that window (%)", (1 - ada / e4) * 100, 68.8, 0.05)
    e16, v16 = fixed_day(MLDSA44, 16)
    e64, v64 = fixed_day(MLDSA44, 64)
    check("ML-DSA-44 N=16 (J/day)", e16, 252.9, 0.05)
    check("  violating slots, N=16", v16, 9, 0)
    check("ML-DSA-44 N=64 (J/day)", e64, 197.9, 0.05)
    check("  violating slots, N=64", v64, 18, 0)
    poor_slots = [k + 1 for k in range(24) if plan[k][0] is FALCON512]
    print(f"   Slots where the policy switches to Falcon-512: {poor_slots}  (paper: 8, 9, 24)")

    # ---- 4b. summary of the PROPOSED method versus existing schemes ------
    print("\n" + "=" * 74)
    print("SUMMARY: PROPOSED AdaBatch-Sign (N=64, good link) vs EXISTING scheme (N=1)")
    print("=" * 74)
    print(f"{'Scheme':<14}{'Bytes/reading':>22}{'Signing kcycles':>26}{'Energy mJ/reading':>26}")
    print(f"{'':<14}{'existing -> AdaBatch':>22}{'existing -> AdaBatch':>26}{'existing -> AdaBatch':>26}")
    for s_ in PQ_SCHEMES:
        b1, b64 = overhead_bytes(s_.sig_bytes, 1), overhead_bytes(s_.sig_bytes, 64)
        c1, c64 = s_.sign_cycles / 1e3, sign_cycles_per_reading(s_.sign_cycles, 64) / 1e3
        e1 = energy_per_reading(s_, 1, BETA["good"]) * 1e3
        e64 = energy_per_reading(s_, 64, BETA["good"]) * 1e3
        print(f"{s_.name:<14}{b1:>10.0f} -> {b64:<8.0f}{c1:>12,.0f} -> {c64:<10,.1f}{e1:>12.3f} -> {e64:<10.3f}")
    print(f"\n   24-hour scenario: AdaBatch-Sign (adaptive) = {ada:.1f} J/day")
    print(f"      existing ML-DSA-44 without batching   = {base1:.1f} J/day  -> {100*(1-ada/base1):.1f}% less")
    print(f"      best fixed window meeting L_max (N={nfix}) = {e4:.1f} J/day  -> {100*(1-ada/e4):.1f}% less")
    print(f"   Security tests of the proposed device/gateway: {tot_rej}/{res['attempts']} attacks rejected, "
          f"{res['honest_accepted']}/{res['honest_batches']} honest batches accepted")

    # ---- 5. plots ---------------------------------------------------------
    if not args.no_plots:
        try:
            make_plots(args.outdir, plan)
            print(f"\n   Figures written to {args.outdir}/ (fig2_overhead_energy.png, "
                  f"fig3_day.png)")
        except ImportError:
            print("\n   matplotlib not installed - plots skipped.")

    print("\n" + "=" * 74)
    print(f"Comparisons with the paper that differ: {_fail}")
    print("Reminder: PQ signing is not executed; cycles are published pqm4 values; "
          "energy is model-based.")
    print("=" * 74)
    return 0 if (all_ok and _fail == 0) else 1


def make_plots(outdir: str, plan) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = [2 ** k for k in range(8)]
    colors = {"Ed25519": "k", "Falcon-512": "tab:red", "ML-DSA-44": "tab:blue",
              "SLH-DSA-128s": "tab:green"}
    markers = {"Ed25519": "^", "Falcon-512": "s", "ML-DSA-44": "o", "SLH-DSA-128s": "D"}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s in ALL_SCHEMES:
        ax[0].plot(Ns, [overhead_bytes(s.sig_bytes, n) for n in Ns], marker=markers[s.name],
                   color=colors[s.name], label=s.name)
    ax[0].set(xscale="log", yscale="log", xlabel="Window size N",
              ylabel="Overhead B(S,N) (B/reading)", title="(a) Authentication bytes per reading")
    ax[0].set_xticks(Ns); ax[0].set_xticklabels(Ns); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for s in PQ_SCHEMES:
        ax[1].plot(Ns, [energy_per_reading(s, n, BETA["good"]) * 1e3 for n in Ns],
                   marker=markers[s.name], color=colors[s.name], label=s.name)
    ax[1].set(xscale="log", yscale="log", xlabel="Window size N", ylabel="Energy (mJ/reading)",
              title="(b) Modeled energy per reading, good link")
    ax[1].set_xticks(Ns); ax[1].set_xticklabels(Ns); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.suptitle("Model-based (bytes exact; energy from published cycles + stated assumptions)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_overhead_energy.png"), dpi=200)
    plt.close(fig)

    ada, _ = adaptive_day()
    strategies = [("ML-DSA N=1", *fixed_day(MLDSA44, 1)), ("Falcon N=1", *fixed_day(FALCON512, 1)),
                  ("ML-DSA N=4", *fixed_day(MLDSA44, 4)), ("ML-DSA N=16", *fixed_day(MLDSA44, 16)),
                  ("ML-DSA N=64", *fixed_day(MLDSA44, 64))]
    labels = [s[0] for s in strategies] + ["AdaBatch (proposed)"]
    vals = [s[1] for s in strategies] + [ada]
    cols = ["tab:blue" if s[2] == 0 else "tab:red" for s in strategies] + ["tab:green"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(labels, vals, color=cols)
    for y, v in enumerate(vals):
        ax[0].text(v, y, f" {v:,.1f}", va="center", fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set(xlabel="Energy per day (J)", title="(a) 24-hour energy by strategy")
    ax[0].text(0.98, 0.02, "red: violates L_max in some slots", transform=ax[0].transAxes,
               ha="right", fontsize=7, color="tab:red")
    slots = list(range(1, 25))
    cap = []
    for r in SLOT_RATE:
        cap.append(max(2 ** k for k in range(8) if latency(2 ** k, r) <= L_MAX))
    ax[1].step(slots, cap, where="mid", color="gray", ls="--", label="feasible cap")
    for k, (s, n) in enumerate(plan, start=1):
        ax[1].plot(k, n, "s" if s is FALCON512 else "o", color="tab:red" if s is FALCON512
                   else "tab:blue", label=s.name if k in (1, 8) else None)
    ax[1].set(yscale="log", xlabel="Hourly slot", ylabel="Window N",
              title="(b) Adaptive window per slot")
    ax[1].set_yticks([4, 8, 16, 32, 64, 128]); ax[1].set_yticklabels([4, 8, 16, 32, 64, 128])
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_day.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
