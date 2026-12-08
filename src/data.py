from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import rdata


SOURCE = (
    "https://raw.githubusercontent.com/danieledurante/ESBM/"
    "7310c81774ee8428ba94a68b069f1f0e60f99b95/Application/crime_net.RData"
)
SHA256 = "a32ba7ae1d15d6073f6ed75a94137f15bed35de78b3a44c82c8a37b303016f61"
ROOT = Path(__file__).resolve().parents[1]
TRAIN, VALIDATION, TEST = 0, 1, 2


@dataclass(frozen=True)
class Network:
    adjacency: np.ndarray
    leadership: np.ndarray
    locale: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.adjacency)


@dataclass(frozen=True)
class Training:
    adjacency: np.ndarray
    dyads: tuple[np.ndarray, np.ndarray]
    outcomes: np.ndarray
    observed: np.ndarray
    role_count: np.ndarray

    @property
    def n(self) -> int:
        return len(self.adjacency)


def acquire(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=30) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != SHA256:
            raise ValueError("Upstream data checksum differs from the pinned release.")
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            handle.write(payload)
            temporary = Path(handle.name)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Checksum mismatch for {path}. Restore the pinned source file.")
    return path


def read_infinito(path: Path | None = None) -> Network:
    source = acquire(path or ROOT / "data" / "raw" / "crime_net.RData")
    release = rdata.read_rda(source)
    raw = np.asarray(release["Y"])
    leadership = np.asarray(release["Role"], dtype=str)
    locale = np.asarray(release["Locale"], dtype=str)
    if (raw.shape != (84, 84) or not np.array_equal(raw, raw.T)
            or not np.isin(raw, (0, 1)).all() or np.any(raw.diagonal())
            or raw.sum() != 1326 or not np.isin(leadership, ("boss", "aff")).all()
            or leadership.shape != (84,) or locale.shape != (84,)):
        raise ValueError("Unexpected Infinito data schema or graph totals.")
    return Network(raw.astype(np.int8), (leadership == "boss").astype(np.int8), locale)


def pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


def symmetric(values: np.ndarray, n: int, diagonal=0) -> np.ndarray:
    upper = pairs(n)
    out = np.full((n, n), diagonal, dtype=values.dtype)
    out[upper] = out[(upper[1], upper[0])] = values
    return out


def make_mask(n: int, seed: int) -> np.ndarray:
    m = n * (n - 1) // 2
    order = np.random.default_rng(seed).permutation(m)
    mask = np.full(m, TRAIN, dtype=np.int8)
    validation, test = m // 10, m // 5
    mask[order[:validation]] = VALIDATION
    mask[order[validation:validation + test]] = TEST
    return mask


def training_view(network: Network, mask: np.ndarray) -> Training:
    dyads = pairs(network.n)
    if mask.shape != dyads[0].shape or not np.isin(mask, (TRAIN, VALIDATION, TEST)).all():
        raise ValueError("Mask must identify every unordered dyad.")
    observed = mask == TRAIN
    y = np.where(observed, network.adjacency[dyads], -1).astype(np.int8)
    return Training(symmetric(y, network.n), dyads, y, observed,
                    network.leadership[dyads[0]] + network.leadership[dyads[1]])

