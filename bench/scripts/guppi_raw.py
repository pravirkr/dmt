"""Reader for GUPPI RAW baseband files (8-bit complex, as recorded by GBT BL).

Not part of the dmtlib package: a reference reader for driving CohFDMT on
recorded data.

- Headers are 80-character cards up to ``END``; with ``DIRECTIO = 1`` they
  are padded to a multiple of 512 bytes. Their length varies between blocks,
  so every header is parsed.
- A block holds ``data[nchan][ntime][npol][re, im]`` (int8). ``NPOL = 4``
  means two complex polarisations.
- Time is counted in samples from ``PKTIDX = 0``: one packet holds
  ``PKTSIZE / (nchan * npol * 2)`` samples. Blocks are placed by ``PKTIDX``,
  never by their position in the file list, so the two banks of a scan
  align even when one bank has a block more.
- Coarse channel ``i`` is centred at ``OBSFREQ - OBSBW / 2 + (i + 0.5) *
  CHAN_BW``. ``CHAN_BW < 0`` means channel 0 is the top of the band. The
  sideband of the samples is not taken from the header.

    python bench/scripts/guppi_raw.py BLP03/*_0006.*.raw  # index, PKTIDX gaps
"""

from __future__ import annotations

import argparse
import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

CARD = 80
DIRECTIO_ALIGN = 512


def read_header(f: BinaryIO) -> tuple[dict[str, str], int] | None:
    """Parse one header at the file position; None at end of file.

    Returns the cards (values stripped of quotes and blanks) and the header
    length on disk, padding included. Leaves the file at the data block.
    """
    hdr: dict[str, str] = {}
    nbytes = 0
    while True:
        card = f.read(CARD)
        if len(card) < CARD:
            if nbytes == 0:
                return None
            msg = f"truncated header at byte {f.tell()}"
            raise ValueError(msg)
        nbytes += CARD
        text = card.decode("ascii", errors="replace")
        if text.startswith("END") and text[3:].strip() == "":
            break
        key, sep, val = text.partition("=")
        if sep:
            hdr[key.strip()] = val.strip().strip("'").strip()
    if int(hdr.get("DIRECTIO", "0")):
        pad = (-nbytes) % DIRECTIO_ALIGN
        f.seek(pad, 1)
        nbytes += pad
    return hdr, nbytes


@dataclass(frozen=True)
class Block:
    """One data block: where it is and what its header says."""

    path: Path
    data_offset: int
    header: dict[str, str]

    @property
    def nchan(self) -> int:
        return int(self.header["OBSNCHAN"])

    @property
    def npol(self) -> int:
        return 2 if int(self.header.get("NPOL", "4")) >= 2 else 1

    @property
    def nbits(self) -> int:
        return int(self.header["NBITS"])

    @property
    def blocsize(self) -> int:
        return int(self.header["BLOCSIZE"])

    @property
    def ntime(self) -> int:
        return self.blocsize // (self.nchan * self.npol * 2)

    @property
    def pktidx(self) -> int:
        return int(self.header["PKTIDX"])

    @property
    def samples_per_packet(self) -> int:
        return int(self.header["PKTSIZE"]) // (self.nchan * self.npol * 2)

    @property
    def first_sample(self) -> int:
        """Index of the block's first sample, counted from PKTIDX 0."""
        return self.pktidx * self.samples_per_packet

    @property
    def tbin(self) -> float:
        return float(self.header["TBIN"])

    def freqs(self) -> np.ndarray:
        """Centre frequency (MHz) of each coarse channel, in file order."""
        f0 = float(self.header["OBSFREQ"]) - float(self.header["OBSBW"]) / 2
        bw = float(self.header["CHAN_BW"])
        return f0 + (np.arange(self.nchan) + 0.5) * bw

    def data(self) -> np.ndarray:
        """Map the block as a read-only int8 array (nchan, ntime, npol, 2)."""
        return np.memmap(
            self.path,
            dtype=np.int8,
            mode="r",
            offset=self.data_offset,
            shape=(self.nchan, self.ntime, self.npol, 2),
        )


def index_file(path: str | Path) -> list[Block]:
    """Every block of one file, in file order (reads headers only)."""
    path = Path(path)
    size = path.stat().st_size
    blocks: list[Block] = []
    with path.open("rb") as f:
        while True:
            parsed = read_header(f)
            if parsed is None:
                break
            hdr, _ = parsed
            if int(hdr.get("NBITS", "8")) != 8:
                msg = f"{path}: NBITS={hdr['NBITS']}; only 8-bit data is read"
                raise ValueError(msg)
            if int(hdr.get("OVERLAP", "0")) != 0:
                msg = f"{path}: OVERLAP={hdr['OVERLAP']} is not supported"
                raise ValueError(msg)
            block = Block(path, f.tell(), hdr)
            if block.data_offset + block.blocsize > size:
                break  # a block cut short at the end of the file
            blocks.append(block)
            f.seek(block.blocsize, 1)
    return blocks


@dataclass(frozen=True)
class Gap:
    """A break in PKTIDX between consecutive blocks."""

    after: int  # index of the block before the break
    expected_pktidx: int
    found_pktidx: int


class Scan:
    """The blocks of one bank of a scan, ordered by PKTIDX."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        blocks = [b for p in sorted(map(str, paths)) for b in index_file(p)]
        if not blocks:
            msg = "no blocks found"
            raise ValueError(msg)
        blocks.sort(key=lambda b: b.pktidx)
        ref = blocks[0]
        for b in blocks:
            if (b.nchan, b.npol, b.ntime) != (ref.nchan, ref.npol, ref.ntime):
                msg = f"{b.path}: block shape differs from {ref.path}"
                raise ValueError(msg)
        self.blocks = blocks
        self._starts = [b.first_sample for b in blocks]

    @property
    def nchan(self) -> int:
        return self.blocks[0].nchan

    @property
    def npol(self) -> int:
        return self.blocks[0].npol

    @property
    def ntime(self) -> int:
        return self.blocks[0].ntime

    @property
    def tbin(self) -> float:
        return self.blocks[0].tbin

    @property
    def start(self) -> int:
        """First sample of the first block."""
        return self._starts[0]

    @property
    def stop(self) -> int:
        """One past the last sample of the last block."""
        return self._starts[-1] + self.ntime

    def freqs(self) -> np.ndarray:
        return self.blocks[0].freqs()

    def gaps(self) -> list[Gap]:
        """PKTIDX breaks: missing, repeated or overlapping blocks."""
        out = []
        for i in range(len(self.blocks) - 1):
            b = self.blocks[i]
            want = b.pktidx + self.ntime // b.samples_per_packet
            got = self.blocks[i + 1].pktidx
            if got != want:
                out.append(Gap(i, want, got))
        return out

    def ndrop(self) -> int:
        """Sum of NDROP over the blocks."""
        return sum(int(b.header.get("NDROP", "0")) for b in self.blocks)

    def read(self, chans: Sequence[int], start: int, n: int) -> np.ndarray:
        """Read samples [start, start + n) of the given channels.

        Returns int8 (len(chans), n, npol, 2). Raises if the span leaves the
        scan or crosses a gap.
        """
        return self.read_spans(chans, [start] * len(chans), n)

    def read_spans(
        self, chans: Sequence[int], starts: Sequence[int], n: int
    ) -> np.ndarray:
        """Read samples [starts[i], starts[i] + n) of channel chans[i].

        Each channel has its own start (skewed reads). Returns int8
        (len(chans), n, npol, 2).
        """
        if len(chans) != len(starts):
            msg = "chans and starts differ in length"
            raise ValueError(msg)
        out = np.empty((len(chans), n, self.npol, 2), dtype=np.int8)
        for i, (c, s) in enumerate(zip(chans, starts, strict=True)):
            self._copy(c, s, n, out[i])
        return out

    def _copy(self, chan: int, start: int, n: int, dst: np.ndarray) -> None:
        if start < self.start or start + n > self.stop:
            msg = f"span [{start}, {start + n}) outside [{self.start}, {self.stop})"
            raise ValueError(msg)
        done = 0
        while done < n:
            s = start + done
            ib = bisect.bisect_right(self._starts, s) - 1
            b0 = self._starts[ib]
            if s >= b0 + self.ntime:
                msg = f"sample {s} falls in a PKTIDX gap"
                raise ValueError(msg)
            take = min(n - done, b0 + self.ntime - s)
            data = self.blocks[ib].data()
            dst[done : done + take] = data[chan, s - b0 : s - b0 + take]
            done += take

    def iter_blocks(self) -> Iterator[tuple[Block, np.ndarray]]:
        for b in self.blocks:
            yield b, b.data()


class BankPair:
    """Two banks of one scan merged into one band, aligned on PKTIDX.

    Channels are listed bank by bank, each bank's channels in file order;
    with both banks descending (CHAN_BW < 0) and ``upper`` first, the merged
    list is in descending frequency. Only the PKTIDX range both banks cover
    is readable.
    """

    def __init__(
        self,
        upper: Scan,
        lower: Scan,
        upper_chans: Sequence[int] | None = None,
        lower_chans: Sequence[int] | None = None,
    ) -> None:
        if upper.ntime != lower.ntime or upper.npol != lower.npol:
            msg = "the banks differ in block shape"
            raise ValueError(msg)
        self.banks = (upper, lower)
        self.chans = (
            list(range(upper.nchan)) if upper_chans is None else list(upper_chans),
            list(range(lower.nchan)) if lower_chans is None else list(lower_chans),
        )
        self.start = max(upper.start, lower.start)
        self.stop = min(upper.stop, lower.stop)

    @property
    def nchan(self) -> int:
        return len(self.chans[0]) + len(self.chans[1])

    def freqs(self) -> np.ndarray:
        return np.concatenate(
            [s.freqs()[c] for s, c in zip(self.banks, self.chans, strict=True)]
        )

    def read_spans(self, starts: Sequence[int], n: int) -> np.ndarray:
        """Per merged channel i, samples [starts[i], starts[i] + n).

        Returns int8 (nchan, n, npol, 2).
        """
        if len(starts) != self.nchan:
            msg = f"need {self.nchan} starts, got {len(starts)}"
            raise ValueError(msg)
        if min(starts) < self.start or max(starts) + n > self.stop:
            msg = f"spans leave the common range [{self.start}, {self.stop})"
            raise ValueError(msg)
        n0 = len(self.chans[0])
        return np.concatenate(
            [
                self.banks[0].read_spans(self.chans[0], starts[:n0], n),
                self.banks[1].read_spans(self.chans[1], starts[n0:], n),
            ]
        )

    def read(self, start: int, n: int) -> np.ndarray:
        return self.read_spans([start] * self.nchan, n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help="the .raw files of one bank")
    args = ap.parse_args()
    scan = Scan(args.files)
    f = scan.freqs()
    print(f"blocks {len(scan.blocks)}, samples [{scan.start}, {scan.stop})")
    print(f"duration {(scan.stop - scan.start) * scan.tbin:.3f} s")
    print(f"channels {scan.nchan}: {f[0]:.6f} .. {f[-1]:.6f} MHz")
    print(f"PKTIDX gaps {len(scan.gaps())}, NDROP total {scan.ndrop()}")
    for g in scan.gaps():
        print(
            f"  after block {g.after}: want {g.expected_pktidx}, got {g.found_pktidx}"
        )


if __name__ == "__main__":
    main()
