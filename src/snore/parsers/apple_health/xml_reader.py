"""Streaming export.xml reader for Apple Health data.

Handles zip archives (member ``apple_health_export/export.xml``) and directory
inputs.  Uses ``iterparse`` so that even 1.5 GB exports consume only a few MB
of memory.

``_DTDStripper`` pre-processes the byte stream to blank the malformed
``<!DOCTYPE ...>`` declaration shipped in iOS 16.0 exports, which would break
DTD-processing parsers.  stdlib ElementTree ignores DTDs but the stripper
provides defence-in-depth for future parser changes.
"""

from __future__ import annotations

import multiprocessing
import zipfile

from collections.abc import Callable, Generator, Iterator
from datetime import date
from multiprocessing.connection import Connection
from pathlib import Path
from typing import IO
from xml.etree.ElementTree import iterparse

from snore.parsers.apple_health.models import RawHealthRecord
from snore.parsers.apple_health.type_handlers import parse_xml_record

# 10 GiB ceiling on decompressed XML bytes: a zip file well within the 2 GiB
# compressed upload cap can expand to an arbitrarily large XML stream (zip bomb),
# monopolising the serial import worker for hours.  Raise early if exceeded.
MAX_DECOMPRESSED_BYTES = 10 * 1024**3

# How far the parsing child process may grow past its size at startup. Real
# exports stream in well under this; anything needing more fails its own import
# instead of exhausting the server's memory.
PARSE_MEMORY_LIMIT_BYTES = 512 * 1024**2
_CHILD_BATCH_SIZE = 500
_OUT_OF_MEMORY_MESSAGE = "Apple Health export needs more memory than allowed"


class _DTDStripper:
    """Blanks any ``<!DOCTYPE...>`` region in the leading bytes of a binary stream.

    Byte positions are preserved — spaces replace the DOCTYPE token verbatim —
    so downstream parsers see the same offsets they expect.
    """

    # 64 KB covers any Apple Health Export DOCTYPE (typically ~3–5 KB).
    _SCAN_SIZE = 65_536

    def __init__(self, source: IO[bytes], max_bytes: int | None = None) -> None:
        head = bytearray(source.read(self._SCAN_SIZE))
        s = head.find(b"<!DOCTYPE")
        if s != -1:
            depth, i = 0, s
            while i < len(head):
                c = head[i]
                depth += (c == ord("[")) - (c == ord("]"))
                if c == ord(">") and depth == 0:
                    head[s : i + 1] = b" " * (i - s + 1)
                    break
                i += 1
            # Bound: if DOCTYPE's closing '>' falls beyond the 64 KB scan window
            # it is left intact — harmless because stdlib ElementTree ignores DTDs,
            # but a latent trap if the parser backend ever changes.
        self._buf = bytes(head)
        self._pos = 0
        self._tail: IO[bytes] = source
        self._bytes_consumed = 0
        self._max_bytes = max_bytes

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            rem = self._buf[self._pos :]
            self._pos = len(self._buf)
            chunk = rem + self._tail.read()
        else:
            avail = self._buf[self._pos : self._pos + n]
            self._pos += len(avail)
            if len(avail) < n:
                avail += self._tail.read(n - len(avail))
            chunk = avail
        self._bytes_consumed += len(chunk)
        if self._max_bytes is not None and self._bytes_consumed > self._max_bytes:
            raise ValueError(
                f"Decompressed XML stream exceeds {self._max_bytes:,} bytes "
                "(potential zip-bomb payload; import rejected)"
            )
        return chunk


def _open_xml_stream(source: Path) -> tuple[IO[bytes], Callable[[], None]]:
    """Return ``(stream, cleanup)`` for the export.xml inside *source*.

    Accepts a zip file, a directory (export.xml directly or under
    ``apple_health_export/``), or a bare file path.  ``cleanup`` closes all
    opened handles when called.
    """
    if source.is_dir():
        for candidate in (
            source / "export.xml",
            source / "apple_health_export" / "export.xml",
        ):
            if candidate.exists():
                f = open(candidate, "rb")  # noqa: SIM115
                return f, f.close
        raise FileNotFoundError(f"No export.xml found in directory {source}")

    # Try zip first; fall back to treating the path as a raw XML file.
    try:
        zf = zipfile.ZipFile(source)
    except zipfile.BadZipFile:
        f = open(source, "rb")  # noqa: SIM115
        return f, f.close

    members = [m for m in zf.namelist() if m.endswith("export.xml")]
    if not members:
        zf.close()
        raise FileNotFoundError(f"No export.xml member found in {source}")
    # Prefer the shortest path (e.g. apple_health_export/export.xml).
    member = min(members, key=len)
    stream = zf.open(member)

    def _cleanup() -> None:
        stream.close()
        zf.close()

    return stream, _cleanup


def iter_records(
    source: Path,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int | None = None,
    skip_counter: dict[str, int] | None = None,
) -> Iterator[RawHealthRecord]:
    """Stream ``RawHealthRecord`` objects from an Apple Health export.

    Args:
        source: Path to the ``export.zip``, the ``export.xml`` file, or a
            directory containing the export.
        date_from: If set, only yield records whose ``night_date >= date_from``.
        date_to: If set, only yield records whose ``night_date <= date_to``.
        limit: Maximum number of records to yield after date filtering.
        skip_counter: Mutable dict incremented per skipped HK type identifier.
            Pass an empty ``{}`` to collect skip reasons.

    Note:
        Records in export.xml are NOT sorted chronologically; date filtering
        requires scanning the whole file.
    """
    raw_stream, cleanup = _open_xml_stream(source)
    try:
        stream = _DTDStripper(raw_stream, max_bytes=MAX_DECOMPRESSED_BYTES)
        yielded = 0
        depth = 0
        root = None
        for event, elem in iterparse(stream, events=("start", "end")):
            if event == "start":
                if root is None:
                    root = elem
                depth += 1
                continue
            depth -= 1
            record = parse_xml_record(elem) if elem.tag == "Record" else None
            if elem.tag == "Record" and record is None and skip_counter is not None:
                hk_type = elem.get("type", "")
                skip_counter[hk_type] = skip_counter.get(hk_type, 0) + 1
            # Detach each finished child of the root, Record or not, so memory
            # stays flat however many elements the export holds.
            if depth == 1 and root is not None:
                root.clear()
            if record is None:
                continue

            if date_from is not None and record.night_date < date_from:
                continue
            if date_to is not None and record.night_date > date_to:
                continue

            yield record
            yielded += 1
            if limit is not None and yielded >= limit:
                return
    finally:
        cleanup()


def _parse_in_child(
    conn: Connection,
    source: Path,
    date_from: date | None,
    date_to: date | None,
    limit: int | None,
    memory_limit: int,
) -> None:
    """Child-process body for ``iter_records_isolated``: stream records over *conn*."""
    try:
        import resource  # noqa: PLC0415  (POSIX only)

        # Measured from the current size: imported libraries reserve far more
        # address space than they use, so a fixed cap would mostly cap them.
        with open("/proc/self/statm") as statm:
            startup_bytes = int(statm.read().split()[0]) * resource.getpagesize()
        cap = startup_bytes + memory_limit
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (ImportError, ValueError, OSError):
        pass  # No /proc or address-space limit here (macOS, Windows).
    skip_counter: dict[str, int] = {}
    batch: list[RawHealthRecord] = []
    try:
        for record in iter_records(source, date_from, date_to, limit, skip_counter):
            batch.append(record)
            if len(batch) >= _CHILD_BATCH_SIZE:
                conn.send(("records", batch))
                batch = []
        conn.send(("records", batch))
        conn.send(("done", skip_counter))
    except MemoryError:
        batch.clear()  # Free memory so the error message can be sent.
        conn.send(("error", _OUT_OF_MEMORY_MESSAGE))
    except Exception as exc:
        # expat reports its own allocation failure as a ParseError.
        out_of_memory = str(exc).startswith("out of memory")
        conn.send(("error", _OUT_OF_MEMORY_MESSAGE if out_of_memory else str(exc)))
    finally:
        conn.close()


def iter_records_isolated(
    source: Path,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int | None = None,
    skip_counter: dict[str, int] | None = None,
    memory_limit: int = PARSE_MEMORY_LIMIT_BYTES,
) -> Generator[RawHealthRecord]:
    """``iter_records`` run in a separate, memory-capped process.

    Same arguments and output as ``iter_records``. If parsing fails or the
    child grows more than *memory_limit* past its startup size or dies, raises ``ValueError`` here and the
    calling process is unaffected.
    """
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_parse_in_child,
        args=(sender, source, date_from, date_to, limit, memory_limit),
        daemon=True,
    )
    proc.start()
    sender.close()
    try:
        while True:
            try:
                kind, payload = receiver.recv()
            except EOFError:
                raise ValueError(
                    "Apple Health export could not be read: the parser stopped unexpectedly"
                ) from None
            if kind == "records":
                yield from payload
            elif kind == "done":
                if skip_counter is not None:
                    skip_counter.update(payload)
                return
            else:
                raise ValueError(payload)
    finally:
        receiver.close()
        if proc.is_alive():
            proc.terminate()
        proc.join()
