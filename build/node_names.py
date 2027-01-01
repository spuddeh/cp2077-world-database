"""Adds the name of every node to a version's world-database.db: node_names, node_aliases and the views that show them.

    python build/node_names.py --game-dir "<game install>" --db out/2.51 [--threads 8]

A sector file ends with the full path of each node it places, such as $/03_night_city/.../#q104_mine2. A node's global_id is the
FNV1a64 hash of that path with the # marks removed, up to any ';'. This reads that table from every copy of every sector of the
database, with no WolvenKit code, and adds the paths inside the nodes' own data and the prefabs the streaming blocks name. It replaces
the two tables when they exist, so a second run gives the same result. It stops, and leaves the database unchanged, when a placed node has no name.
Run it after merge_editions.py. It takes about a minute.
"""
import argparse
import glob
import multiprocessing
import os
import re
import sqlite3
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
from build import SCHEMA_VERSION  # noqa: E402
from rawio import Archive, fnv, kraken, load_oodle  # noqa: E402
from stamp import git_commit  # noqa: E402
from world_check import CR2W, vlq  # noqa: E402


PATH = re.compile(rb"\$/[A-Za-z0-9_#]+/[ -~]{1,2000}")


def signed(h):
    return h - (1 << 64) if h >> 63 else h


def ref_hash(path):
    return signed(fnv(path.replace("#", "").split(";", 1)[0]))


def table(file):
    """The node paths a sector file lists, after the node handles in its root chunk's appendix."""
    data = CR2W(file).chunk(0)["$appendix"]
    size = struct.unpack_from("<I", data, 8)[0]
    at = 12 + (size if size < 0x80000000 else 0)
    handles, at = vlq(data, at)
    count, at = vlq(data, at + 4 * handles)
    paths = []
    for _ in range(count):
        length, at = vlq(data, at)
        # A negative length counts UTF-8 bytes, a positive one UTF-16 units.
        size = -length if length < 0 else 2 * length
        paths.append(bytes(data[at:at + size]).decode("utf-8" if length < 0 else "utf-16-le"))
        at += size
    return paths


def inside(file):
    """The paths a sector file's node data holds: each has its length before it, as a signed vlq or in a package as a uint16."""
    header = [struct.unpack_from("<III", file, 40 + k * 12) for k in range(10)]
    parts = [file]
    for k in range(header[5][1]):
        _flags, _index, offset, disk, size, _crc = struct.unpack_from("<IIIIII", file, header[5][0] + k * 24)
        raw = file[offset:offset + disk]
        parts.append(raw if disk == size else kraken(raw))
    for data in parts:
        for match in PATH.finditer(data):
            at, text = match.start(), match.group()
            if at < 2:
                continue
            low, high = data[at - 2], data[at - 1]
            # A two-byte vlq is 0x80 for minus, 0x40 for another byte, six bits, then seven; its second byte is never 0.
            long = low & 0xC0 == 0xC0 and 0 < high < 0x80
            length = low & 0x3F | high << 6 if long else high & 0x3F if high & 0xC0 == 0x80 else low | high << 8
            if 4 < length <= len(text):
                yield text[:length].decode("ascii")


def read(job):
    """(paths in the sectors' tables, paths in their node data, prefabs of the blocks' variants) of some files of an archive."""
    path, hashes, blocks = job
    archive = Archive(path)
    listed, held, variants = set(), set(), set()
    for h in hashes:
        file = archive.read(h)
        if h in blocks:
            variants.update(str(v["nodeRef"]) for d in CR2W(file).chunk(0)["descriptors"] for v in d.get("variants") or []
                            if str(v.get("nodeRef") or "").startswith("$/"))
            continue
        listed.update(p for p in table(file) if p)
        held.update(inside(file))
    return listed, held, variants


def aliases(path):
    """(#name, the path it names) for each # step of a path, and for a second name after ';'."""
    whole, _, second = path.partition(";")
    steps = whole.split("/")
    for i, step in enumerate(steps, 1):
        # Only a # that starts the step marks a name the game's files use on its own.
        if step.startswith("#"):
            yield step, "/".join(steps[:i])
    if second.startswith("#"):
        yield second, whole


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--db", required=True, help="the version's folder, holding its world-database.db")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    started = time.time()
    c = sqlite3.connect(os.path.join(a.db, "world-database.db"))
    wanted = {fnv(p) for (p,) in c.execute("SELECT t.text FROM sectors s JOIN strings t ON t.id = s.path_id")}
    blocks = {fnv(p) for (p,) in c.execute("SELECT path FROM files WHERE path LIKE '%.streamingblock'")}
    jobs, found = [], set()
    for folder in ("content", "ep1"):
        for path in sorted(glob.glob(os.path.join(a.game_dir, "archive", "pc", folder, "*.archive"))):
            if os.path.basename(path).startswith(("lang_", "audio_")):
                continue
            hashes = [h for h in Archive(path).entries if h in wanted or h in blocks]
            found.update(hashes)
            jobs += [(path, hashes[i:i + 200], blocks) for i in range(0, len(hashes), 200)]
    missing = (wanted | blocks) - found
    if missing or not blocks:
        raise SystemExit(f"{len(missing)} of the database's {len(blocks)} blocks and {len(wanted):,} sectors are not in {a.game_dir}: "
                         "is it the same game version?")
    paths, held, variants = set(), set(), set()
    with multiprocessing.Pool(a.threads, load_oodle, (a.game_dir,)) as pool:
        for listed, inner, sets in pool.imap_unordered(read, jobs):
            paths |= listed
            held |= inner
            variants |= sets
    variants |= {t for (t,) in c.execute(
        "SELECT text FROM strings WHERE text LIKE '$/%' AND id IN (SELECT prefab_id FROM sector_editions)")}
    print(f"{len(paths):,} paths in the sectors' tables, {len(held - paths):,} more in node data, "
          f"{len(variants - held - paths):,} more in the blocks", flush=True)
    paths |= held | variants

    names, pairs = {}, set()

    def name(path):
        """Keep one spelling per node: the one with the most # marks, then the first in order."""
        h = ref_hash(path)
        whole = path.split(";", 1)[0]
        held = names.get(h)
        if held is None or (-whole.count("#"), whole) < (-held.count("#"), held):
            names[h] = whole
        return h

    for path in paths:
        name(path)
        for alias, whole in aliases(path):
            pairs.add((alias, name(whole)))
    unnamed = [i for (i,) in c.execute("SELECT DISTINCT global_id FROM nodes WHERE global_id IS NOT NULL") if i not in names]
    if unnamed:
        raise SystemExit(f"{len(unnamed):,} placed nodes have no name, e.g. {unnamed[:3]}: nothing written")

    with open(os.path.join(HERE, "version_schema.sql"), encoding="utf-8") as f:
        schema = f.read()
    views = re.findall(r"CREATE VIEW (\w+) AS.*?;", schema, re.S)
    c.execute("BEGIN")
    for view in views:
        c.execute(f"DROP VIEW IF EXISTS {view}")
    for t in ("node_names", "node_aliases"):
        c.execute(f"DROP TABLE IF EXISTS {t}")
        c.execute(re.search(rf"CREATE TABLE {t} \(.*?\)( WITHOUT ROWID)?;", schema, re.S).group(0))
    c.executemany("INSERT INTO node_names VALUES (?, ?)", sorted(names.items()))
    c.executemany("INSERT INTO node_aliases VALUES (?, ?)", sorted(pairs))
    for sql in re.findall(r"CREATE VIEW .*?;", schema, re.S):
        c.execute(sql)
    c.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [
        ("schema_version", str(SCHEMA_VERSION)), ("node_names", str(len(names))), ("node_aliases", str(len(pairs))),
        ("node_names_build_commit", git_commit())])
    c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    c.commit()
    c.execute("ANALYZE node_names")
    c.execute("ANALYZE node_aliases")
    c.commit()
    c.close()
    print(f"{len(names):,} names and {len(pairs):,} aliases, every placed node named, {round(time.time() - started)} s")


if __name__ == "__main__":
    main()
