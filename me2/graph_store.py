"""SQLite graph + KB stores (O1/O2) and the query layer used online (S2/S3).

Two databases live on Drive under ``sqlite/``:

``graph_store.db``
    ``entities(qid PK, label, descr, aliases)``      — Wikidata5M nodes
    ``triples(head, relation, tail)``                — 20.5M structural edges
                                                      (indexes on head AND tail)
    ``title2qid(title_norm PK, qid)``                — O3 Wikipedia-title mapping
    ``enrichment(qid PK, rich_desc, g_t_json, g_v_json, unified_json)``  — O4 output

``kb_store.db``
    ``pages(url_key PK, title, qid, n_sections, n_images)``  — O2 KB pages
    ``sections(url_key, sec_id, title, text)``               — section chunks
    ``images(url_key, img_id, url, caption, sec_idx)``       — image manifest

SQLite is the graph backbone per Chapter 3 (Section 3.2.3): sub-millisecond
1-hop lookups with minimal operational overhead, versus heavier graph DBs.
"""

from __future__ import annotations

import os
import json
import sqlite3
import contextlib
from typing import Dict, List, Optional, Iterable, Tuple, Any

from me2_config import SQLITE_PAGE_SIZE, SQLITE_CACHE_KIB, SQLITE_JOURNAL_MODE

GRAPH_DB = "graph_store.db"
KB_DB = "kb_store.db"


# ---------------------------------------------------------------------------
# connection management
# ---------------------------------------------------------------------------
def connect(path: str, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection tuned for either bulk build or read-mostly serving."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(f"PRAGMA page_size={SQLITE_PAGE_SIZE}")
    if read_only:
        conn.execute("PRAGMA query_only=1")
    else:
        conn.execute(f"PRAGMA journal_mode={SQLITE_JOURNAL_MODE}")
    conn.execute(f"PRAGMA cache_size=-{SQLITE_CACHE_KIB}")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextlib.contextmanager
def db_ctx(path: str, read_only: bool = False):
    conn = connect(path, read_only=read_only)
    try:
        yield conn
        if not read_only:
            conn.commit()
    finally:
        conn.close()


def graph_db_path(paths: Dict[str, str]) -> str:
    return os.path.join(paths["sqlite"], GRAPH_DB)


def kb_db_path(paths: Dict[str, str]) -> str:
    return os.path.join(paths["sqlite"], KB_DB)


# ---------------------------------------------------------------------------
# schema (O1)
# ---------------------------------------------------------------------------
SCHEMA_GRAPH = """
CREATE TABLE IF NOT EXISTS entities (
    qid      TEXT PRIMARY KEY,
    label    TEXT,
    descr    TEXT,
    aliases  TEXT
);
CREATE TABLE IF NOT EXISTS triples (
    head     TEXT NOT NULL,
    relation TEXT NOT NULL,
    tail     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS title2qid (
    title_norm TEXT PRIMARY KEY,
    qid        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS enrichment (
    qid          TEXT PRIMARY KEY,
    rich_desc    TEXT,
    g_t_json     TEXT,
    g_v_json     TEXT,
    unified_json TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

SCHEMA_KB = """
CREATE TABLE IF NOT EXISTS pages (
    url_key    TEXT PRIMARY KEY,
    title      TEXT,
    qid        TEXT,
    n_sections INTEGER,
    n_images   INTEGER
);
CREATE INDEX IF NOT EXISTS ix_pages_qid ON pages(qid);
CREATE TABLE IF NOT EXISTS sections (
    url_key  TEXT NOT NULL,
    sec_id   INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL DEFAULT 0,
    title    TEXT,
    text     TEXT NOT NULL,
    PRIMARY KEY (url_key, sec_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS images (
    url_key  TEXT NOT NULL,
    img_id   TEXT,
    url      TEXT,
    caption  TEXT,
    sec_idx  INTEGER,
    PRIMARY KEY (url_key, img_id)
);
CREATE INDEX IF NOT EXISTS ix_sections_url ON sections(url_key);
"""


SCHEMA_GRAPH_INDEXES = """
CREATE INDEX IF NOT EXISTS ix_triples_head ON triples(head);
CREATE INDEX IF NOT EXISTS ix_triples_tail ON triples(tail);
CREATE INDEX IF NOT EXISTS ix_triples_rel  ON triples(relation);
CREATE INDEX IF NOT EXISTS ix_t2q_qid ON title2qid(qid);
"""


def init_graph_db(path: str) -> None:
    """Create tables (no indexes: bulk load first, then create_graph_indexes)."""
    with db_ctx(path) as conn:
        conn.executescript(SCHEMA_GRAPH)


def create_graph_indexes(path: str) -> None:
    """Build the serving indexes AFTER bulk load (an order of magnitude faster
    than maintaining them during a 20M-row insert)."""
    with db_ctx(path) as conn:
        conn.executescript(SCHEMA_GRAPH_INDEXES)


def init_kb_db(path: str) -> None:
    with db_ctx(path) as conn:
        conn.executescript(SCHEMA_KB)


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))


def get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def set_meta_blob(conn: sqlite3.Connection, key: str, blob: bytes) -> None:
    """Store binary/UTF-8 blobs in meta (values column is BLOB-tolerant)."""
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, blob))


def get_meta_blob(conn: sqlite3.Connection, key: str) -> Optional[bytes]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


# ---------------------------------------------------------------------------
# bulk writers (O1 loaders)
# ---------------------------------------------------------------------------
def bulk_insert(conn: sqlite3.Connection, table: str, columns: List[str],
                rows: Iterable[Tuple]) -> int:
    """Batched executemany insert; returns inserted row count."""
    sql = f"INSERT OR REPLACE INTO {table} ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})"
    total, buf = 0, []
    for row in rows:
        buf.append(row)
        if len(buf) >= 100_000:
            conn.executemany(sql, buf)
            total += len(buf)
            buf = []
    if buf:
        conn.executemany(sql, buf)
        total += len(buf)
    return total


# ---------------------------------------------------------------------------
# online queries (S2/S3)
# ---------------------------------------------------------------------------
def get_entity(conn: sqlite3.Connection, qid: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        "SELECT qid, label, descr, aliases FROM entities WHERE qid=?", (qid,)
    ).fetchone()
    if not row:
        return None
    return {"qid": row[0], "label": row[1], "descr": row[2], "aliases": row[3]}


def one_hop(conn: sqlite3.Connection, qid: str, direction: str = "both",
            limit: int = 0) -> List[Dict[str, str]]:
    """1-hop structural neighbourhood of ``qid``.

    direction: 'out' (head=qid), 'in' (tail=qid) or 'both' (union). Rows are
    returned as dicts {head, relation, tail, direction}. This is the query the
    whole architecture leans on (sub-millisecond, indexed).
    """
    if direction == "out":
        sql = "SELECT head, relation, tail, 'out' FROM triples WHERE head=?"
    elif direction == "in":
        sql = "SELECT head, relation, tail, 'in' FROM triples WHERE tail=?"
    else:
        sql = ("SELECT head, relation, tail, 'out' FROM triples WHERE head=? "
               "UNION ALL SELECT head, relation, tail, 'in' FROM triples WHERE tail=?")
    args = (qid,) if direction != "both" else (qid, qid)
    if limit:
        sql += f" LIMIT {int(limit)}"
    return [
        {"head": h, "relation": r, "tail": t, "direction": d}
        for h, r, t, d in conn.execute(sql, args)
    ]


def qid_label(conn: sqlite3.Connection, qid: str) -> str:
    """Best-effort human label for a QID (entity label > title map > QID)."""
    row = conn.execute("SELECT label FROM entities WHERE qid=?", (qid,)).fetchone()
    if row and row[0]:
        return row[0]
    row = conn.execute("SELECT title_norm FROM title2qid WHERE qid=? LIMIT 1", (qid,)).fetchone()
    if row:
        return row[0].replace("_", " ")
    return qid


def labels_for(conn: sqlite3.Connection, qids: Iterable[str]) -> Dict[str, str]:
    qids = list(set(qids))
    if not qids:
        return {}
    marks = ",".join("?" * len(qids))
    out = {}
    for qid, label in conn.execute(
        f"SELECT qid, label FROM entities WHERE qid IN ({marks})", qids
    ):
        if label:
            out[qid] = label
    missing = [q for q in qids if q not in out]
    if missing:
        for qid, title in conn.execute(
            f"SELECT qid, title_norm FROM title2qid WHERE qid IN "
            f"({','.join('?' * len(missing))})", missing
        ):
            out.setdefault(qid, title.replace("_", " "))
    for q in missing:
        out.setdefault(q, q)
    return out


def relation_labels_path(graph_db_path_str: str, max_labels: int = 4000) -> Optional[str]:
    """Materialize the relation PID->label map to a JSON file on Drive.

    Reads meta keys 'relation:<PID>' (label) and 'relationbin:<PID>' (raw
    UTF-8 blob written by the bulk loader, immune to TEXT shrinking) and
    writes {pid: human_label}. Returns the path, or None when absent.
    """
    import json as _json
    out_path = os.path.join(os.path.dirname(graph_db_path_str), "relation_labels.json")
    mapping: Dict[str, str] = {}
    with db_ctx(graph_db_path_str, read_only=True) as c:
        for k, v in c.execute("SELECT key, value FROM meta WHERE key LIKE 'relation:%'"):
            if k.startswith("relationbin:"):
                continue
            pid = k.split(":", 1)[1]
            label = v if isinstance(v, str) else (v or b"").decode("utf-8", "replace")
            if label:
                mapping[pid] = label
        if not mapping:
            for k, v in c.execute("SELECT key, value FROM meta WHERE key LIKE 'relationbin:%'"):
                pid = k.split(":", 1)[1]
                try:
                    label = (v or b"").decode("utf-8")
                except Exception:
                    continue
                if label:
                    mapping[pid] = label
    if not mapping:
        return None
    mapping = dict(sorted(mapping.items())[:max_labels])
    with open(out_path, "w", encoding="utf-8") as f:
        _json.dump(mapping, f, ensure_ascii=False, indent=1)
    return out_path


def search_title(conn: sqlite3.Connection, title: str) -> Optional[str]:
    """Map a raw title (any case/spacing) to its QID via the O3 join.

    The input is normalized with the same fixed rule used at load time.
    """
    from textutils import normalize_title
    row = conn.execute("SELECT qid FROM title2qid WHERE title_norm=?", (normalize_title(title),)).fetchone()
    return row[0] if row else None


def search_title_unique(conn: sqlite3.Connection, title: str) -> Optional[str]:
    """Deterministic title fallback for S1 (AUDIT #2): only UNIQUE matches.

    Returns the QID iff exactly one title2qid row has this normalized title
    (ambiguous names like 'Mercury' are rejected); deterministic tie-break by
    QID when duplicate (title,qid) rows occur.
    """
    from textutils import normalize_title
    tn = normalize_title(title)
    if not tn:
        return None
    rows = [r[0] for r in conn.execute(
        "SELECT qid FROM title2qid WHERE title_norm=? ORDER BY qid", (tn,)
    )]
    uniq = sorted(set(rows))
    return uniq[0] if len(uniq) == 1 else None


def all_titles(conn: sqlite3.Connection) -> Iterable[Tuple[str, str]]:
    """Stream (title_norm, qid) rows without loading 4.8M rows into memory."""
    cur = conn.execute("SELECT title_norm, qid FROM title2qid")
    while True:
        rows = cur.fetchmany(50_000)
        if not rows:
            return
        yield from rows


def put_enrichment(conn: sqlite3.Connection, qid: str, rich_desc: str,
                   g_t: Dict, g_v: Dict, unified: Dict) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO enrichment(qid, rich_desc, g_t_json, g_v_json, unified_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (qid, rich_desc, json.dumps(g_t, ensure_ascii=False),
         json.dumps(g_v, ensure_ascii=False), json.dumps(unified, ensure_ascii=False)),
    )


def get_enrichment(conn: sqlite3.Connection, qid: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        "SELECT rich_desc, g_t_json, g_v_json, unified_json FROM enrichment WHERE qid=?",
        (qid,),
    ).fetchone()
    if not row:
        return None
    return {
        "qid": qid,
        "rich_desc": row[0],
        "g_t": json.loads(row[1]) if row[1] else None,
        "g_v": json.loads(row[2]) if row[2] else None,
        "unified": json.loads(row[3]) if row[3] else None,
    }


def enriched_qids(conn: sqlite3.Connection) -> set:
    return {r[0] for r in conn.execute("SELECT qid FROM enrichment")}


# ---------------------------------------------------------------------------
# KB queries (O2 -> S2)
# ---------------------------------------------------------------------------
def pages_for_qid(kb_conn: sqlite3.Connection, qid: str) -> List[str]:
    return [r[0] for r in kb_conn.execute("SELECT url_key FROM pages WHERE qid=?", (qid,))]


def sections_for_page(kb_conn: sqlite3.Connection, url_key: str) -> List[Dict[str, Any]]:
    return [
        {"url_key": u, "sec_id": s, "chunk_id": c, "title": t, "text": x}
        for u, s, c, t, x in kb_conn.execute(
            "SELECT url_key, sec_id, chunk_id, title, text FROM sections WHERE url_key=? "
            "ORDER BY sec_id, chunk_id", (url_key,)
        )
    ]


def images_for_page(kb_conn: sqlite3.Connection, url_key: str) -> List[Dict[str, Any]]:
    return [
        {"url_key": u, "img_id": i, "url": url, "caption": cap, "sec_idx": s}
        for u, i, url, cap, s in kb_conn.execute(
            "SELECT url_key, img_id, url, caption, sec_idx FROM images WHERE url_key=?",
            (url_key,),
        )
    ]


def stats(graph_path: str, kb_path: str) -> Dict[str, int]:  # noqa: C901
    """Schema + row counts summary used by selfcheck and the README checklist."""
    out: Dict[str, int] = {}
    with db_ctx(graph_path, read_only=True) as c:
        out["entities"] = c.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        out["triples"] = c.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        out["title2qid"] = c.execute("SELECT COUNT(*) FROM title2qid").fetchone()[0]
        out["enriched"] = c.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0]
        idx = c.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        out["graph_indexes"] = len(idx)
    with db_ctx(kb_path, read_only=True) as c:
        out["kb_pages"] = c.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        out["kb_sections"] = c.execute("SELECT COUNT(*) FROM sections").fetchone()[0]
        out["kb_images"] = c.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    return out
