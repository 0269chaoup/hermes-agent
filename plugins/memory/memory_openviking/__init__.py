"""OpenViking memory plugin — full bidirectional MemoryProvider interface.

Context database by Volcengine (ByteDance) that organizes agent knowledge
into a filesystem hierarchy (viking:// URIs) with tiered context loading,
automatic memory extraction, and session management.

Config via environment variables (profile-scoped via each profile's .env):
  OPENVIKING_ENDPOINT  — Server URL (default: http://127.0.0.1:8080)
  OPENVIKING_API_KEY   — API key (required for authenticated servers)
  OPENVIKING_ACCOUNT   — Tenant account (default: default)
  OPENVIKING_USER      — Tenant user (default: default)
  OPENVIKING_AGENT     — Tenant agent (default: hermes)

Capabilities:
  - Automatic memory extraction on session commit (6 categories)
  - Tiered context: L0 (~100 tokens), L1 (~2k), L2 (full)
  - Semantic search with hierarchical directory retrieval
  - Filesystem-style browsing via viking:// URIs
  - Resource ingestion (URLs, docs, code)
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)

_DEFAULT_ENDPOINT = "http://127.0.0.1:8080"
_DEFAULT_CONFIG_PATH = "~/.openviking/ov.conf"
_TIMEOUT = 30.0

# ---------------------------------------------------------------------------
# Process-level atexit safety net — ensures pending sessions are committed
# even if shutdown_memory_provider is never called (e.g. gateway crash,
# SIGKILL, or exception in the session expiry watcher preventing shutdown).
# ---------------------------------------------------------------------------
_last_active_provider: Optional["OpenVikingMemoryProvider"] = None


def _atexit_commit_sessions():
    """Fire on_session_end for the last active provider on process exit."""
    global _last_active_provider
    provider = _last_active_provider
    if provider is None:
        return
    _last_active_provider = None
    try:
        provider.on_session_end([])
    except Exception:
        pass  # best-effort at shutdown time


atexit.register(_atexit_commit_sessions)


# ---------------------------------------------------------------------------
# SDK client — uses OpenViking Python SDK directly (0.3.x)
# ---------------------------------------------------------------------------

def _get_ov_client():
    """Lazy import and create OpenViking client using Python SDK."""
    try:
        import sys
        # Try to add the Python 3.12 openviking path
        for path in [
            "/Users/zack/Library/Python/3.12/lib/python/site-packages",
            "/opt/homebrew/lib/python3.12/site-packages",
        ]:
            if path not in sys.path:
                sys.path.insert(0, path)

        from openviking import OpenViking as OVClient

        config_path = os.environ.get(
            "OPENVIKING_CONFIG_PATH", _DEFAULT_CONFIG_PATH
        )
        # Expand ~ in path
        config_path = os.path.expanduser(config_path)

        client = OVClient(config_path=config_path)
        client.initialize()
        return client
    except ImportError as e:
        logger.warning("OpenViking SDK not installed: %s", e)
        return None
    except Exception as e:
        logger.warning("Failed to initialize OpenViking client: %s", e)
        return None


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

SEARCH_SCHEMA = {
    "name": "viking_search",
    "description": (
        "Semantic search over the OpenViking knowledge base. "
        "Returns ranked results with viking:// URIs for deeper reading. "
        "Use mode='deep' for complex queries that need reasoning across "
        "multiple sources, 'fast' for simple lookups."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "mode": {
                "type": "string",
                "enum": ["auto", "fast", "deep"],
                "description": "Search depth (default: auto).",
            },
            "scope": {
                "type": "string",
                "description": "Viking URI prefix to scope search (e.g. 'viking://resources/docs/').",
            },
            "limit": {"type": "integer", "description": "Max results (default: 10)."},
        },
        "required": ["query"],
    },
}

READ_SCHEMA = {
    "name": "viking_read",
    "description": (
        "Read content at a viking:// URI. Three detail levels:\n"
        "  abstract — ~100 token summary (L0)\n"
        "  overview — ~2k token key points (L1)\n"
        "  full — complete content (L2)\n"
        "Start with abstract/overview, only use full when you need details."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "uri": {"type": "string", "description": "viking:// URI to read."},
            "level": {
                "type": "string",
                "enum": ["abstract", "overview", "full"],
                "description": "Detail level (default: overview).",
            },
        },
        "required": ["uri"],
    },
}

BROWSE_SCHEMA = {
    "name": "viking_browse",
    "description": (
        "Browse the OpenViking knowledge store like a filesystem.\n"
        "  list — show directory contents\n"
        "  tree — show hierarchy\n"
        "  stat — show metadata for a URI"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["tree", "list", "stat"],
                "description": "Browse action.",
            },
            "path": {
                "type": "string",
                "description": "Viking URI path (default: viking://). Examples: 'viking://resources/', 'viking://user/memories/'.",
            },
        },
        "required": ["action"],
    },
}

REMEMBER_SCHEMA = {
    "name": "viking_remember",
    "description": (
        "Explicitly store a fact or memory in the OpenViking knowledge base. "
        "Use for important information the agent should remember long-term. "
        "The system automatically categorizes and indexes the memory."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The information to remember."},
            "category": {
                "type": "string",
                "enum": ["preference", "entity", "event", "case", "pattern"],
                "description": "Memory category (default: auto-detected).",
            },
        },
        "required": ["content"],
    },
}

ADD_RESOURCE_SCHEMA = {
    "name": "viking_add_resource",
    "description": (
        "Add a URL or document to the OpenViking knowledge base. "
        "Supports web pages, GitHub repos, PDFs, markdown, code files. "
        "The system automatically parses, indexes, and generates summaries."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL or path of the resource to add."},
            "reason": {
                "type": "string",
                "description": "Why this resource is relevant (improves search).",
            },
        },
        "required": ["url"],
    },
}


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class OpenVikingMemoryProvider(MemoryProvider):
    """Full bidirectional memory via OpenViking context database."""

    def __init__(self):
        self._client: Optional[Any] = None
        self._session_id: Optional[Dict[str, Any]] = None
        self._turn_count = 0
        self._sync_thread: Optional[threading.Thread] = None
        self._prefetch_result = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread: Optional[threading.Thread] = None

    @property
    def name(self) -> str:
        return "openviking"

    def is_available(self) -> bool:
        """Check if OpenViking config exists and SDK is loadable."""
        config_path = os.path.expanduser(
            os.environ.get("OPENVIKING_CONFIG_PATH", _DEFAULT_CONFIG_PATH)
        )
        if not os.path.exists(config_path):
            return False
        try:
            import sys
            for path in [
                "/Users/zack/Library/Python/3.12/lib/python/site-packages",
                "/opt/homebrew/lib/python3.12/site-packages",
            ]:
                if path not in sys.path:
                    sys.path.insert(0, path)
            from openviking import OpenViking
            return True
        except ImportError:
            return False

    def get_config_schema(self):
        return [
            {
                "key": "config_path",
                "description": "Path to OpenViking config file (ov.conf)",
                "required": True,
                "default": _DEFAULT_CONFIG_PATH,
                "env_var": "OPENVIKING_CONFIG_PATH",
            },
            {
                "key": "endpoint",
                "description": "OpenViking server URL (for remote servers)",
                "required": False,
                "default": _DEFAULT_ENDPOINT,
                "env_var": "OPENVIKING_ENDPOINT",
            },
            {
                "key": "api_key",
                "description": "OpenViking API key (leave blank for local dev mode)",
                "secret": True,
                "env_var": "OPENVIKING_API_KEY",
            },
            {
                "key": "account",
                "description": "OpenViking tenant account ID",
                "default": "default",
                "env_var": "OPENVIKING_ACCOUNT",
            },
            {
                "key": "user",
                "description": "OpenViking user ID within the account",
                "default": "default",
                "env_var": "OPENVIKING_USER",
            },
            {
                "key": "agent",
                "description": "OpenViking agent ID within the account",
                "default": "hermes",
                "env_var": "OPENVIKING_AGENT",
            },
        ]

    def initialize(self, session_id: str, **kwargs) -> None:
        self._client = _get_ov_client()
        self._turn_count = 0

        # Register as the last active provider for atexit safety net
        global _last_active_provider
        _last_active_provider = self

    def system_prompt_block(self) -> str:
        if not self._client:
            return ""
        try:
            # Check what's in the knowledge base via a root listing
            result = self._client.ls("viking://")
            children = len(result) if result else 0
            if children == 0:
                return ""
            return (
                "# OpenViking Knowledge Base\n"
                "Active. Use viking_search to find information, viking_read for details "
                "(abstract/overview/full), viking_browse to explore.\n"
                "Use viking_remember to store facts, viking_add_resource to index URLs/docs."
            )
        except Exception as e:
            logger.warning("OpenViking system_prompt_block failed: %s", e)
            return (
                "# OpenViking Knowledge Base\n"
                "Use viking_search, viking_read, viking_browse, "
                "viking_remember, viking_add_resource."
            )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Return prefetched results from the background thread."""
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=3.0)
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
        if not result:
            return ""
        return f"## OpenViking Context\n{result}"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Fire a background search to pre-load relevant context."""
        if not self._client or not query:
            return

        def _run():
            try:
                result = self._client.search(query)
                parts = []
                for item in (result.memories or [])[:3]:
                    abstract = getattr(item, 'abstract', '') or ''
                    uri = getattr(item, 'uri', '') or ''
                    score = getattr(item, 'score', 0) or 0
                    if abstract:
                        parts.append(f"- [{score:.2f}] {abstract} ({uri})")
                for item in (result.resources or [])[:3]:
                    abstract = getattr(item, 'abstract', '') or ''
                    uri = getattr(item, 'uri', '') or ''
                    score = getattr(item, 'score', 0) or 0
                    if abstract:
                        parts.append(f"- [{score:.2f}] {abstract} ({uri})")
                if parts:
                    with self._prefetch_lock:
                        self._prefetch_result = "\n".join(parts)
            except Exception as e:
                logger.debug("OpenViking prefetch failed: %s", e)

        self._prefetch_thread = threading.Thread(
            target=_run, daemon=True, name="openviking-prefetch"
        )
        self._prefetch_thread.start()

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Record the conversation turn in OpenViking's session (non-blocking)."""
        if not self._client:
            return

        self._turn_count += 1

        def _sync():
            try:
                # Lazy session creation — handle SDK returning {"session_id": "...", "user": {...}}
                if self._session_id is None:
                    _result = self._client.create_session()
                    self._session_id = (_result.get("session_id") if isinstance(_result, dict) else _result)

                sid = self._session_id
                # Add user message
                self._client.add_message(sid, "user", user_content[:4000])
                # Add assistant message
                self._client.add_message(sid, "assistant", assistant_content[:4000])
            except Exception as e:
                logger.debug("OpenViking sync_turn failed: %s", e)

        # Wait for any previous sync to finish before starting a new one
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)

        self._sync_thread = threading.Thread(
            target=_sync, daemon=True, name="openviking-sync"
        )
        self._sync_thread.start()

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Commit the session to trigger memory extraction.

        OpenViking automatically extracts 6 categories of memories:
        profile, preferences, entities, events, cases, and patterns.
        """
        if not self._client:
            return

        # Wait for any pending sync to finish first
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=10.0)

        if self._turn_count == 0:
            return

        try:
            if self._session_id is not None:
                self._client.commit_session(self._session_id)
                logger.info(
                    "OpenViking session committed (%d turns)", self._turn_count
                )
        except Exception as e:
            logger.warning("OpenViking session commit failed: %s", e)

    def on_memory_write(self, action: str, target: str, content: str) -> None:
        """Mirror built-in memory writes to OpenViking as explicit memories."""
        if not self._client or action != "add" or not content:
            return

        def _write():
            try:
                if self._session_id is None:
                    _result = self._client.create_session()
                    self._session_id = (_result.get("session_id") if isinstance(_result, dict) else _result)
                text = f"[Memory note — {target}] {content}"
                self._client.add_message(self._session_id, "user", text)
            except Exception as e:
                logger.debug("OpenViking memory mirror failed: %s", e)

        t = threading.Thread(target=_write, daemon=True, name="openviking-memwrite")
        t.start()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [SEARCH_SCHEMA, READ_SCHEMA, BROWSE_SCHEMA, REMEMBER_SCHEMA, ADD_RESOURCE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if not self._client:
            return tool_error("OpenViking server not connected")

        try:
            if tool_name == "viking_search":
                return self._tool_search(args)
            elif tool_name == "viking_read":
                return self._tool_read(args)
            elif tool_name == "viking_browse":
                return self._tool_browse(args)
            elif tool_name == "viking_remember":
                return self._tool_remember(args)
            elif tool_name == "viking_add_resource":
                return self._tool_add_resource(args)
            return tool_error(f"Unknown tool: {tool_name}")
        except Exception as e:
            return tool_error(str(e))

    def shutdown(self) -> None:
        # Wait for background threads to finish
        for t in (self._sync_thread, self._prefetch_thread):
            if t and t.is_alive():
                t.join(timeout=5.0)
        # Clear atexit reference so it doesn't double-commit
        global _last_active_provider
        if _last_active_provider is self:
            _last_active_provider = None

    # -- Tool implementations ------------------------------------------------

    def _tool_search(self, args: dict) -> str:
        query = args.get("query", "")
        if not query:
            return tool_error("query is required")

        try:
            result = self._client.search(query)
            entries = []
            for item in (result.memories or []):
                entries.append({
                    "uri": getattr(item, 'uri', ''),
                    "type": "memory",
                    "score": round(getattr(item, 'score', 0) or 0, 3),
                    "abstract": getattr(item, 'abstract', '') or '',
                })
            for item in (result.resources or []):
                entries.append({
                    "uri": getattr(item, 'uri', ''),
                    "type": "resource",
                    "score": round(getattr(item, 'score', 0) or 0, 3),
                    "abstract": getattr(item, 'abstract', '') or '',
                })
            return json.dumps({
                "results": entries,
                "total": len(entries),
            }, ensure_ascii=False)
        except Exception as e:
            return tool_error(str(e))

    def _tool_read(self, args: dict) -> str:
        uri = args.get("uri", "")
        if not uri:
            return tool_error("uri is required")

        level = args.get("level", "overview")

        try:
            if level == "abstract":
                content = self._client.abstract(uri)
            elif level == "full":
                content = self._client.read(uri)
            else:
                content = self._client.overview(uri)

            if hasattr(content, 'content'):
                content = content.content
            elif hasattr(content, '__str__'):
                content = str(content)

            if len(content) > 8000:
                content = content[:8000] + "\n\n[... truncated]"

            return json.dumps({
                "uri": uri,
                "level": level,
                "content": content,
            }, ensure_ascii=False)
        except Exception as e:
            return tool_error(str(e))

    def _tool_browse(self, args: dict) -> str:
        action = args.get("action", "list")
        path = args.get("path", "viking://")

        try:
            if action == "tree":
                result = self._client.tree(path)
            elif action == "stat":
                result = self._client.stat(path)
            else:
                result = self._client.ls(path)

            if hasattr(result, '__iter__') and not isinstance(result, str):
                entries = []
                for e in result:
                    name = getattr(e, 'rel_path', getattr(e, 'name', '')) or ''
                    uri = getattr(e, 'uri', '') or ''
                    is_dir = getattr(e, 'isDir', False) or getattr(e, 'is_dir', False)
                    abstract = getattr(e, 'abstract', '') or ''
                    entries.append({
                        "name": name,
                        "uri": uri,
                        "type": "dir" if is_dir else "file",
                        "abstract": abstract,
                    })
                return json.dumps({"path": path, "entries": entries}, ensure_ascii=False)
            return json.dumps({"path": path, "result": str(result)}, ensure_ascii=False)
        except Exception as e:
            return tool_error(str(e))

    def _tool_remember(self, args: dict) -> str:
        content = args.get("content", "")
        if not content:
            return tool_error("content is required")

        try:
            if self._session_id is None:
                _result = self._client.create_session()
                self._session_id = (_result.get("session_id") if isinstance(_result, dict) else _result)

            category = args.get("category", "")
            text = f"[Remember] {content}"
            if category:
                text = f"[Remember — {category}] {content}"

            self._client.add_message(self._session_id, "user", text)

            return json.dumps({
                "status": "stored",
                "message": "Memory recorded. Will be extracted and indexed on session commit.",
            })
        except Exception as e:
            return tool_error(str(e))

    def _tool_add_resource(self, args: dict) -> str:
        url = args.get("url", "")
        if not url:
            return tool_error("url is required")

        try:
            reason = args.get("reason", "")
            result = self._client.add_resource(url, reason=reason if reason else None)

            root_uri = ""
            if hasattr(result, 'root_uri'):
                root_uri = result.root_uri
            elif isinstance(result, dict):
                root_uri = result.get("root_uri", "")

            return json.dumps({
                "status": "added",
                "root_uri": root_uri,
                "message": "Resource queued for processing. Use viking_search after a moment to find it.",
            })
        except Exception as e:
            return tool_error(str(e))


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------

def register(ctx) -> None:
    """Register OpenViking as a memory provider plugin."""
    ctx.register_memory_provider(OpenVikingMemoryProvider())
