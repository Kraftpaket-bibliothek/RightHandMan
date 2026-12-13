from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.fernet import Fernet


class memory:
    """Stores and indexes the user's encrypted on-device profile using PageIndex."""

    def __init__(self, storage_dir: str = "./user_memory", encryption_key: Optional[bytes] = None):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.storage_dir / "user_profile.enc"
        self.index_path = self.storage_dir / "pageindex_tree.enc"
        self._key_path = self.storage_dir / ".key"
        self._fernet = Fernet(encryption_key or self._load_or_create_key())
        self._profile: Dict[str, Any] = self._load_or_init_profile()
        self._sync_pageindex()

    def _load_or_create_key(self) -> bytes:
        if self._key_path.exists():
            return self._key_path.read_bytes().strip()
        key = Fernet.generate_key()
        self._key_path.write_bytes(key)
        os.chmod(self._key_path, 0o600)
        return key

    def _write_encrypted(self, path: Path, data: Any) -> None:
        token = self._fernet.encrypt(json.dumps(data).encode("utf-8"))
        path.write_bytes(token)
        os.chmod(path, 0o600)

    def _read_encrypted(self, path: Path) -> Any:
        return json.loads(self._fernet.decrypt(path.read_bytes()).decode("utf-8"))

    def _load_or_init_profile(self) -> Dict[str, Any]:
        if self.profile_path.exists():
            return self._read_encrypted(self.profile_path)
        return {
            "emotion_timeline": [],
            "command_history": [],
            "preferences": {"likes": [], "dislikes": []},
            "frequent_commands": {},
            "tasks": [],
        }

    def _sync_pageindex(self) -> None:
        """Encrypts and persists the profile and PageIndex tree structure."""
        self._write_encrypted(self.profile_path, self._profile)

        try:
            import pageindex  # type: ignore  # noqa: F401
        except ImportError:
            pass

        tree = {
            "title": "User Profile",
            "nodes": [
                {
                    "title": "Emotion Timeline",
                    "summary": f"{len(self._profile['emotion_timeline'])} recorded emotion states",
                    "data": self._profile["emotion_timeline"],
                },
                {
                    "title": "Command History",
                    "summary": f"{len(self._profile['command_history'])} recorded commands",
                    "data": self._profile["command_history"],
                },
                {
                    "title": "Likes and Dislikes",
                    "summary": (
                        f"{len(self._profile['preferences']['likes'])} likes, "
                        f"{len(self._profile['preferences']['dislikes'])} dislikes"
                    ),
                    "data": self._profile["preferences"],
                },
                {
                    "title": "Frequent Commands",
                    "summary": f"{len(self._profile['frequent_commands'])} unique commands tracked",
                    "data": self._profile["frequent_commands"],
                },
            ],
        }
        self._write_encrypted(self.index_path, tree)

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_emotion_change(
        self,
        emotion: str,
        labels: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Records a timestamped emotion state in the user's emotion timeline."""
        self._profile["emotion_timeline"].append(
            {
                "timestamp": timestamp or self._now_iso(),
                "emotion": emotion,
                "labels": labels or [emotion],
            }
        )
        self._sync_pageindex()

    def record_command(
        self,
        command: str,
        emotion_context: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Records a command with its timestamp/emotion context and updates command frequency."""
        self._profile["command_history"].append(
            {
                "timestamp": timestamp or self._now_iso(),
                "command": command,
                "emotion_context": emotion_context or [],
            }
        )
        counts = self._profile["frequent_commands"]
        counts[command] = counts.get(command, 0) + 1
        self._sync_pageindex()

    def update_preferences(
        self,
        likes: Optional[List[str]] = None,
        dislikes: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Adds deduplicated likes and dislikes to the user's preferences."""
        prefs = self._profile["preferences"]
        if likes:
            for item in likes:
                if item not in prefs["likes"]:
                    prefs["likes"].append(item)
        if dislikes:
            for item in dislikes:
                if item not in prefs["dislikes"]:
                    prefs["dislikes"].append(item)
        self._sync_pageindex()
        return prefs

    def get_frequent_commands(self, top_n: int = 5) -> List[tuple[str, int]]:
        """Returns the top N most frequently given commands."""
        counts = self._profile["frequent_commands"]
        return sorted(counts.items(), key=lambda item: item[1], reverse=True)[:top_n]

    def get_profile_data(self) -> Dict[str, Any]:
        """Returns a copy of the decrypted profile data in-memory."""
        return dict(self._profile)

    def set_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        """Stores the user's defined tasks in the encrypted profile."""
        self._profile["tasks"] = tasks
        self._sync_pageindex()

    def query_profile(self, query: str) -> List[Dict[str, Any]]:
        """Searches the encrypted local PageIndex tree nodes for sections matching the query."""
        tree = self._read_encrypted(self.index_path)
        terms = [t.lower() for t in query.split() if t.strip()]
        matches = []
        for node in tree.get("nodes", []):
            haystack = json.dumps(node).lower()
            if any(term in haystack for term in terms):
                matches.append(node)
        return matches

    def erase_profile(self) -> None:
        """Erases all locally stored user profile and PageIndex data."""
        self._profile = {
            "emotion_timeline": [],
            "command_history": [],
            "preferences": {"likes": [], "dislikes": []},
            "frequent_commands": {},
            "tasks": [],
        }
        for path in (self.profile_path, self.index_path):
            if path.exists():
                path.unlink()
