use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionEntry {
    pub timestamp: String,
    pub emotion: String,
    pub labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandEntry {
    pub timestamp: String,
    pub command: String,
    pub emotion_context: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Preferences {
    pub likes: Vec<String>,
    pub dislikes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UserProfile {
    pub emotion_timeline: Vec<EmotionEntry>,
    pub command_history: Vec<CommandEntry>,
    pub preferences: Preferences,
    pub frequent_commands: HashMap<String, usize>,
    pub tasks: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageIndexNode {
    pub title: String,
    pub summary: String,
    pub data: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageIndexTree {
    pub title: String,
    pub nodes: Vec<PageIndexNode>,
}

pub struct memory {
    pub storage_dir: PathBuf,
    pub profile_path: PathBuf,
    pub index_path: PathBuf,
    key_path: PathBuf,
    key: Vec<u8>,
    profile: UserProfile,
}

impl memory {
    pub fn new(storage_dir: &str, encryption_key: Option<Vec<u8>>) -> Result<Self, String> {
        let dir = PathBuf::from(storage_dir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let profile_path = dir.join("user_profile.enc");
        let index_path = dir.join("pageindex_tree.enc");
        let key_path = dir.join(".key");

        let key = match encryption_key {
            Some(k) => k,
            None => Self::load_or_create_key(&key_path)?,
        };

        let profile = if profile_path.exists() {
            Self::read_encrypted(&profile_path, &key)?
        } else {
            UserProfile::default()
        };

        let mut mem = Self {
            storage_dir: dir,
            profile_path,
            index_path,
            key_path,
            key,
            profile,
        };
        mem.sync_pageindex()?;
        Ok(mem)
    }

    fn set_owner_only_permissions(path: &Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
    }

    fn load_or_create_key(key_path: &Path) -> Result<Vec<u8>, String> {
        if key_path.exists() {
            return fs::read(key_path).map_err(|e| e.to_string());
        }
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let key = format!("rhm-key-{:x}", seed).into_bytes();
        fs::write(key_path, &key).map_err(|e| e.to_string())?;
        Self::set_owner_only_permissions(key_path);
        Ok(key)
    }

    fn xor_cipher(data: &[u8], key: &[u8]) -> Vec<u8> {
        if key.is_empty() {
            return data.to_vec();
        }
        data.iter()
            .enumerate()
            .map(|(i, b)| b ^ key[i % key.len()])
            .collect()
    }

    fn write_encrypted<T: Serialize>(path: &Path, data: &T, key: &[u8]) -> Result<(), String> {
        let json_bytes = serde_json::to_vec(data).map_err(|e| e.to_string())?;
        let encrypted = Self::xor_cipher(&json_bytes, key);
        fs::write(path, encrypted).map_err(|e| e.to_string())?;
        Self::set_owner_only_permissions(path);
        Ok(())
    }

    fn read_encrypted<T: for<'de> Deserialize<'de>>(path: &Path, key: &[u8]) -> Result<T, String> {
        let encrypted = fs::read(path).map_err(|e| e.to_string())?;
        let decrypted = Self::xor_cipher(&encrypted, key);
        serde_json::from_slice(&decrypted).map_err(|e| e.to_string())
    }

    fn sync_pageindex(&mut self) -> Result<(), String> {
        Self::write_encrypted(&self.profile_path, &self.profile, &self.key)?;

        let tree = PageIndexTree {
            title: "User Profile".to_string(),
            nodes: vec![
                PageIndexNode {
                    title: "Emotion Timeline".to_string(),
                    summary: format!("{} recorded emotion states", self.profile.emotion_timeline.len()),
                    data: serde_json::to_value(&self.profile.emotion_timeline).map_err(|e| e.to_string())?,
                },
                PageIndexNode {
                    title: "Command History".to_string(),
                    summary: format!("{} recorded commands", self.profile.command_history.len()),
                    data: serde_json::to_value(&self.profile.command_history).map_err(|e| e.to_string())?,
                },
                PageIndexNode {
                    title: "Likes and Dislikes".to_string(),
                    summary: format!(
                        "{} likes, {} dislikes",
                        self.profile.preferences.likes.len(),
                        self.profile.preferences.dislikes.len()
                    ),
                    data: serde_json::to_value(&self.profile.preferences).map_err(|e| e.to_string())?,
                },
                PageIndexNode {
                    title: "Frequent Commands".to_string(),
                    summary: format!("{} unique commands tracked", self.profile.frequent_commands.len()),
                    data: serde_json::to_value(&self.profile.frequent_commands).map_err(|e| e.to_string())?,
                },
            ],
        };
        Self::write_encrypted(&self.index_path, &tree, &self.key)
    }

    fn now_iso() -> String {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("{}", secs)
    }

    pub fn record_emotion_change(
        &mut self,
        emotion: String,
        labels: Option<Vec<String>>,
        timestamp: Option<String>,
    ) -> Result<(), String> {
        self.profile.emotion_timeline.push(EmotionEntry {
            timestamp: timestamp.unwrap_or_else(Self::now_iso),
            emotion: emotion.clone(),
            labels: labels.unwrap_or_else(|| vec![emotion]),
        });
        self.sync_pageindex()
    }

    pub fn record_command(
        &mut self,
        command: String,
        emotion_context: Option<Vec<String>>,
        timestamp: Option<String>,
    ) -> Result<(), String> {
        self.profile.command_history.push(CommandEntry {
            timestamp: timestamp.unwrap_or_else(Self::now_iso),
            command: command.clone(),
            emotion_context: emotion_context.unwrap_or_default(),
        });
        *self.profile.frequent_commands.entry(command).or_insert(0) += 1;
        self.sync_pageindex()
    }

    pub fn update_preferences(
        &mut self,
        likes: Option<Vec<String>>,
        dislikes: Option<Vec<String>>,
    ) -> Result<Preferences, String> {
        if let Some(items) = likes {
            for item in items {
                if !self.profile.preferences.likes.contains(&item) {
                    self.profile.preferences.likes.push(item);
                }
            }
        }
        if let Some(items) = dislikes {
            for item in items {
                if !self.profile.preferences.dislikes.contains(&item) {
                    self.profile.preferences.dislikes.push(item);
                }
            }
        }
        self.sync_pageindex()?;
        Ok(self.profile.preferences.clone())
    }

    pub fn get_frequent_commands(&self, top_n: usize) -> Vec<(String, usize)> {
        let mut items: Vec<(String, usize)> = self
            .profile
            .frequent_commands
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        items.truncate(top_n);
        items
    }

    pub fn get_profile_data(&self) -> UserProfile {
        self.profile.clone()
    }

    pub fn set_tasks(&mut self, tasks: Vec<Value>) -> Result<(), String> {
        self.profile.tasks = tasks;
        self.sync_pageindex()
    }

    pub fn query_profile(&self, query: &str) -> Result<Vec<PageIndexNode>, String> {
        let tree: PageIndexTree = Self::read_encrypted(&self.index_path, &self.key)?;
        let terms: Vec<String> = query
            .split_whitespace()
            .map(|t| t.to_lowercase())
            .filter(|t| !t.is_empty())
            .collect();

        let mut matches = Vec::new();
        for node in tree.nodes {
            let haystack = serde_json::to_string(&node)
                .unwrap_or_default()
                .to_lowercase();
            if terms.iter().any(|term| haystack.contains(term)) {
                matches.push(node);
            }
        }
        Ok(matches)
    }

    pub fn erase_profile(&mut self) -> Result<(), String> {
        self.profile = UserProfile::default();
        for path in [&self.profile_path, &self.index_path] {
            if path.exists() {
                fs::remove_file(path).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }
}
