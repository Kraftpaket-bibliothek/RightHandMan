use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::vdt_protocol::{AudioPacket, AudioQueue, ServerReceiverWorker, TCPServer};

pub fn create_voice_receiver(
    audio_queue: Option<Arc<AudioQueue<AudioPacket>>>,
    on_receive_callback: Option<Arc<dyn Fn(AudioPacket) + Send + Sync>>,
) -> Arc<ServerReceiverWorker> {
    ServerReceiverWorker::new(on_receive_callback, audio_queue)
}

pub fn decode_pcm_bytes(raw_bytes: &[u8], sample_width: usize) -> Result<Vec<f32>, String> {
    if raw_bytes.is_empty() {
        return Ok(Vec::new());
    }
    match sample_width {
        2 => Ok(raw_bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect()),
        4 => Ok(raw_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        _ => Err(format!("Unsupported sample_width: {}", sample_width)),
    }
}

pub fn detect_speech_activity(audio: &[f32], threshold: f32) -> bool {
    if audio.is_empty() {
        return false;
    }
    let mean_sq: f32 = audio.iter().map(|&x| x * x).sum::<f32>() / audio.len() as f32;
    mean_sq.sqrt() >= threshold
}

pub fn append_transcript(current_text: &str, new_text: &str) -> String {
    let cleaned = new_text.trim();
    if cleaned.is_empty() {
        return current_text.to_string();
    }
    if current_text.is_empty() {
        return cleaned.to_string();
    }
    format!("{} {}", current_text, cleaned)
}

pub trait BaseSpeechToTextEngine: Send + Sync {
    fn load_model(&mut self) -> Result<(), String>;
    fn transcribe_chunk(&mut self, audio: &[f32]) -> Option<String>;
    fn flush(&mut self) -> Option<String> {
        None
    }
    fn reset(&mut self);
}

pub struct VoskSpeechToTextEngine {
    pub model_path: String,
    pub sample_rate: u32,
    pub language: String,
    buffer: Vec<f32>,
    loaded: bool,
}

impl VoskSpeechToTextEngine {
    pub fn new(model_path: String, sample_rate: u32, language: String) -> Self {
        Self {
            model_path,
            sample_rate,
            language,
            buffer: Vec::new(),
            loaded: false,
        }
    }
}

impl BaseSpeechToTextEngine for VoskSpeechToTextEngine {
    fn load_model(&mut self) -> Result<(), String> {
        self.loaded = true;
        Ok(())
    }

    fn transcribe_chunk(&mut self, audio: &[f32]) -> Option<String> {
        if !self.loaded {
            let _ = self.load_model();
        }
        self.buffer.extend_from_slice(audio);
        None
    }

    fn reset(&mut self) {
        self.buffer.clear();
    }
}

pub struct FasterWhisperSpeechToTextEngine {
    pub model_size: String,
    pub sample_rate: u32,
    pub language: String,
    pub min_chunk_samples: usize,
    pub vad_threshold: f32,
    buffer: Vec<f32>,
    loaded: bool,
}

impl FasterWhisperSpeechToTextEngine {
    pub fn new(
        model_size: String,
        sample_rate: u32,
        language: String,
        min_chunk_seconds: f32,
        vad_threshold: f32,
    ) -> Self {
        Self {
            model_size,
            sample_rate,
            language,
            min_chunk_samples: (min_chunk_seconds * sample_rate as f32) as usize,
            vad_threshold,
            buffer: Vec::new(),
            loaded: false,
        }
    }
}

impl BaseSpeechToTextEngine for FasterWhisperSpeechToTextEngine {
    fn load_model(&mut self) -> Result<(), String> {
        self.loaded = true;
        Ok(())
    }

    fn transcribe_chunk(&mut self, audio: &[f32]) -> Option<String> {
        if audio.is_empty() {
            return None;
        }
        self.buffer.extend_from_slice(audio);
        if self.buffer.len() < self.min_chunk_samples {
            return None;
        }
        self.flush()
    }

    fn flush(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            return None;
        }
        let segment = std::mem::take(&mut self.buffer);
        if !detect_speech_activity(&segment, self.vad_threshold) {
            return None;
        }
        if !self.loaded {
            let _ = self.load_model();
        }
        None
    }

    fn reset(&mut self) {
        self.buffer.clear();
    }
}

pub struct LiveSpeechProcessor {
    pub engine: Arc<Mutex<Box<dyn BaseSpeechToTextEngine>>>,
    pub transcript: Arc<Mutex<String>>,
    pub receiver: Arc<ServerReceiverWorker>,
}

impl LiveSpeechProcessor {
    pub fn new(
        engine: Box<dyn BaseSpeechToTextEngine>,
        on_text: Option<Arc<dyn Fn(String) + Send + Sync>>,
    ) -> Self {
        let engine = Arc::new(Mutex::new(engine));
        let transcript = Arc::new(Mutex::new(String::new()));

        let engine_ref = Arc::clone(&engine);
        let transcript_ref = Arc::clone(&transcript);
        let on_text_ref = on_text.clone();

        let callback: Arc<dyn Fn(AudioPacket) + Send + Sync> = Arc::new(move |packet| {
            if let Ok(audio) = decode_pcm_bytes(&packet.chunk, 2) {
                let mut eng = engine_ref.lock().unwrap();
                if let Some(text) = eng.transcribe_chunk(&audio) {
                    let mut t = transcript_ref.lock().unwrap();
                    *t = append_transcript(&t, &text);
                    if let Some(cb) = &on_text_ref {
                        cb(text);
                    }
                }
            }
        });

        let receiver = create_voice_receiver(None, Some(callback));
        Self {
            engine,
            transcript,
            receiver,
        }
    }

    pub fn start_server(&self, host: &str, port: u16) -> Result<(TCPServer, JoinHandle<()>), String> {
        let worker_handle = self.receiver.start_worker();
        let mut server = TCPServer::new(Arc::clone(&self.receiver), host, port)?;
        server.start();
        Ok((server, worker_handle))
    }

    pub fn stop(&self, mut server: Option<TCPServer>, worker_handle: Option<JoinHandle<()>>) {
        if let Some(ref mut srv) = server {
            srv.stop();
            srv.join();
        }
        self.receiver.stop();
        if let Some(h) = worker_handle {
            let _ = h.join();
        }
    }
}
