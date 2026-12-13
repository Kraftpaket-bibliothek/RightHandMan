use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioPacket {
    pub seq_num: u32,
    pub chunk: Vec<u8>,
    pub timestamp: f64,
}

impl AudioPacket {
    pub fn new(seq_num: u32, chunk: Vec<u8>) -> Self {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        Self {
            seq_num,
            chunk,
            timestamp,
        }
    }
}

pub struct AudioQueue<T> {
    inner: Mutex<VecDeque<T>>,
    cvar: Condvar,
    maxsize: usize,
}

impl<T> AudioQueue<T> {
    pub fn new(maxsize: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(VecDeque::new()),
            cvar: Condvar::new(),
            maxsize,
        })
    }

    pub fn put(&self, item: T) {
        let mut guard = self.inner.lock().unwrap();
        while self.maxsize > 0 && guard.len() >= self.maxsize {
            guard = self.cvar.wait(guard).unwrap();
        }
        guard.push_back(item);
        self.cvar.notify_all();
    }

    pub fn get(&self, timeout: Duration) -> Option<T> {
        let mut guard = self.inner.lock().unwrap();
        if guard.is_empty() {
            let (new_guard, _) = self.cvar.wait_timeout(guard, timeout).unwrap();
            guard = new_guard;
        }
        let item = guard.pop_front();
        if item.is_some() {
            self.cvar.notify_all();
        }
        item
    }

    pub fn qsize(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    pub fn empty(&self) -> bool {
        self.inner.lock().unwrap().is_empty()
    }
}

pub trait BaseVoiceWorker {
    fn start(&mut self);
    fn stop(&self);
    fn join(&mut self);
}

pub trait BaseTransport: Send + Sync {
    fn send(&self, packet: &AudioPacket) -> Result<u32, String>;
    fn close(&self) {}
}

pub struct SenderWorker {
    audio_queue: Arc<AudioQueue<Vec<u8>>>,
    transport: Arc<dyn BaseTransport>,
    retry_limit: usize,
    retry_delay: Duration,
    running: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SenderWorker {
    pub fn new(
        transport: Arc<dyn BaseTransport>,
        audio_queue: Option<Arc<AudioQueue<Vec<u8>>>>,
        retry_limit: usize,
        retry_delay: Duration,
    ) -> Self {
        Self {
            audio_queue: audio_queue.unwrap_or_else(|| AudioQueue::new(0)),
            transport,
            retry_limit,
            retry_delay,
            running: Arc::new(AtomicBool::new(true)),
            handle: None,
        }
    }

    pub fn enqueue_chunk(&self, chunk: Vec<u8>) {
        self.audio_queue.put(chunk);
    }

    fn send_with_retry(
        transport: &Arc<dyn BaseTransport>,
        packet: &AudioPacket,
        retry_limit: usize,
        retry_delay: Duration,
    ) -> bool {
        for attempt in 1..=retry_limit {
            match transport.send(packet) {
                Ok(ack_seq) if ack_seq == packet.seq_num => return true,
                Ok(ack_seq) => {
                    eprintln!(
                        "[Sender] Attempt {}/{} failed for seq={}: Mismatched ACK {}",
                        attempt, retry_limit, packet.seq_num, ack_seq
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[Sender] Attempt {}/{} failed for seq={}: {}",
                        attempt, retry_limit, packet.seq_num, e
                    );
                }
            }
            if attempt < retry_limit {
                thread::sleep(retry_delay);
            }
        }
        eprintln!(
            "[Sender] FAILURE: Max retries reached for seq={}. Dropping packet.",
            packet.seq_num
        );
        false
    }
}

impl BaseVoiceWorker for SenderWorker {
    fn start(&mut self) {
        let queue = Arc::clone(&self.audio_queue);
        let transport = Arc::clone(&self.transport);
        let running = Arc::clone(&self.running);
        let retry_limit = self.retry_limit;
        let retry_delay = self.retry_delay;

        self.handle = Some(thread::spawn(move || {
            let mut seq_counter: u32 = 0;
            while running.load(Ordering::SeqCst) || !queue.empty() {
                if let Some(chunk) = queue.get(Duration::from_millis(500)) {
                    let packet = AudioPacket::new(seq_counter, chunk);
                    seq_counter = seq_counter.wrapping_add(1);
                    Self::send_with_retry(&transport, &packet, retry_limit, retry_delay);
                }
            }
        }));
    }

    fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }

    fn join(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct ServerReceiverWorker {
    audio_queue: Arc<AudioQueue<AudioPacket>>,
    seen_seqs: Mutex<HashSet<u32>>,
    on_receive: Option<Arc<dyn Fn(AudioPacket) + Send + Sync>>,
    running: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ServerReceiverWorker {
    pub fn new(
        on_receive: Option<Arc<dyn Fn(AudioPacket) + Send + Sync>>,
        audio_queue: Option<Arc<AudioQueue<AudioPacket>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            audio_queue: audio_queue.unwrap_or_else(|| AudioQueue::new(0)),
            seen_seqs: Mutex::new(HashSet::new()),
            on_receive,
            running: Arc::new(AtomicBool::new(true)),
            handle: None,
        })
    }

    pub fn receive_packet(&self, packet: AudioPacket) -> u32 {
        let seq = packet.seq_num;
        let mut seen = self.seen_seqs.lock().unwrap();
        if seen.insert(seq) {
            self.audio_queue.put(packet);
        }
        seq
    }

    pub fn start_worker(self: &Arc<Self>) -> JoinHandle<()> {
        let queue = Arc::clone(&self.audio_queue);
        let running = Arc::clone(&self.running);
        let on_receive = self.on_receive.clone();

        thread::spawn(move || {
            while running.load(Ordering::SeqCst) || !queue.empty() {
                if let Some(packet) = queue.get(Duration::from_millis(500)) {
                    if let Some(cb) = &on_receive {
                        cb(packet);
                    } else {
                        println!("[Server] Processed seq={}", packet.seq_num);
                    }
                }
            }
        })
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }
}

pub struct LocalTransport {
    receiver: Arc<ServerReceiverWorker>,
}

impl LocalTransport {
    pub fn new(receiver: Arc<ServerReceiverWorker>) -> Arc<Self> {
        Arc::new(Self { receiver })
    }
}

impl BaseTransport for LocalTransport {
    fn send(&self, packet: &AudioPacket) -> Result<u32, String> {
        Ok(self.receiver.receive_packet(packet.clone()))
    }
}

fn send_framed(stream: &mut TcpStream, payload: &[u8]) -> Result<(), String> {
    let len_bytes = (payload.len() as u32).to_be_bytes();
    stream.write_all(&len_bytes).map_err(|e| e.to_string())?;
    stream.write_all(payload).map_err(|e| e.to_string())?;
    Ok(())
}

fn recv_framed(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let len = u32::from_be_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).map_err(|e| e.to_string())?;
    Ok(payload)
}

pub struct TCPTransport {
    host: String,
    port: u16,
    timeout: Duration,
    stream: Mutex<Option<TcpStream>>,
}

impl TCPTransport {
    pub fn new(host: String, port: u16, timeout: Duration) -> Arc<Self> {
        Arc::new(Self {
            host,
            port,
            timeout,
            stream: Mutex::new(None),
        })
    }
}

impl BaseTransport for TCPTransport {
    fn send(&self, packet: &AudioPacket) -> Result<u32, String> {
        let mut guard = self.stream.lock().unwrap();
        if guard.is_none() {
            let addr = format!("{}:{}", self.host, self.port);
            let s = TcpStream::connect(&addr).map_err(|e| e.to_string())?;
            s.set_read_timeout(Some(self.timeout)).map_err(|e| e.to_string())?;
            s.set_write_timeout(Some(self.timeout)).map_err(|e| e.to_string())?;
            *guard = Some(s);
        }

        let stream = guard.as_mut().unwrap();
        let encoded = serde_json::to_vec(packet).map_err(|e| e.to_string())?;
        if let Err(e) = send_framed(stream, &encoded) {
            *guard = None;
            return Err(e);
        }

        let mut ack_buf = [0u8; 4];
        if let Err(e) = stream.read_exact(&mut ack_buf) {
            *guard = None;
            return Err(e.to_string());
        }
        Ok(u32::from_be_bytes(ack_buf))
    }

    fn close(&self) {
        let mut guard = self.stream.lock().unwrap();
        *guard = None;
    }
}

pub struct TCPServer {
    receiver: Arc<ServerReceiverWorker>,
    listener: TcpListener,
    pub host: String,
    pub port: u16,
    running: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TCPServer {
    pub fn new(receiver: Arc<ServerReceiverWorker>, host: &str, port: u16) -> Result<Self, String> {
        let listener = TcpListener::bind((host, port)).map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
        Ok(Self {
            receiver,
            listener,
            host: local_addr.ip().to_string(),
            port: local_addr.port(),
            running: Arc::new(AtomicBool::new(true)),
            handle: None,
        })
    }

    pub fn start(&mut self) {
        let listener = self.listener.try_clone().unwrap();
        let receiver = Arc::clone(&self.receiver);
        let running = Arc::clone(&self.running);

        self.handle = Some(thread::spawn(move || {
            while running.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        while running.load(Ordering::SeqCst) {
                            match recv_framed(&mut stream) {
                                Ok(bytes) => {
                                    if let Ok(packet) = serde_json::from_slice::<AudioPacket>(&bytes) {
                                        let ack = receiver.receive_packet(packet);
                                        if stream.write_all(&ack.to_be_bytes()).is_err() {
                                            break;
                                        }
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => break,
                }
            }
        }));
    }

    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
    }

    pub fn join(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
