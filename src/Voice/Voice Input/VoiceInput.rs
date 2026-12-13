use std::sync::Arc;
use std::time::Duration;

use crate::vdt_protocol::{AudioQueue, SenderWorker, TCPTransport};

pub fn create_voice_sender(
    host: String,
    port: u16,
    retry_limit: usize,
    retry_delay: Duration,
) -> (SenderWorker, Arc<TCPTransport>) {
    let audio_queue = AudioQueue::new(0);
    let transport = TCPTransport::new(host, port, Duration::from_secs(1));
    let sender = SenderWorker::new(
        Arc::clone(&transport) as Arc<dyn crate::vdt_protocol::BaseTransport>,
        Some(audio_queue),
        retry_limit,
        retry_delay,
    );
    (sender, transport)
}
