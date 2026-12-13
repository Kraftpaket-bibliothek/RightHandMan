use std::sync::Arc;
use std::time::Duration;

use crate::vdt_protocol::{AudioQueue, BaseVoiceWorker, LocalTransport, SenderWorker};
use crate::voice_processing::{BaseSpeechToTextEngine, LiveSpeechProcessor, VoskSpeechToTextEngine};

pub fn run_live_microphone_test(model_path: String, sample_rate: u32) {
    let mut engine = VoskSpeechToTextEngine::new(model_path, sample_rate, "en".to_string());
    let _ = engine.load_model();

    let processor = LiveSpeechProcessor::new(
        Box::new(engine),
        Some(Arc::new(|text| println!("[Transcript] {}", text))),
    );
    let worker_handle = processor.receiver.start_worker();

    let mut sender = SenderWorker::new(
        LocalTransport::new(Arc::clone(&processor.receiver)),
        Some(AudioQueue::new(0)),
        3,
        Duration::from_millis(500),
    );
    sender.start();

    sender.stop();
    sender.join();
    processor.stop(None, Some(worker_handle));
}
