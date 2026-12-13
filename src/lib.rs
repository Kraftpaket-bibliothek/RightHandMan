#![allow(non_snake_case)]

#[path = "Voice/VoiceDataTransferProtocol/VDTProtocol.rs"]
pub mod vdt_protocol;

#[path = "Voice/Voice Input/VoiceInput.rs"]
pub mod voice_input;

#[path = "Voice/Voice Input/VoiceProcessing.rs"]
pub mod voice_processing;

#[path = "Voice/test_live_stt.rs"]
pub mod test_live_stt;

#[path = "Bert/bert.rs"]
pub mod bert;

#[path = "UserMemory/userMemory.rs"]
pub mod user_memory;
