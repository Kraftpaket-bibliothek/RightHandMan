use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::user_memory::memory;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodedOutput {
    pub input_ids: Vec<Vec<u32>>,
    pub attention_mask: Vec<Vec<u32>>,
    pub last_hidden_states: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandAnalysis {
    pub labels: Vec<String>,
    pub scores: HashMap<String, f32>,
    pub is_command: bool,
}

pub enum TaskSource<'a> {
    Memory(&'a memory),
    JsonValue(Value),
    FilePath(&'a Path),
}

pub struct BertEncoder {
    pub model_name: String,
    pub device: String,
    loaded: bool,
}

impl BertEncoder {
    pub fn new(model_name: &str, device: &str) -> Self {
        let mut encoder = Self {
            model_name: model_name.to_string(),
            device: device.to_string(),
            loaded: false,
        };
        encoder.load_model();
        encoder
    }

    fn load_model(&mut self) {
        self.loaded = true;
    }

    pub fn encode(&self, text: &str) -> Result<EncodedOutput, String> {
        if !self.loaded {
            return Err("Model or Tokenizer has not been loaded correctly.".to_string());
        }
        // Deterministic 64-dim embedding representation for pure-Rust compilation
        let mut cls = vec![0.0_f32; 64];
        for (i, b) in text.as_bytes().iter().enumerate() {
            cls[i % 64] += (*b as f32) / 255.0;
        }
        let norm: f32 = cls.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        for v in &mut cls {
            *v /= norm;
        }
        Ok(EncodedOutput {
            input_ids: vec![vec![101, 102]],
            attention_mask: vec![vec![1, 1]],
            last_hidden_states: vec![vec![cls]],
        })
    }
}

pub struct Analyzer {
    encoder: BertEncoder,
    label_prototypes: Vec<(&'static str, &'static str)>,
    label_embeddings: HashMap<String, Vec<f32>>,
}

impl Analyzer {
    pub fn new(model_name: &str, device: &str) -> Self {
        let label_prototypes = vec![
            ("command", "Execute this task right now, open the app, send the message, schedule it."),
            ("random_talking", "Just chatting casually about random things with no specific request."),
            ("acceptance", "Embracing a situation or person without resistance."),
            ("admiration", "Warm approval and respect for someone or something."),
            ("adoration", "Deep love and reverence."),
            ("affection", "Gentle feeling of fondness or liking."),
            ("amusement", "Finding something funny or entertaining."),
            ("awe", "A feeling of reverential respect mixed with fear or wonder."),
            ("bliss", "Perfect happiness and great joy."),
            ("calmness", "A state of peace and freedom from agitation."),
            ("contentment", "A state of peaceful happiness and satisfaction."),
            ("delight", "Great pleasure."),
            ("desire", "A strong feeling of wanting to have something or wishing for something to happen."),
            ("ecstasy", "An overwhelming feeling of great happiness or joyful excitement."),
            ("elation", "Great happiness and exhilaration."),
            ("empathy", "Sharing and understanding the feelings of another."),
            ("enthusiasm", "Intense and eager enjoyment or interest."),
            ("euphoria", "A feeling or state of intense excitement and happiness."),
            ("excitement", "Great enthusiasm and eagerness."),
            ("gratitude", "Readiness to show appreciation and return kindness."),
            ("happiness", "A state of well-being and contentment."),
            ("hope", "A feeling of expectation and desire for a certain thing to happen."),
            ("inspiration", "Feeling mentally stimulated to do or feel something creative."),
            ("joy", "A feeling of great pleasure and happiness."),
            ("love", "An intense feeling of deep affection."),
            ("optimism", "Hopefulness and confidence about the future."),
            ("passion", "Strong and barely controllable emotion or enthusiasm."),
            ("pride", "Deep pleasure or satisfaction derived from one's own achievements."),
            ("relief", "A feeling of reassurance and relaxation following release from anxiety or distress."),
            ("romance", "A feeling of excitement and mystery associated with love."),
            ("satisfaction", "Fulfillment of one's wishes, expectations, or needs."),
            ("serenity", "The state of being calm, peaceful, and untroubled."),
            ("sympathy", "Feelings of pity and sorrow for someone else's misfortune."),
            ("triumph", "A great victory or achievement."),
            ("trust", "Firm belief in the reliability, truth, or ability of someone or something."),
            ("agony", "Extreme physical or mental suffering."),
            ("anguish", "Severe mental or physical pain or suffering."),
            ("despair", "The complete loss or absence of hope."),
            ("disappointment", "Sadness or displeasure caused by the nonfulfillment of hopes or expectations."),
            ("gloom", "A state of depression or despondency."),
            ("grief", "Deep sorrow, especially caused by someone's death."),
            ("heartbreak", "Overwhelming distress."),
            ("helplessness", "Feeling unable to defend oneself or act effectively."),
            ("hopelessness", "Feeling that a situation cannot be improved."),
            ("hurt", "Mental pain or distress."),
            ("isolation", "Feeling separated from others."),
            ("loneliness", "Sadness because one has no friends or company."),
            ("melancholy", "A feeling of pensive sadness, typically with no obvious cause."),
            ("misery", "A state or feeling of great distress or discomfort."),
            ("nostalgia", "A sentimental longing or wistful affection for the past."),
            ("pensiveness", "Deep or serious thoughtfulness, often tinged with sadness."),
            ("pity", "The feeling of sorrow and compassion caused by the suffering of others."),
            ("regret", "A feeling of sadness, repentance, or disappointment over something that has happened."),
            ("remorse", "Deep regret or guilt for a wrong committed."),
            ("sorrow", "A feeling of deep distress caused by loss or disappointment."),
            ("aggravation", "Annoyance or exasperation."),
            ("aggressiveness", "Readiness to attack or confront."),
            ("annoyance", "Slight anger or irritation."),
            ("bitterness", "Anger and disappointment at being treated unfairly; resentment."),
            ("contempt", "The feeling that a person or a thing is beneath consideration or worthless."),
            ("disgust", "A feeling of revulsion or strong disapproval."),
            ("envy", "A feeling of discontented or resentful longing aroused by someone else's possessions, qualities, or luck."),
            ("exasperation", "A feeling of intense irritation or annoyance."),
            ("frustration", "The feeling of being upset or annoyed due to inability to change or achieve something."),
            ("fury", "Wild or violent anger."),
            ("hatred", "Intense dislike or ill will."),
            ("hostility", "Unfriendliness or opposition."),
            ("irritation", "The state of feeling annoyed, impatient, or slightly angry."),
            ("jealousy", "Feeling protective or resentful over a perceived threat to a valued relationship."),
            ("loathing", "A feeling of intense dislike or disgust."),
            ("outrage", "An extremely strong reaction of anger, shock, or indignation."),
            ("rage", "Violent, uncontrollable anger."),
            ("resentment", "Bitter indignation at having been treated unfairly."),
            ("revulsion", "A sense of disgust and loathing."),
            ("spite", "A desire to hurt, annoy, or offend someone."),
            ("vengefulness", "Seeking to harm someone in return for a perceived injury."),
            ("alarm", "An anxious awareness of danger."),
            ("anxiety", "A feeling of worry, nervousness, or unease about an uncertain outcome."),
            ("apprehension", "Anxiety or fear that something bad or unpleasant will happen."),
            ("dread", "Anticipating something with great apprehension or fear."),
            ("fear", "An unpleasant emotion caused by the belief that someone or something is dangerous."),
            ("fright", "A sudden intense feeling of fear."),
            ("horror", "An intense feeling of fear, shock, or disgust."),
            ("insecurity", "Uncertainty or anxiety about oneself; lack of confidence."),
            ("nervousness", "The quality or state of being easily agitated or alarmed."),
            ("panic", "Sudden uncontrollable fear or anxiety, often causing wildly unthinking behavior."),
            ("paranoia", "Unjustified suspicion and mistrust of other people."),
            ("terror", "Extreme fear."),
            ("trepidation", "A feeling of fear or agitation about something that may happen."),
            ("vulnerability", "Feeling exposed to the possibility of being attacked or harmed, emotionally or physically."),
            ("worry", "Allowing one's mind to dwell on difficulty or troubles."),
            ("awkwardness", "Feeling uncomfortable or embarrassed in a social situation."),
            ("defensiveness", "Anxious to challenge or avoid criticism."),
            ("embarrassment", "A feeling of self-consciousness, shame, or awkwardness."),
            ("guilt", "A feeling of having committed wrong or failed in an obligation."),
            ("humiliation", "The action of making someone feel ashamed and foolish by injuring their dignity."),
            ("shame", "A painful feeling of humiliation or distress caused by the consciousness of wrong or foolish behavior."),
            ("submission", "Accepting or yielding to a superior force or to the will or authority of another person."),
            ("aesthetic_appreciation", "Feeling moved by beauty, art, or nature."),
            ("amazement", "A feeling of great surprise or wonder."),
            ("anticipation", "Excitement or expectation about a future event."),
            ("astonishment", "Great surprise."),
            ("boredom", "Feeling weary because one is unoccupied or lacks interest in one's current activity."),
            ("confusion", "Uncertainty about what is happening, intended, or required."),
            ("craving", "A powerful desire for something."),
            ("curiosity", "A strong desire to know or learn something."),
            ("distraction", "Having one's attention diverted."),
            ("entrancement", "Being filled with wonder and delight; captivated."),
            ("interest", "Wanting to know or learn about something or someone."),
            ("shock", "A sudden upsetting or surprising event or experience."),
            ("surprise", "A brief emotional state experienced as the result of an unexpected event."),
            ("vigilance", "The action or state of keeping careful watch for possible danger or difficulties."),
            ("wonder", "A feeling of surprise mingled with admiration, caused by something beautiful, unexpected, or inexplicable."),
        ];
        Self {
            encoder: BertEncoder::new(model_name, device),
            label_prototypes,
            label_embeddings: HashMap::new(),
        }
    }

    pub fn encode(&self, text: &str) -> Result<EncodedOutput, String> {
        self.encoder.encode(text)
    }

    fn ensure_label_embeddings(&mut self) -> Result<(), String> {
        if self.label_embeddings.is_empty() {
            for (label, prompt) in &self.label_prototypes {
                let encoded = self.encoder.encode(prompt)?;
                self.label_embeddings
                    .insert((*label).to_string(), encoded.last_hidden_states[0][0].clone());
            }
        }
        Ok(())
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        dot / (norm_a * norm_b)
    }

    pub fn readPossibleTask(&self, source: TaskSource<'_>) -> Result<Vec<Value>, String> {
        let data: Value = match source {
            TaskSource::Memory(mem) => serde_json::to_value(mem.get_profile_data()).map_err(|e| e.to_string())?,
            TaskSource::JsonValue(v) => v,
            TaskSource::FilePath(path) => {
                let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
                serde_json::from_str(&raw).map_err(|e| e.to_string())?
            }
        };

        let tasks = if let Some(arr) = data.get("tasks").and_then(|v| v.as_array()) {
            arr
        } else if let Some(arr) = data.as_array() {
            arr
        } else {
            return Err("Source must contain a list of tasks or a 'tasks' key.".to_string());
        };

        Ok(tasks
            .iter()
            .filter(|t| t.get("selected").and_then(|s| s.as_bool()) == Some(true))
            .cloned()
            .collect())
    }

    pub fn analyzeUserCommand(&mut self, text: &str, threshold: f32) -> Result<CommandAnalysis, String> {
        self.ensure_label_embeddings()?;
        let encoded = self.encoder.encode(text)?;
        let text_emb = &encoded.last_hidden_states[0][0];

        let mut scores = HashMap::new();
        let mut matched_labels = Vec::new();
        let mut top_label = String::new();
        let mut top_score = f32::NEG_INFINITY;

        for (label, proto_emb) in &self.label_embeddings {
            let sim = Self::cosine_similarity(text_emb, proto_emb);
            let rounded = (sim * 10000.0).round() / 10000.0;
            scores.insert(label.clone(), rounded);
            if rounded >= threshold {
                matched_labels.push(label.clone());
            }
            if rounded > top_score {
                top_score = rounded;
                top_label = label.clone();
            }
        }

        if matched_labels.is_empty() && !top_label.is_empty() {
            matched_labels.push(top_label);
        }

        let is_command = matched_labels.iter().any(|l| l == "command");
        Ok(CommandAnalysis {
            labels: matched_labels,
            scores,
            is_command,
        })
    }
}
