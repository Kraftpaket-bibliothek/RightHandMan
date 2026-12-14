import json
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer

class BertEncoder:
    def __init__(self, model_name: str = "bert-base-uncased", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
            self.model = BertModel.from_pretrained(self.model_name)
            self.model.to("cpu") # type: ignore

        except Exception as e:
            print(f"Error loading BERT components: {e}")
            self.tokenizer = None
            self.model = None

    def encode(self, text: str,**kwargs) -> Dict[str, Any]:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model or Tokenizer has not been loaded correctly.")
        encoded_input = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**encoded_input)
        return {
            "input_ids": encoded_input['input_ids'].tolist(),
            "attention_mask": encoded_input['attention_mask'].tolist(),
            "last_hidden_states": outputs.last_hidden_state.tolist(),
            **kwargs
        }

    def analyzeUserCommand(self, prompt):
        pass


class Analyzer(BertEncoder):
    """Wraps and extends BertEncoder for task selection and multi-label command/emotion analysis."""

    _LABEL_PROTOTYPES: Dict[str, str] = {
        # Intents
        "command": "Execute this task right now, open the app, send the message, schedule it.",
        "random_talking": "Just chatting casually about random things with no specific request.",
        # Joy & Positive Emotions
        "acceptance": "Embracing a situation or person without resistance.",
        "admiration": "Warm approval and respect for someone or something.",
        "adoration": "Deep love and reverence.",
        "affection": "Gentle feeling of fondness or liking.",
        "amusement": "Finding something funny or entertaining.",
        "awe": "A feeling of reverential respect mixed with fear or wonder.",
        "bliss": "Perfect happiness and great joy.",
        "calmness": "A state of peace and freedom from agitation.",
        "contentment": "A state of peaceful happiness and satisfaction.",
        "delight": "Great pleasure.",
        "desire": "A strong feeling of wanting to have something or wishing for something to happen.",
        "ecstasy": "An overwhelming feeling of great happiness or joyful excitement.",
        "elation": "Great happiness and exhilaration.",
        "empathy": "Sharing and understanding the feelings of another.",
        "enthusiasm": "Intense and eager enjoyment or interest.",
        "euphoria": "A feeling or state of intense excitement and happiness.",
        "excitement": "Great enthusiasm and eagerness.",
        "gratitude": "Readiness to show appreciation and return kindness.",
        "happiness": "A state of well-being and contentment.",
        "hope": "A feeling of expectation and desire for a certain thing to happen.",
        "inspiration": "Feeling mentally stimulated to do or feel something creative.",
        "joy": "A feeling of great pleasure and happiness.",
        "love": "An intense feeling of deep affection.",
        "optimism": "Hopefulness and confidence about the future.",
        "passion": "Strong and barely controllable emotion or enthusiasm.",
        "pride": "Deep pleasure or satisfaction derived from one's own achievements.",
        "relief": "A feeling of reassurance and relaxation following release from anxiety or distress.",
        "romance": "A feeling of excitement and mystery associated with love.",
        "satisfaction": "Fulfillment of one's wishes, expectations, or needs.",
        "serenity": "The state of being calm, peaceful, and untroubled.",
        "sympathy": "Feelings of pity and sorrow for someone else's misfortune.",
        "triumph": "A great victory or achievement.",
        "trust": "Firm belief in the reliability, truth, or ability of someone or something.",
        # Sadness & Grief
        "agony": "Extreme physical or mental suffering.",
        "anguish": "Severe mental or physical pain or suffering.",
        "despair": "The complete loss or absence of hope.",
        "disappointment": "Sadness or displeasure caused by the nonfulfillment of hopes or expectations.",
        "gloom": "A state of depression or despondency.",
        "grief": "Deep sorrow, especially caused by someone's death.",
        "heartbreak": "Overwhelming distress.",
        "helplessness": "Feeling unable to defend oneself or act effectively.",
        "hopelessness": "Feeling that a situation cannot be improved.",
        "hurt": "Mental pain or distress.",
        "isolation": "Feeling separated from others.",
        "loneliness": "Sadness because one has no friends or company.",
        "melancholy": "A feeling of pensive sadness, typically with no obvious cause.",
        "misery": "A state or feeling of great distress or discomfort.",
        "nostalgia": "A sentimental longing or wistful affection for the past.",
        "pensiveness": "Deep or serious thoughtfulness, often tinged with sadness.",
        "pity": "The feeling of sorrow and compassion caused by the suffering of others.",
        "regret": "A feeling of sadness, repentance, or disappointment over something that has happened.",
        "remorse": "Deep regret or guilt for a wrong committed.",
        "sorrow": "A feeling of deep distress caused by loss or disappointment.",
        # Anger & Frustration
        "aggravation": "Annoyance or exasperation.",
        "aggressiveness": "Readiness to attack or confront.",
        "annoyance": "Slight anger or irritation.",
        "bitterness": "Anger and disappointment at being treated unfairly; resentment.",
        "contempt": "The feeling that a person or a thing is beneath consideration or worthless.",
        "disgust": "A feeling of revulsion or strong disapproval.",
        "envy": "A feeling of discontented or resentful longing aroused by someone else's possessions, qualities, or luck.",
        "exasperation": "A feeling of intense irritation or annoyance.",
        "frustration": "The feeling of being upset or annoyed due to inability to change or achieve something.",
        "fury": "Wild or violent anger.",
        "hatred": "Intense dislike or ill will.",
        "hostility": "Unfriendliness or opposition.",
        "irritation": "The state of feeling annoyed, impatient, or slightly angry.",
        "jealousy": "Feeling protective or resentful over a perceived threat to a valued relationship.",
        "loathing": "A feeling of intense dislike or disgust.",
        "outrage": "An extremely strong reaction of anger, shock, or indignation.",
        "rage": "Violent, uncontrollable anger.",
        "resentment": "Bitter indignation at having been treated unfairly.",
        "revulsion": "A sense of disgust and loathing.",
        "spite": "A desire to hurt, annoy, or offend someone.",
        "vengefulness": "Seeking to harm someone in return for a perceived injury.",
        # Fear & Anxiety
        "alarm": "An anxious awareness of danger.",
        "anxiety": "A feeling of worry, nervousness, or unease about an uncertain outcome.",
        "apprehension": "Anxiety or fear that something bad or unpleasant will happen.",
        "dread": "Anticipating something with great apprehension or fear.",
        "fear": "An unpleasant emotion caused by the belief that someone or something is dangerous.",
        "fright": "A sudden intense feeling of fear.",
        "horror": "An intense feeling of fear, shock, or disgust.",
        "insecurity": "Uncertainty or anxiety about oneself; lack of confidence.",
        "nervousness": "The quality or state of being easily agitated or alarmed.",
        "panic": "Sudden uncontrollable fear or anxiety, often causing wildly unthinking behavior.",
        "paranoia": "Unjustified suspicion and mistrust of other people.",
        "terror": "Extreme fear.",
        "trepidation": "A feeling of fear or agitation about something that may happen.",
        "vulnerability": "Feeling exposed to the possibility of being attacked or harmed, emotionally or physically.",
        "worry": "Allowing one's mind to dwell on difficulty or troubles.",
        # Self-Conscious & Social Emotions
        "awkwardness": "Feeling uncomfortable or embarrassed in a social situation.",
        "defensiveness": "Anxious to challenge or avoid criticism.",
        "embarrassment": "A feeling of self-consciousness, shame, or awkwardness.",
        "guilt": "A feeling of having committed wrong or failed in an obligation.",
        "humiliation": "The action of making someone feel ashamed and foolish by injuring their dignity.",
        "shame": "A painful feeling of humiliation or distress caused by the consciousness of wrong or foolish behavior.",
        "submission": "Accepting or yielding to a superior force or to the will or authority of another person.",
        # Surprise, Interest & Neutral States
        "aesthetic_appreciation": "Feeling moved by beauty, art, or nature.",
        "amazement": "A feeling of great surprise or wonder.",
        "anticipation": "Excitement or expectation about a future event.",
        "astonishment": "Great surprise.",
        "boredom": "Feeling weary because one is unoccupied or lacks interest in one's current activity.",
        "confusion": "Uncertainty about what is happening, intended, or required.",
        "craving": "A powerful desire for something.",
        "curiosity": "A strong desire to know or learn something.",
        "distraction": "Having one's attention diverted.",
        "entrancement": "Being filled with wonder and delight; captivated.",
        "interest": "Wanting to know or learn about something or someone.",
        "shock": "A sudden upsetting or surprising event or experience.",
        "surprise": "A brief emotional state experienced as the result of an unexpected event.",
        "vigilance": "The action or state of keeping careful watch for possible danger or difficulties.",
        "wonder": "A feeling of surprise mingled with admiration, caused by something beautiful, unexpected, or inexplicable.",
    }

    def __init__(self, model_name: str = "bert-base-uncased", device: str = "cpu"):
        super().__init__(model_name=model_name, device=device)
        self._label_embeddings: Dict[str, torch.Tensor] = {}

    def _get_cls_embedding(self, text: str) -> torch.Tensor:
        encoded = self.encode(text)
        return torch.tensor(encoded["last_hidden_states"][0][0], dtype=torch.float32)

    def _ensure_label_embeddings(self) -> None:
        if not self._label_embeddings:
            self._label_embeddings = {
                label: self._get_cls_embedding(prompt)
                for label, prompt in self._LABEL_PROTOTYPES.items()
            }

    def readPossibleTask(self, source: Any) -> List[Dict[str, Any]]:
        """Reads defined tasks from a memory instance, dict/list, or JSON file and returns selected ones."""
        if hasattr(source, "get_profile_data"):
            data = source.get_profile_data()
        elif isinstance(source, (dict, list)):
            data = source
        else:
            with open(source, "r", encoding="utf-8") as f:
                data = json.load(f)

        tasks = data.get("tasks", data) if isinstance(data, dict) else data
        if not isinstance(tasks, list):
            raise ValueError("Source must contain a list of tasks or a 'tasks' key.")

        return [task for task in tasks if isinstance(task, dict) and task.get("selected") is True]

    def analyzeUserCommand(self, text: str, threshold: float = 0.75) -> Dict[str, Any]: # type: ignore
        """Analyzes user text for multi-label intent and emotion combinations."""
        self._ensure_label_embeddings()
        text_emb = self._get_cls_embedding(text)

        scores: Dict[str, float] = {}
        for label, proto_emb in self._label_embeddings.items():
            sim = float(F.cosine_similarity(text_emb.unsqueeze(0), proto_emb.unsqueeze(0)).item())
            scores[label] = round(sim, 4)

        matched_labels = [label for label, score in scores.items() if score >= threshold]
        if not matched_labels:
            top_label = max(scores, key=lambda k: scores[k])
            matched_labels = [top_label]

        return {
            "labels": matched_labels,
            "scores": scores,
            "is_command": "command" in matched_labels,
        }


class ExecutionTierRouter(BertEncoder):

    _TIER_PROTOTYPES: Dict[str, str] = {
        "local": "Simple routine personal command, quick message, reminder, or private on-device task.",
        "cloud": "Complex multi-step reasoning, deep research, synthesis, or heavy analysis requiring cloud AI.",
    }

    def __init__(self, wrapped: BertEncoder):
        self._wrapped = wrapped
        self._tier_embeddings: Dict[str, torch.Tensor] = {}

    def encode(self, text: str, **kwargs) -> Dict[str, Any]:
        return self._wrapped.encode(text, **kwargs)

    def _cls_vector(self, text: str) -> torch.Tensor:
        encoded = self.encode(text)
        return torch.tensor(encoded["last_hidden_states"][0][0], dtype=torch.float32)

    def _ensure_tier_embeddings(self) -> None:
        if not self._tier_embeddings:
            self._tier_embeddings = {
                tier: self._cls_vector(prompt)
                for tier, prompt in self._TIER_PROTOTYPES.items()
            }

    def select_model(
        self,
        prompt: str,
        tasks: Optional[List[Dict[str, Any]]] = None,
        emotion_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Uses BERT embeddings to decide whether the task should run on local AI or cloud AI."""
        self._ensure_tier_embeddings()
        analysis = emotion_result or (
            self._wrapped.analyzeUserCommand(prompt)
            if hasattr(self._wrapped, "analyzeUserCommand")
            else {"is_command": False, "labels": []}
        )
        tasks = tasks or []

        if any(t.get("requires_cloud") is True for t in tasks):
            return {
                "model_tier": "cloud",
                "needs_cloud": True,
                "scores": {},
                "reason": "Selected task explicitly requires cloud capabilities.",
                "analysis": analysis,
            }

        task_names = ", ".join(str(t.get("name", "")) for t in tasks if t.get("name"))
        assert analysis is not None
        emotions = ", ".join(analysis.get("labels", []))
        query_vec = self._cls_vector(f"{prompt} | tasks: {task_names} | emotions: {emotions}")

        scores = {
            tier: round(float(F.cosine_similarity(query_vec.unsqueeze(0), proto.unsqueeze(0)).item()), 4)
            for tier, proto in self._tier_embeddings.items()
        }
        needs_cloud = scores["cloud"] > scores["local"]
        model_tier = "cloud" if needs_cloud else "local"

        return {
            "model_tier": model_tier,
            "needs_cloud": needs_cloud,
            "scores": scores,
            "reason": f"BERT routing selected {model_tier} AI (local={scores['local']}, cloud={scores['cloud']}).",
            "analysis": analysis,
        }


class TaskToolResolver(BertEncoder):
    """Decorator wrapping BertEncoder to select the tool(s) required to execute a user command."""

    def __init__(self, wrapped: BertEncoder):
        self._wrapped = wrapped

    def encode(self, text: str, **kwargs) -> Dict[str, Any]:
        return self._wrapped.encode(text, **kwargs)

    def _cls_vector(self, text: str) -> torch.Tensor:
        encoded = self.encode(text)
        return torch.tensor(encoded["last_hidden_states"][0][0], dtype=torch.float32)

    def select_tools(
        self,
        prompt: str,
        available_tools: List[Dict[str, Any]],
        tasks: Optional[List[Dict[str, Any]]] = None,
        emotion_result: Optional[Dict[str, Any]] = None,
        threshold: float = 0.75,
    ) -> Dict[str, Any]:
        """Selects the tool or list of tools needed for the prompt, emotion, and task."""
        analysis = emotion_result or self.analyzeUserCommand(prompt)
        assert analysis is not None
        if not available_tools:
            return {"selected_tools": [], "scores": {}, "analysis": analysis}

        task_names = ", ".join(str(t.get("name", "")) for t in (tasks or []) if t.get("name"))
        emotions = ", ".join(analysis.get("labels", []))
        query_text = f"{prompt} | tasks: {task_names} | emotions: {emotions}".strip()
        query_vec = self._cls_vector(query_text)

        scores: Dict[str, float] = {}
        selected_tools: List[Dict[str, Any]] = []
        top_tool: Optional[Dict[str, Any]] = None
        top_score = float("-inf")

        for tool in available_tools:
            name = str(tool.get("name", ""))
            desc = str(tool.get("description", name))
            tool_vec = self._cls_vector(f"{name}: {desc}")
            sim = round(float(F.cosine_similarity(query_vec.unsqueeze(0), tool_vec.unsqueeze(0)).item()), 4)
            scores[name] = sim
            if sim >= threshold:
                selected_tools.append(tool)
            if sim > top_score:
                top_score = sim
                top_tool = tool

        assert analysis is not None
        if not selected_tools and analysis.get("is_command") and top_tool is not None:
            selected_tools = [top_tool]

        return {
            "selected_tools": selected_tools,
            "scores": scores,
            "analysis": analysis,
        }

