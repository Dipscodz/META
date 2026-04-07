from pydantic import BaseModel
from typing import List, Optional, Dict, Literal
import copy

class Email(BaseModel):
    id: str
    sender: str
    subject: str
    body: str

class Observation(BaseModel):
    inbox: List[Email]
    knowledge_base: str
    internal_contacts: Dict[str, str]
    feedback: Optional[str] = None

class Action(BaseModel):
    action_type: Literal["categorize", "reply", "forward", "done", "noop"]
    email_id: Optional[str] = None
    category: Optional[str] = None
    content: Optional[str] = None
    forward_to: Optional[List[str]] = None

class Reward(BaseModel):
    score: float
    message: str

class EnvironmentState(BaseModel):
    task_id: str
    inbox: List[Email]
    knowledge_base: str
    internal_contacts: Dict[str, str]
    actions_taken: List[Action]
    is_done: bool
    current_reward: float
    feedback: str
    
    
    expected_category: Optional[str] = None
    expected_reply_concepts: Optional[List[str]] = None
    expected_forward_roles: Optional[List[str]] = None

class EmailTriageEnv:
    def __init__(self):
        self._state: Optional[EnvironmentState] = None

    def reset(self, task_id: str) -> Observation:
        from tasks import get_task_setup
        setup_data = get_task_setup(task_id)
        
        self._state = EnvironmentState(
            task_id=task_id,
            inbox=setup_data["inbox"],
            knowledge_base=setup_data["knowledge_base"],
            internal_contacts=setup_data["internal_contacts"],
            actions_taken=[],
            is_done=False,
            current_reward=0.0,
            feedback="Environment initialized. Please process the inbox.",
            expected_category=setup_data.get("expected_category"),
            expected_reply_concepts=setup_data.get("expected_reply_concepts"),
            expected_forward_roles=setup_data.get("expected_forward_roles")
        )
        return self._get_observation()

    def _get_observation(self) -> Observation:
        return Observation(
            inbox=copy.deepcopy(self._state.inbox),
            knowledge_base=self._state.knowledge_base,
            internal_contacts=copy.deepcopy(self._state.internal_contacts),
            feedback=self._state.feedback
        )

    def state(self) -> dict:
        if not self._state:
            return {}
        return self._state.model_dump()

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict]:
        if not self._state:
            raise ValueError("Environment must be reset before calling step.")
            
        if self._state.is_done:
            return self._get_observation(), Reward(score=self._state.current_reward, message="Task already done."), True, {}

        self._state.actions_taken.append(action)
        
        # Determine specific progress/reward and feedback based on the task
        from tasks import evaluate_action
        
        reward_delta, feedback, is_done = evaluate_action(self._state, action)
        
        # Accumulate reward (clip between 0 and 1)
        self._state.current_reward = max(0.0, min(1.0, self._state.current_reward + reward_delta))
        self._state.feedback = feedback
        
        if is_done or action.action_type == "done":
            self._state.is_done = True
            
            # Add completion bonus or final evaluation
            if self._state.task_id == "hard" and not is_done:
                 # Check if they forwarded to both required
                 forward_count = sum(1 for a in self._state.actions_taken if a.action_type == "forward")
                 if forward_count >= 2:
                     self._state.current_reward = min(1.0, self._state.current_reward + 0.2)
            
        return self._get_observation(), Reward(score=self._state.current_reward, message=feedback), self._state.is_done, {"state": self.state()}
