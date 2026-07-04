import json
import os
import random
from typing import Dict, Any

class PolicyLearningModule:
    def __init__(self, policy_file="policy_weights.json"):
        self.policy_file = policy_file
        self.policy = self._load_policy()

    def _load_policy(self) -> Dict[str, Any]:
        if os.path.exists(self.policy_file):
            with open(self.policy_file, 'r') as f:
                return json.load(f)
        # Default starting policy
        return {
            "terminology_mapping": {},  # "term_domain_jurisdiction" -> {"localized_term": weight}
            "confidence_threshold": 0.85
        }

    def _save_policy(self):
        with open(self.policy_file, 'w') as f:
            json.dump(self.policy, f, indent=4)

    def get_best_action(self, term: str, domain: str, jurisdiction: str) -> tuple[str, float]:
        """
        Returns the best localized term and its confidence score.
        If the term is unknown, returns None and a low confidence.
        """
        state_key = f"{term}_{domain}_{jurisdiction}".lower()
        options = self.policy["terminology_mapping"].get(state_key, {})
        
        if not options:
            return None, 0.1  # Very low confidence, needs HITL

        # Normalize weights to get confidence
        total_weight = sum(options.values())
        best_term = max(options, key=options.get)
        confidence = options[best_term] / total_weight

        return best_term, confidence

    def update_policy(self, term: str, domain: str, jurisdiction: str, chosen_term: str, success: bool):
        """
        Reinforcement Learning update step.
        success=True implies the human reviewer accepted the term or the system deemed it correct.
        success=False implies it was rejected.
        """
        state_key = f"{term}_{domain}_{jurisdiction}".lower()
        if state_key not in self.policy["terminology_mapping"]:
            self.policy["terminology_mapping"][state_key] = {}
        
        if chosen_term not in self.policy["terminology_mapping"][state_key]:
            self.policy["terminology_mapping"][state_key][chosen_term] = 1.0

        # Simple Q-learning inspired update
        learning_rate = 0.2
        if success:
            self.policy["terminology_mapping"][state_key][chosen_term] += learning_rate
        else:
            self.policy["terminology_mapping"][state_key][chosen_term] = max(0.1, self.policy["terminology_mapping"][state_key][chosen_term] - learning_rate)

        self._save_policy()

    def evaluate_performance(self, test_data: list) -> dict:
        """
        Evaluate current policy against a validation set.
        """
        correct = 0
        total = len(test_data)
        
        for item in test_data:
            best_term, _ = self.get_best_action(item['term'], item['domain'], item['jurisdiction'])
            if best_term == item['expected']:
                correct += 1
                
        return {
            "accuracy": correct / total if total > 0 else 0,
            "total_evaluated": total
        }
