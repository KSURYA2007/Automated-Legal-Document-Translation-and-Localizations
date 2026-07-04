import time
import json
from policy_learning import PolicyLearningModule

class LegalTranslationAgent:
    def __init__(self, policy_module: PolicyLearningModule, log_file: str = "outputs/decision_logs.txt"):
        self.policy_module = policy_module
        self.log_file = log_file
        
    def _log_decision(self, log_entry: str):
        with open(self.log_file, "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ')}] {log_entry}\n")
            
    def perceive(self, document_context: dict) -> dict:
        """
        Extracts entities, domain, and jurisdiction from the document context.
        """
        self._log_decision(f"PERCEIVE: Ingesting document. Context: {document_context}")
        # In a real system, an LLM would parse the text. Here we simulate extraction.
        state = {
            "domain": document_context.get("domain", "general"),
            "jurisdiction": document_context.get("jurisdiction", "global"),
            "entities_to_localize": document_context.get("entities", [])
        }
        self._log_decision(f"PERCEIVE: Extracted state -> {state}")
        return state

    def reason_and_plan(self, state: dict) -> list:
        """
        Creates a translation/localization plan based on policy.
        """
        self._log_decision("REASON: Formulating localization plan...")
        plan = []
        
        for entity in state["entities_to_localize"]:
            best_term, confidence = self.policy_module.get_best_action(
                term=entity, 
                domain=state["domain"], 
                jurisdiction=state["jurisdiction"]
            )
            
            threshold = self.policy_module.policy.get("confidence_threshold", 0.85)
            
            if confidence >= threshold:
                plan.append({
                    "action": "localize",
                    "original": entity,
                    "localized": best_term,
                    "confidence": confidence,
                    "requires_hitl": False
                })
                self._log_decision(f"PLAN: High confidence ({confidence:.2f}) for '{entity}' -> '{best_term}'")
            else:
                plan.append({
                    "action": "hitl_request",
                    "original": entity,
                    "localized": best_term,
                    "confidence": confidence,
                    "requires_hitl": True
                })
                self._log_decision(f"PLAN: Low confidence ({confidence:.2f}) for '{entity}'. Triggering HITL.")
                
        return plan

    def act(self, plan: list, state: dict, hitl_callback=None) -> dict:
        """
        Executes the plan, invoking HITL if necessary, and learns from the outcome.
        """
        self._log_decision("ACT: Executing translation plan.")
        results = {}
        
        for step in plan:
            if step["requires_hitl"]:
                self._log_decision(f"ACT: HITL intervention required for '{step['original']}'...")
                if hitl_callback:
                    # Request human input
                    human_term = hitl_callback(step['original'], state)
                    results[step['original']] = human_term
                    self._log_decision(f"ACT: HITL provided '{human_term}' for '{step['original']}'")
                    # Learn from HITL
                    self.policy_module.update_policy(
                        term=step['original'],
                        domain=state['domain'],
                        jurisdiction=state['jurisdiction'],
                        chosen_term=human_term,
                        success=True # HITL is assumed correct
                    )
                else:
                    self._log_decision("ACT: HITL unavailable. Skipping localization for safety.")
                    results[step['original']] = step['original'] # fallback to original
            else:
                # Execute autonomously
                results[step['original']] = step['localized']
                self._log_decision(f"ACT: Autonomously localized '{step['original']}' to '{step['localized']}'")
                # Simulate positive feedback for autonomous execution
                self.policy_module.update_policy(
                    term=step['original'],
                    domain=state['domain'],
                    jurisdiction=state['jurisdiction'],
                    chosen_term=step['localized'],
                    success=True
                )
                
        return results

    def process_document(self, document_context: dict, hitl_callback=None) -> dict:
        """
        End-to-end processing of a document.
        """
        self._log_decision(f"--- STARTING NEW TASK ---")
        state = self.perceive(document_context)
        plan = self.reason_and_plan(state)
        final_translation = self.act(plan, state, hitl_callback)
        self._log_decision(f"--- TASK COMPLETED --- Final Output: {final_translation}\n")
        
        return final_translation
