import json
import os
from agent_core import LegalTranslationAgent
from policy_learning import PolicyLearningModule

def mock_hitl_callback(term, state):
    """
    Simulates a human-in-the-loop providing corrections.
    """
    # Load feedback loop data to simulate human response
    feedback_file = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'feedback_loops.json')
    if os.path.exists(feedback_file):
        with open(feedback_file, 'r') as f:
            feedback_data = json.load(f)
            
        for fb in feedback_data:
            if fb['term'].lower() == term.lower() and fb['domain'] == state['domain'] and fb['jurisdiction'] == state['jurisdiction']:
                return fb['hitl_correction']
                
    return term # Fallback if no simulated HITL data

def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    outputs_dir = os.path.join(base_dir, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    
    log_file = os.path.join(outputs_dir, 'decision_logs.txt')
    policy_file = os.path.join(outputs_dir, 'policy_weights.json')
    metrics_file = os.path.join(outputs_dir, 'performance_metrics.json')
    
    # Initialize policy and agent
    policy_module = PolicyLearningModule(policy_file=policy_file)
    agent = LegalTranslationAgent(policy_module=policy_module, log_file=log_file)
    
    # Load operational logs (Simulated Data Stream)
    ops_logs_file = os.path.join(base_dir, 'dataset', 'operational_logs.json')
    with open(ops_logs_file, 'r') as f:
        ops_logs = json.load(f)
        
    print(f"Loaded {len(ops_logs)} documents for simulation.")
    
    # Simulate processing
    for doc in ops_logs:
        agent.process_document(doc, hitl_callback=mock_hitl_callback)
        
    # Evaluate performance
    # For simulation, we define a small test set based on expected outcomes
    test_set = [
        {"term": "Articles of Incorporation", "domain": "corporate", "jurisdiction": "uk", "expected": "Articles of Association"},
        {"term": "Deposition", "domain": "litigation", "jurisdiction": "us_california", "expected": "Deposition"}
    ]
    
    metrics = policy_module.evaluate_performance(test_set)
    
    # Save performance metrics
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Simulation complete. Logs written to {log_file}")
    print(f"Metrics written to {metrics_file}")
    print(f"Current Policy Performance: Accuracy={metrics['accuracy']:.2f}")

if __name__ == "__main__":
    main()
