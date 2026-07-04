import os
import json
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

class LegalGenAIEngine:
    def __init__(self):
        print("Initializing Generative AI Engine...")
        self.model_name = "gpt2"
        self.tokenizer = GPT2Tokenizer.from_pretrained(self.model_name)
        
        # Set padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def generate_clause(self, prompt, max_new_tokens=80, temperature=0.75):
        # Autoregressive generation settings
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=50,
                top_p=0.9,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text.strip()

    def simulate_dispute(self, doc_type):
        # Custom prompt engineering templates mapping contract categories to breach scenarios
        prompts = {
            "Lease Agreement": (
                "Simulate a legal dispute scenario for a Lease Agreement: The tenant defaulted on rent "
                "payments for three consecutive months. The landlord issues a 14-day notice to quit. "
                "Details of dispute: "
            ),
            "Court Order": (
                "Simulate a legal dispute scenario for a Court Order: The defendant violated the active cease "
                "and desist injunction issued by the New York Family Court. Details of violation: "
            ),
            "Patent": (
                "Simulate a legal dispute scenario for Patent Infringement: A rival tech company deployed a "
                "method that replicates the sequence perplexity token truncation algorithm claimed in Patent No. 9,876,543. "
                "Details of infringement claim: "
            ),
            "Agreement": (
                "Simulate a legal dispute scenario for Breach of contract: The receiving party shared proprietary "
                "source code files with third-party vendors, in direct violation of Section 4 NDA clauses. "
                "Details of breach: "
            )
        }
        
        seed_prompt = prompts.get(doc_type, f"Simulate a legal dispute case for a document of type {doc_type}: ")
        generated = self.generate_clause(seed_prompt, max_new_tokens=100)
        
        # Clean up output
        if generated.startswith(seed_prompt):
            # Tidy up to show prompt and completion clearly
            return generated
        return seed_prompt + "\n" + generated

    def evaluate_quality(self, reference, generated):
        # Calculate BLEU score comparing generated text against reference
        ref_tokens = reference.lower().split()
        gen_tokens = generated.lower().split()
        
        # Smooth function to avoid zero scores on short sequences
        smooth = SmoothingFunction().method1
        bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smooth)
        return round(bleu, 4)

def run_tests():
    engine = LegalGenAIEngine()
    
    # 1. Test Clause Generation
    prompt = "This Non-Disclosure Agreement, entered into on July 3, 2026, by and between"
    print(f"\nPrompt Seed: '{prompt}'")
    generated_text = engine.generate_clause(prompt, max_new_tokens=60)
    print(f"Generated text:\n{generated_text}")
    
    # 2. Test Dispute Simulator
    print("\n--- Simulating Dispute Scenario (Lease Agreement) ---")
    scenario = engine.simulate_dispute("Lease Agreement")
    print(scenario)
    
    # 3. Calculate BLEU score
    ref = (
        "This Non-Disclosure Agreement, entered into on July 3, 2026, by and between Company A and Company B, "
        "protects proprietary business details shared during negotiations."
    )
    bleu_score = engine.evaluate_quality(ref, generated_text)
    print(f"\nBLEU-4 Quality Score vs Reference Template: {bleu_score:.4f}")
    
    # 4. Save test results to outputs
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    test_results = {
        "clause_generation": {
            "prompt": prompt,
            "result": generated_text,
            "bleu_score": bleu_score
        },
        "dispute_simulation": {
            "category": "Lease Agreement",
            "scenario": scenario
        }
    }
    
    with open(os.path.join(OUTPUT_DIR, "generated_samples.json"), "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved synthetic generative samples to: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_tests()
