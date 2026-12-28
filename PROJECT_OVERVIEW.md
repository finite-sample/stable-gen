# Deterministic Training Implementation Package

Examples of SFT and preference techniques for improving language model output determinism, based on the paper's methodology.

## 📁 Project Structure

```
├── deterministic_training.md              # Theory & formulas (clean markdown)
├── README.md                              # Complete setup guide
├── requirements.txt                       # Python dependencies
│
├── quick_start.py                         # 🚀 START HERE (5-10 min demo)
├── deterministic_training_demo.py         # Full experiment (15-20 min)
├── deterministic_training.ipynb           # Interactive notebook version
└── advanced_extensions.py                 # Optional examples
```

## 🎯 Quick Start (3 Steps)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run quick demo
python quick_start.py

# 3. See results!
```

The quick script compares cross-entropy with and without a margin term.
The full script adds contrastive negatives. See [the evaluation protocol](README.md#3-evaluation)
for the exact comparisons. Neither script estimates uncertainty across training runs.

## 📖 Files Explained

### 1. `quick_start.py` - Your First Stop

**What it does:** Single-prompt comparison

**Use when:** 
- You want proof-of-concept in <10 minutes
- You're skeptical and want quick validation
- You want to understand the core idea

**Shows:**
- Simple arithmetic task (What is X + Y?)
- Baseline model with CE only
- Enhanced model with CE + margin loss
- Side-by-side output comparison

### 2. `deterministic_training_demo.py` - Full Experiment

**What it does:** Complete implementation with all metrics and visualizations

**Use when:**
- You want comprehensive evaluation
- You want a paired illustration
- You want to understand all moving parts

**Includes:**
- **DeterministicTrainer**: Margin loss + contrastive negatives
- **CanonicalDataset**: Synthetic data with paraphrases
- **DeterminismEvaluator**: SDR, first-flip, margins, diversity
- **Visualization**: Comparison plots

**Components:**

1. **Data Generation**
   - Creates canonical answers for each input
   - Generates paraphrases as contrastive negatives
   - Uses `<CANON>` control token

2. **Training**
   - Baseline: Cross-entropy only
   - Enhanced: CE + margin + contrastive
   - Tracks all loss components

3. **Evaluation**
   - Runs each input K times (default 10)
   - Measures agreement across pairs of decoded outputs (SDR)
   - Computes logit margins
   - Calculates diversity metrics

4. **Visualization**
   - Generates comparison plots
   - Reports raw differences
   - Saves to PNG file

### 3. `deterministic_training.ipynb` - Interactive Exploration

**What it does:** Same as demo.py but in notebook format

**Use when:**
- You prefer Jupyter notebooks
- You want to experiment interactively
- You need to modify and re-run sections

**Sections:**
1. Data creation
2. Loss function definitions
3. Training loops
4. Evaluation
5. Visualization
6. Example outputs

**Benefits:**
- Step-by-step execution
- Inline results and plots
- Easy parameter tweaking
- Educational walkthrough

### 4. `advanced_extensions.py` - Production Features

**What it does:** Illustrates optional extensions. The tracker uses unperturbed greedy repeats, so a stable runtime can give full agreement even for a consistently wrong answer.

**Use when:**
- You want to explore alternative losses
- You need paraphrase consistency
- You want DPO-style optimization
- You need model promotion gating

**Features:**

1. **Paraphrase Consistency Loss**
   - Forces similar inputs → same output
   - Uses contrastive learning on hidden states
   - Reduces branching on superficial wording

2. **DPO (Direct Preference Optimization)**
   - Alternative to contrastive loss
   - Increases P(y*|x) relative to P(ỹ|x)
   - Includes KL penalty to reference model

3. **Stability Rewards**
   - Samples M outputs with tiny noise
   - Rewards consistent outputs
   - Penalizes diversity

4. **Production Metrics Tracker**
   - Comprehensive metric logging
   - Latency tracking (P50, P99)
   - Model promotion gating
   - Illustrative thresholds without accuracy checks

5. **KL Divergence Regularization**
   - Prevents collapse from base model
   - Maintains model capabilities
   - Balances determinism vs. quality

### 5. `deterministic_training.md` - Theory Reference

**What it does:** Clean markdown with mathematical formulas

**Use when:**
- You need to understand the theory
- You're writing papers/docs
- You want formula reference

**Contains:**
- Problem formulation
- All loss functions with LaTeX
- Training recipes
- Evaluation metrics
- Implementation notes

## 🔧 Customization Guide

### Adjusting Hyperparameters

```python
trainer = DeterministicTrainer(
    model=model,
    tokenizer=tokenizer,
    margin_gamma=2.0,        # Margin requirement (try 1.5-3.0)
    margin_weight=0.3,       # Weight on margin loss (try 0.2-0.5)
    contrastive_weight=0.5,  # Weight on contrastive (try 0.3-0.7)
)
```

**Guidelines:**
- **margin_gamma**: Higher = more aggressive determinism
  - 1.5: Gentle (maintains more diversity)
  - 2.0: Balanced (recommended)
  - 3.0: Aggressive (maximum determinism)

- **margin_weight**: How much to prioritize margins
  - 0.2: Subtle effect
  - 0.3: Balanced (recommended)
  - 0.5: Strong effect

- **contrastive_weight**: How hard to push down alternatives
  - 0.3: Gentle
  - 0.5: Balanced (recommended)
  - 0.7: Aggressive

### Using Your Own Data

Replace `CanonicalDataset` with your task:

```python
class MyDataset(Dataset):
    def __init__(self, tokenizer):
        self.examples = [
            {
                'input': '<CANON> Your prompt',
                'canonical': 'Canonical response',
                'paraphrases': ['Alternative 1', 'Alternative 2'],
            },
            # ... more examples
        ]
    
    def __getitem__(self, idx):
        sample = self.examples[idx]
        # Tokenize and return
        ...
```

**Key requirements:**
1. Define ONE canonical answer per input
2. Provide paraphrases as contrastive negatives
3. Use control token (`<CANON>`) consistently
4. Keep wording/format consistent across canonical answers

### Scaling to Larger Models

```python
# For GPT-2 medium/large
config = GPT2Config.from_pretrained('gpt2-medium')

# For your own architecture
config = MyConfig(
    n_layers=12,
    hidden_size=768,
    # ... your params
)
```

**Considerations:**
- Larger models need lower learning rates (2e-5 to 5e-5)
- More epochs may be needed (3-5 instead of 2)
- Batch size affects convergence speed
- GPU memory scales with model size

## 🧪 Experimental Workflow

### Phase 1: Proof of Concept (quick_start.py)
1. Run quick_start.py
2. Verify improvements exist
3. Adjust hyperparameters if needed

### Phase 2: Full Evaluation (demo.py or notebook)
1. Run full experiment with metrics
2. Generate comparison plots
3. Analyze which metrics improve most
4. Test on your domain data

### Phase 3: Production Deployment (advanced_extensions.py)
1. Add paraphrase consistency
2. Implement model promotion gating
3. Track latency and quality metrics
4. A/B test in production

## 📈 Interpreting Results

### Good Results
- **SDR > 90%**: High consistency
- **Margin > 5**: Wide safety buffer
- **Diversity < 2**: Low variance
- **First-flip > 50**: Late divergence

### Warning Signs
- **SDR < 70%**: Need more training or higher weights
- **Margin < 2**: Insufficient separation
- **Diversity > 5**: Still too variable
- **Quality degradation**: Reduce weights or increase KL penalty

### Debugging Tips

**Problem: No improvement**
- ✅ Increase margin_gamma (try 3.0)
- ✅ Increase margin_weight (try 0.5)
- ✅ Train longer (more epochs)
- ✅ Check if canonical labels are actually consistent

**Problem: Quality degraded**
- ✅ Decrease margin_weight
- ✅ Add KL penalty to reference model
- ✅ Use softer margin (gamma = 1.5)
- ✅ Check if canonical targets are high-quality

**Problem: Still some variance**
- ✅ This is expected! You get statistical, not mathematical determinism
- ✅ Aim for 90-95% SDR, not 100%
- ✅ Remaining variance is usually from numerical jitter
- ✅ Consider infrastructure-level fixes for perfect determinism

## 🎓 Key Insights

The joint comparison leaves the individual contributions of the losses
open. The control token is constant. Actual service reliability requires
testing the serving system under realistic loads.

### Limitations

1. **Illustrative scale**
   - The noise scale is synthetic and the demo uses one initialization.

2. **Requires canonical policy**
   - Must decide what "canonical" means
   - Ambiguous tasks need policy decisions
   - Training can't fix ambiguous labels

3. **Trade-off with diversity**
   - By design, reduces output variety
   - May hurt creative tasks
   - Use control tokens to toggle

## 📚 Further Reading

### Papers
- **Large Margin Deep Networks**: https://arxiv.org/abs/1803.05598
- **DPO**: https://arxiv.org/abs/2305.18290
- **Contrastive Learning**: https://arxiv.org/abs/2002.05709

### Related Topics
- Model calibration
- Preference learning
- Output consistency in production
- Behavioral cloning for LLMs

## 🤝 Contributing

To extend this work:

1. **More tasks**: Add diverse tasks beyond arithmetic
2. **Larger models**: Test on GPT-2 large, GPT-3 scale
3. **Real data**: Evaluate on production datasets
4. **More metrics**: Add BERTScore, semantic similarity
5. **Ablations**: Systematic study of each component

## 📝 Citation

If you use this code or approach, please cite the original formulation from the document.

## ⚡ Quick Reference Card

```bash
# Quick proof of concept
python quick_start.py

# Full experiment with plots
python deterministic_training_demo.py

# Interactive exploration
jupyter notebook deterministic_training.ipynb

# Production setup
# See advanced_extensions.py for usage
```

**Core hyperparameters:**
- margin_gamma = 2.0 (margin requirement)
- margin_weight = 0.3 (loss weight)
- contrastive_weight = 0.5 (negative weight)

**Key metrics:**
- SDR (Sequence Determinism Rate): % identical outputs
- Min margin: Safety buffer in logits
- Diversity in the full demo: mean pairwise edit distance

---

**Questions?** Check README.md for detailed setup or open an issue!
