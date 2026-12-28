# Deterministic Training Experiment

This experiment tests whether SFT with margin loss and contrastive negatives improves output determinism in language models.

## What This Shows

We train two small GPT-2 models on a synthetic task:
- **Baseline**: Standard cross-entropy (CE) loss only
- **Enhanced**: CE + large-margin loss + contrastive negatives

Then we evaluate both models on determinism metrics:
- **SDR (Sequence Determinism Rate)**: share of unordered pairs with identical decoded text
- **First-flip position**: Shared character prefix length, including the full length if identical
- **Min logit margin**: Minimum unperturbed top-two gap along the generated continuation
- **Diversity@K**: Average edit distance across K re-decodes

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the experiment (takes ~10-15 minutes on GPU, longer on CPU)
python deterministic_training_demo.py
```

## What Happens

### 1. Data Generation
Creates a synthetic arithmetic task:
- Input: "What is X + Y?"
- Canonical output: "The answer is Z." (consistent phrasing)
- Paraphrases: "That would be Z.", "You get Z.", etc. (used as contrastive negatives)

This mimics real-world scenarios where multiple phrasings are valid but you want consistent output.

### 2. Training
Trains two models:

**Baseline**: 
```
L = L_CE(y* | x)
```

**Enhanced**:
```
L = L_CE(y* | x) + λ₁·L_margin + λ₂·L_contrastive
```

Where:
- **L_margin**: Ensures canonical token beats runner-up by margin γ
- **L_contrastive**: Pushes down valid but non-canonical paraphrases

### 3. Evaluation
The models start with identical weights and see the same shuffled batches.
We reserve sums 95 through 104 for ten test prompts, one per sum. Each
prompt gets ten greedy runs. We add independent Gaussian noise with standard
deviation 0.01 to each token score before choosing a token. Both arms use
the same random stream for each prompt and run. This is a synthetic stress
test. Its scale has no calibration to serving hardware.

Agreement counts matching pairs among 45 pairs per prompt. Summaries
weight prompts equally. Exact answer accuracy accepts any of the eight
templates with the correct numbers after trimming whitespace. A model
that always gives the same wrong answer can score 100% agreement.

### 4. Visualization
The script saves determinism_comparison.png in the working directory.
It reports raw changes, including when the baseline is zero. The repository
contains no measured effect size or estimate of uncertainty across training seeds.

Run the offline component checks with `python -m unittest -v test_demo`.

## Architecture Details

### DeterministicTrainer
Implements three loss components:

1. **Cross-entropy**: Standard language modeling
2. **Margin loss**: 
   ```
   L_margin = mean_t max(0, γ - (ℓ_y* - max_{k≠y*} ℓ_k))
   ```
   Penalizes small gaps between canonical and runner-up tokens

3. **Contrastive loss**:
   ```
   L_rank = log(1 + exp(s(x, ỹ) - s(x, y*)))
   ```
   Ranks complete responses by summed log probability, which can favor shorter answers

### DeterminismEvaluator
Measures:
- **SDR**: Fraction of matching pairs across K decoded strings
- **First-flip**: Earliest divergence point in character sequences
- **Logit margin**: min(top_logit - second_logit) over output predictions, including a generated end token
- **Diversity**: Average Levenshtein distance between output pairs

## Customization

### Adjust hyperparameters:
```python
trainer = DeterministicTrainer(
    model=model,
    tokenizer=tokenizer,
    margin_gamma=2.0,        # Margin requirement (higher = more aggressive)
    margin_weight=0.3,       # Weight on margin loss
    contrastive_weight=0.5,  # Weight on contrastive loss
)
```

### Use your own data:
Replace `CanonicalDataset` with your task:
```python
class MyDataset(Dataset):
    def __init__(self, tokenizer):
        self.examples = [
            {
                'input': 'Your prompt',
                'canonical': 'Canonical response',
                'paraphrases': ['Alt 1', 'Alt 2', ...],
            },
            ...
        ]
```

### Test different model sizes:
```python
config = GPT2Config.from_pretrained('gpt2')
config.n_layer = 8  # More layers
config.n_embd = 512  # Larger hidden size
```

## Interpretation

Both arms always use the control token. This experiment compares the
combined loss with cross-entropy alone. It cannot separate the two additions,
test a control-token switch or establish production reliability. The quick
script compares only the margin term on one prompt. The FIXED script uses
modal frequency under sampling. The guaranteed demo changes training
templates as well as the loss. Their scores answer different questions.

## References

- Large Margin Deep Networks: https://arxiv.org/abs/1803.05598
- DPO: https://arxiv.org/abs/2305.18290
- Contrastive Learning: https://arxiv.org/abs/2002.05709

## Troubleshooting

**OOM errors**: Reduce `batch_size` or model size
**Slow training**: Use smaller `num_samples` or fewer `num_epochs`
**No GPU**: Works on CPU but slower (expect 30+ minutes)
**Low improvements**: Try increasing `margin_gamma` or `contrastive_weight`
