# Quick Start Guide for Beginners

## 🚀 Get Running in 5 Minutes

This guide shows you exactly how to run the retrieval comparison pipeline on Windows, Mac, or Linux.

---

## Step 1: Install Python

If you don't have Python installed:

**Windows:**
- Download from https://www.python.org/downloads/
- During installation, **CHECK the box** for "Add Python to PATH"
- Click Install

**Mac/Linux:**
```bash
# Mac with Homebrew
brew install python3

# Linux (Ubuntu/Debian)
sudo apt update && sudo apt install python3 python3-pip
```

Verify installation:
```bash
python --version
# Should show: Python 3.8.0 or higher
```

---

## Step 2: Navigate to the Project Folder

```bash
# Change to the project directory
cd retrieval_comparison_demo

# Verify you see these files:
# - comparison_pipeline.py (main script)
# - requirements.txt (dependencies)
# - README.md (documentation)
```

---

## Step 3: Install Dependencies

**Option A: Regular Python (Recommended for beginners)**

```bash
# Windows, Mac, or Linux
pip install -r requirements.txt
```

**Option B: Using Conda (if you have Anaconda installed)**

```bash
conda create -n retrieval_demo python=3.10
conda activate retrieval_demo
pip install -r requirements.txt
```

**What this does:**
- Downloads PyTorch (neural network library)
- Downloads Transformers (HuggingFace models)
- Downloads Matplotlib (for charts)
- Installs them on your computer

**First run warning:** This takes ~5-10 minutes depending on internet speed. Only happens once.

---

## Step 4: Run the Pipeline

```bash
# Run the main script
python comparison_pipeline.py
```

**What happens next:**

1. **Dataset Created** (instant)
   - 5 Q&A pairs prepared

2. **Model Loading** (2-3 minutes first time)
   - Downloads GPT-2 model (~500MB)
   - Cached locally for future runs

3. **Processing** (3-5 minutes)
   - Generates answers using 3 methods
   - Tests on each Q&A pair

4. **Results** (instant)
   - Displays accuracy for each method
   - Shows improvement percentage
   - Creates two output files:
     - `results.json` - detailed results
     - `performance_comparison.png` - bar chart

---

## 📊 Understanding the Output

### Console Output

```
======================================================================
RETRIEVAL COMPARISON PIPELINE
======================================================================

[1/5] Creating dummy dataset...
✓ Created dataset with 5 examples

[2/5] Loading text generation model (gpt2)...
✓ Model loaded successfully

[3/5] Running all three methods on dataset...
✓ Processed all 5 examples

[4/5] Evaluating results...

Accuracy Results:
  • Baseline:              40.00%
  • Prompt Engineering:    60.00%
  • Filtered + Prompt:     80.00%

  Improvement (Filtered vs Baseline): +40.00%

[5/5] Saving results and creating visualization...
✓ Results saved to results.json
✓ Chart saved to performance_comparison.png

======================================================================
PIPELINE COMPLETE ✓
======================================================================
```

### Generated Files

**`results.json`** - Your results in JSON format
```json
[
  {"method": "baseline", "accuracy": 0.4},
  {"method": "prompt_engineering", "accuracy": 0.6},
  {"method": "filtered_prompt", "accuracy": 0.8}
]
```

**`performance_comparison.png`** - Bar chart showing results visually

---

## 🔧 Troubleshooting

### "Python command not found"
- Python not installed → Download from python.org
- Python not in PATH → Reinstall and check "Add to PATH"

### "pip: command not found"
- Missing pip → Comes with Python. Reinstall Python.

### "No module named 'transformers'"
- Dependencies not installed → Run: `pip install -r requirements.txt`

### "CUDA out of memory"
- GPU too small → Script automatically uses CPU (slower but works)
- Close other GPU applications

### "Downloading model... (stuck)"
- Internet connection lost → Check WiFi/network
- Restart download: Delete `~/.cache/huggingface` folder and rerun

### "matplotlib plot doesn't display"
- On Linux → May show no window. Check current folder for `performance_comparison.png`

---

## 🎓 What Each Method Does

### Method 1: Baseline
```
Full Context + Question → Model → Answer
```
Simple approach. Model reads everything.

### Method 2: Prompt Engineering
```
Full Context + Question + Guidance → Model → Better Answer
```
Prompts model to think step-by-step.

### Method 3: Filtered + Prompt
```
Filter Context → Relevant Chunks + Question + Guidance → Model → Best Answer
```
Removes irrelevant information first, then applies guidance.

---

## 📝 Example Output Explained

If your output shows:
- Baseline: 40%
- Prompt Engineering: 60%
- Filtered + Prompt: 80%

**Interpretation:**
- Baseline got 2 out of 5 correct
- Prompt Engineering got 3 out of 5 correct
- Filtered + Prompt got 4 out of 5 correct (best!)

**The insight:**
- Filtering reduces noise → better focus
- Prompting guides reasoning → better responses
- Combined = most effective

---

## 🎯 Next Steps

### Customize the Dataset
Open `comparison_pipeline.py` and find `create_dummy_dataset()`:

```python
def create_dummy_dataset():
    dataset = [
        {
            "context": "YOUR TEXT HERE",
            "question": "YOUR QUESTION HERE?",
            "answer": "expected answer"
        }
    ]
    return dataset
```

Add more Q&A pairs and rerun!

### Try Different Models
In `main()` function, change:
```python
# From
generator = pipeline("text-generation", model="gpt2")

# To (smaller, faster)
generator = pipeline("text-generation", model="distilgpt2")
```

### Adjust Context Filtering
In `run_filtered_prompt()`, change the `k` parameter:
```python
# Keep top 3 chunks instead of 2
run_filtered_prompt(generator, context, question, k=3)
```

---

## 💡 Key Concepts Explained

### Context Filtering
**What:** Breaking long text into chunks and picking relevant ones
**Why:** Reduces noise, helps model focus on important info
**How:** Compares words in chunk with words in question

### Prompt Engineering
**What:** Asking the model in a better way
**Why:** Structured instructions → structured thinking
**How:** Clear steps in the prompt guide the answer

### Evaluation
**What:** Checking if the answer is correct
**Why:** See which method works best
**How:** Check if expected answer appears in generated answer

---

## 🚀 Tips for Best Results

✓ Run on a computer with 8GB+ RAM  
✓ Keep internet stable during first model download  
✓ Close heavy applications (browsers, games) while running  
✓ Be patient during [3/5] Processing - this is normal  
✓ First run is slowest; subsequent runs are faster (10-15 seconds)  

---

## 📚 Learning Resources

After understanding this project, explore:
- HuggingFace Transformers Docs: https://huggingface.co/docs/transformers
- Prompt Engineering Guide: https://github.com/dair-ai/Prompt-Engineering-Guide
- PyTorch Basics: https://pytorch.org/tutorials/

---

## ❓ Common Questions

**Q: Do I need a GPU?**
A: No. GPU is optional and speeds things up. CPU works fine.

**Q: How long does first run take?**
A: 5-10 minutes (mostly for model download). Later runs: 10-15 seconds.

**Q: Can I use my own data?**
A: Yes! Edit `create_dummy_dataset()` with your Q&A pairs.

**Q: What if I get different results?**
A: Normal! Model generation has randomness. Results vary slightly.

**Q: Can I run this in Google Colab?**
A: Yes! Upload the files to Colab and run there (free GPU).

**Q: Why not get 100% accuracy?**
A: GPT-2 is a small model. Larger models (GPT-3.5, LLaMA) would perform better.

---

## ✨ Summary

You just implemented:
1. **Context Filtering** - Select relevant information
2. **Prompt Engineering** - Guide model thinking
3. **Evaluation** - Compare results
4. **Visualization** - Display findings

**Congratulations!** You've built a complete ML pipeline. 🎉

---

**Need Help?** Check README.md for detailed documentation or review the comments in comparison_pipeline.py.
