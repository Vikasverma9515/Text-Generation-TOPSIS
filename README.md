# 📘 Text Generation Model Evaluation using TOPSIS
**Author:** Vikas Verma
**Roll Number:** 102303451   
**Course:** Predictive Analysis  

# 1️⃣ Introduction
Text generation is a fundamental task in Natural Language Processing (NLP), where models generate coherent and meaningful text given an input prompt. Different text generation models exhibit varying trade-offs in terms of quality, computational efficiency, and resource usage.

Selecting the most suitable model is therefore a **multi-criteria decision-making problem**.

In this project, the **TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)** method is applied to systematically evaluate and rank multiple text generation models based on experimental results.

---

# 2️⃣ Objectives
The objectives of this project are:
- To evaluate multiple text generation models experimentally
- To compare models using meaningful quantitative and qualitative criteria
- To apply the TOPSIS decision-making method for ranking
- To analyze the impact of **fine-tuning** on text generation performance

---

# 3️⃣ Models Considered
The following models were evaluated to ensure architectural and performance diversity:

```text
|       Model        |              Description                          |
|--------------------|---------------------------------------------------|
| GPT-2              | Baseline autoregressive language model            |
| GPT-Neo 125M       | Larger GPT-style model with improved coherence    |
| DistilGPT-2        | Compressed version of GPT-2 (faster, lightweight) |
| T5-Small           | Encoder–decoder, instruction-based model          |
| GPT-2 (Fine-Tuned) | GPT-2 fine-tuned on domain-specific data          |

```
---

# 4️⃣ Experimental Setup
- **Prompt used:**  
  > *"Climate change is transforming the world by"*
- All models were executed locally using the **HuggingFace Transformers** library.
- Inference time and perplexity were measured experimentally.
- Fine-tuning was performed on a climate change domain-specific dataset.

---

# 5️⃣ Evaluation Criteria
Five criteria were selected for holistic evaluation:

```text
|       Criterion      |    Type   |              Description                     |
|----------------------|-----------|----------------------------------------------|
| Text Quality         | Benefit ↑ | Human-evaluated relevance and fluency (1–10) |
| Perplexity           | Cost ↓    | Model confidence (lower is better)           |
| Inference Time (sec) | Cost ↓    | Time taken to generate text                  |
| Model Size (MB)      | Cost ↓    | Storage and memory requirements              |
| Consistency          | Benefit ↑ | Stability of output across runs (1–10)       |
```
---

# 6️⃣ Criteria Weights
The following weights were assigned based on relative importance:

```text
|  Criterion  | Weight |
|-------------|--------|
| Quality     |  0.30  |
| Perplexity  |  0.25  |
| Time        |  0.15  |
| Size        |  0.10  |
| Consistency |  0.20  |

*(Sum of weights = 1.0)*
```
---

# 7️⃣ Decision Matrix
The experimentally obtained decision matrix is shown below:

```text
|        Model       | Quality | Perplexity |  Time  | Size | Consistency |
|--------------------|---------|------------|--------|------|-------------|
| GPT-2              |   6.5   |   32.45    |  4.85  |  500 |     6.5     |
| GPT-Neo 125M       |   7.5   |   26.78    |  9.73  |  650 |     7.5     |
| DistilGPT-2        |   5.5   |   68.92    |  5.42  |  330 |     5.5     |
| T5-Small           |   4.0   |   55.30    |  0.45  |  240 |     4.0     |
| GPT-2 (Fine-Tuned) |   8.0   |   5.87     |  7.65  |  500 |     8.0     |
```
---

# 8️⃣ TOPSIS Methodology
The TOPSIS method was applied using the following steps:
1. Normalization of the decision matrix
2. Weight assignment to criteria
3. Identification of ideal best and ideal worst solutions
4. Euclidean distance calculation
5. Computation of TOPSIS scores and final ranking

---

# 9️⃣ Results and Ranking
The final ranking obtained after applying the TOPSIS method is shown below.
The results were generated directly from the terminal after executing `topsis.py`.

![TOPSIS Result Screenshot](images/topsis_result.png)

---

# 🔟 Visual Analysis

## 🔹 TOPSIS Score Comparison (Bar Chart)
![TOPSIS Bar Chart](images/topsis_bar.png)

## 🔹 Radar Chart of Model Performance
![Radar Chart](images/radar_chart.png)

---

# 1️⃣1️⃣ Discussion
The results demonstrate that **fine-tuning significantly improves text generation performance**, especially in terms of perplexity, relevance, and consistency. While larger models such as GPT-Neo offer improved coherence, they require greater computational resources. Lightweight models like DistilGPT-2 provide faster inference but suffer from reduced confidence.

---

# 1️⃣2️⃣ Conclusion
Using the TOPSIS multi-criteria decision-making method, the **fine-tuned GPT-2 model** achieved the highest overall rank. This confirms that lightweight domain-specific fine-tuning can outperform larger pre-trained models when evaluated holistically across multiple criteria.

---

# 1️⃣3️⃣ Tools and Technologies
- Python
- HuggingFace Transformers
- PyTorch
- NumPy, Pandas
- Matplotlib

---

# 1️⃣4️⃣ How to Run
```bash
pip install torch transformers numpy pandas matplotlib datasets
python train_gpt2.py         # Fine-tune GPT-2
python generate_text.py      # Generate text with GPT-2
python generate_gptneo.py    # Generate text with GPT-Neo
python generate_distilgpt2.py # Generate text with DistilGPT-2
python generate_t5.py        # Generate text with T5
python generate_finetuned.py # Generate text with fine-tuned model
python perplexity.py         # Calculate perplexity
python topsis.py             # Run TOPSIS analysis
python graphs.py             # Generate visualizations
```
