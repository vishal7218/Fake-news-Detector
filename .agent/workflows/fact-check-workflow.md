---
description: How to run the real-time news fact-checking workflow
---
// turbo-all
# Real-Time Fact-Checking Workflow

This workflow executes an end-to-end factual verification of a news claim using NLP expansion and web search.

## Steps

1. Paste the news claim or sentence into the **Fake News Detector** dashboard.
2. The system triggers the **NLP Expansion** module to elaborate the sentence into a context-rich paragraph.
3. The system performs a powerful web search via **SerpApi** using the expanded context.
4. The **Comparison Engine** analyzes search results against the input claim.
5. Review the final "True" or "Fake" verdict and the supporting evidence in the UI.

## Local Execution (API)
You can also run a direct check via the terminal:

```powershell
# Replace with your actual claim
$claim = "The Earth is flat"
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{`"text`": `"$claim`"}"
```
