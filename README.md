# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## Hugging Face Hub model URL

`https://huggingface.co/AmerAlmajali/m7-app-review-sentiment`

## Reproducibility command

```bash
cp .env.example .env       # set MODEL_HUB_ID=AmerAlmajali/m7-app-review-sentiment
pip install -r requirements.txt
make apply                 # produces predictions.csv with 1,033 rows
```

## What the model was trained on and why we're applying it here

The model is a DistilBERT checkpoint fine-tuned on app-store consumer reviews for three-class sentiment classification: **negative**, **neutral**, and **positive**. Training data consisted of short, first-person, colloquial review text — typically one to three sentences of opinionated consumer feedback about mobile applications. That register is emotionally direct, structurally simple, and heavily loaded with explicit sentiment words such as "great," "terrible," "crashes," and "love."

This integration task applies that model to 1,033 tech and entertainment news articles from CNN and partner outlets. News articles are formal, third-person, and informational — they describe events, quote sources, and report facts rather than express personal opinions. The goal is to observe where the app-review model generalizes to this new domain and where it breaks down, surfacing the engineering question that Week B revisits explicitly: how much does domain mismatch hurt, and is fine-tuning on in-domain data worth the cost?

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
