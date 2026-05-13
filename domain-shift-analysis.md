# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The model was applied to all 1,033 tech/entertainment news articles. Label counts:

| Label      | Count |
|------------|-------|
| `positive` | 224   |
| `neutral`  | 344   |
| `negative` | 465   |

The distribution skews heavily negative (45.0%), which is the first clear sign of domain shift. A balanced news corpus would not be expected to lean this strongly toward negative sentiment. The most likely cause is that the model learned, during app-review training, to associate complaint-register vocabulary — words like "arrested," "canceled," "died," "failed," "scandal" — with the negative class. News articles use exactly this vocabulary in factual, non-evaluative contexts, causing systematic mislabeling of neutral articles that happen to cover conflict, crime, or controversy.

---

## Confidence distribution

Summary statistics on `predicted_probability` — the model's max softmax score for its chosen class — across all 1,033 predictions:

| Metric                             | Value  |
|------------------------------------|--------|
| Mean predicted probability         | 0.604  |
| Median predicted probability       | 0.574  |
| Proportion with probability > 0.90 | 4.0%   |
| Proportion with probability < 0.60 | 56.4%  |

![Confidence distribution histogram](confidence_histogram.png)

The histogram peaks in the 0.45–0.50 range and trails off to the right — the opposite shape of a well-calibrated in-domain model. With three classes the random baseline is 0.33 per class, so a median of 0.574 represents only modest signal above chance for more than half the corpus. This is the canonical signature of out-of-domain inference: the model still commits to a label, but the softmax mass spreads across classes rather than concentrating on one.

Notably, the 4% of predictions above 0.90 are not necessarily the most accurate — as the qualitative examples below show, some of the highest-confidence predictions are demonstrably wrong. This means confidence cannot serve as a reliable quality filter without a labeled in-domain holdout set for calibration.

---

## Five qualitative examples

The five articles below were selected deliberately to expose distinct failure modes rather than to be a random sample of the corpus.

### Example 1

**Article:** NEWS_0114 · **Label:** `negative` · **Probability:** 0.908

> *"The U.S. Postal Service spent more than $792,000 'without justification' on meals and events in one five-month period even as it reported losing $3.8 billion this year…"*

**Interpretation: Reasonable — correct label, but for the wrong reasons.**
The predicted label happens to be correct; this is a critical story about government waste. However, the high confidence almost certainly comes from surface vocabulary ("losing $3.8 billion," "without justification") that mirrors the complaint language of one-star app reviews. The prediction is right coincidentally: if the same facts were reported in a drier, more neutral register, the model would likely output a different label. This pattern — accidental accuracy driven by surface features — does not generalize reliably across the corpus.

---

### Example 2

**Article:** NEWS_0973 · **Label:** `negative` · **Probability:** 0.952

> *"Actor Michael Jai White thinks the negative connotation surrounding the term 'blaxploitation film' is a bunch of jive…"*

**Interpretation: Clearly wrong — high-confidence lexical trigger failure.**
This is a celebrity interview in which an actor defends a film genre he enjoys — the article is broadly neutral to positive in tone. The model fires at near-maximum confidence because the word "negative" appears in the opening sentence. Rather than reading it as a noun phrase used in a metalinguistic context, the classifier treats it as a direct sentiment signal. This exposes a core weakness of models trained on short, explicit-sentiment text: they latch onto individual charged words and fail when those words appear in subordinate clauses, quotations, or discussion of sentiment itself.

---

### Example 3

**Article:** NEWS_0892 · **Label:** `negative` · **Probability:** 0.953

> *"It's a high-tech, high-stakes game of cat-and-mouse… As the Iranian government seeks to shut down opposition sites, Web designers are fighting back."*

**Interpretation: Clearly wrong — high-confidence topical mismatch.**
A human reader would call this article neutral to positive: it profiles digital activists successfully resisting censorship. The model's 0.953 confidence in `negative` is driven by topical vocabulary — "Iranian government," "shut down," "opposition" — that maps to a crisis register the model associates with negative reviews. No confidence threshold fixes this problem because the model is not uncertain; it is confidently wrong. This is the most dangerous failure mode for any downstream system consuming these predictions, since high-confidence errors are the hardest to catch without ground-truth labels.

---

### Example 4

**Article:** NEWS_0005 · **Label:** `neutral` · **Probability:** 0.500

> *"Mat Kearney has every right to be frustrated… As he walks to his tour bus behind an arena in Columbus, Ohio…"*

**Interpretation: Suspicious — near-random confidence, but honest uncertainty.**
This is a soft music profile with no strong evaluative language — genuinely neutral in news terms. The model's 0.500 confidence is effectively a coin flip. Unlike Examples 2 and 3, this is honest uncertainty: the model has no strong training signal for celebrity-profile prose and correctly spreads its probability mass. The label is defensible, but a score of 0.50 communicates nothing useful to a downstream system. In production, predictions in this confidence band — roughly the majority of this corpus — should be routed directly to human review rather than acted upon automatically.

---

### Example 5

**Article:** NEWS_0797 · **Label:** `positive` · **Probability:** 0.901

> *"Chanteuse Whitney Houston is back and she is better than ever! The one-of-a-kind star is happy, healthy and ready for what's next."*

**Interpretation: Reasonable — correct, but exposes systematic style bias.**
The prediction is correct, but only because this excerpt reads like a promotional blurb. Explicit positive adjectives and an exclamation point closely mirror the surface patterns of five-star app reviews, so the model is confident and right. This reveals a systematic bias: the model disproportionately assigns `positive` to news coverage that happens to use marketing-style language, and under-predicts `positive` for substantive positive reporting written in a neutral register. Any aggregate sentiment trend built on these predictions would reflect writing style rather than actual article content.

---

## Engineering judgment

I would not ship this model to production for news-domain sentiment classification. The fundamental problem is not simply that the training domain differs from the deployment domain — it is that the model's confidence scores are systematically miscalibrated, making them useless as a quality signal. With 56% of predictions below 0.60 and a median of 0.574 across a three-class problem, the model is operating near chance for the majority of the corpus. More critically, the 4% of predictions above 0.90 include demonstrably incorrect labels (NEWS_0973, NEWS_0892), which means a high-confidence threshold cannot substitute for actual accuracy. In a brand-monitoring or editorial-triage pipeline this creates a double liability: false negatives on genuinely negative coverage go unreviewed, and false positives on neutral coverage waste analyst time and erode trust in the system. A threshold of 0.80 would retain roughly 25% of predictions as "trusted," but without a labeled news holdout set there is no way to estimate what precision that actually buys. The right remediation is to collect 500–1,000 labeled news articles, fine-tune the existing checkpoint on that sample, and evaluate calibration — not just accuracy — on a held-out news split before setting any production threshold.
