# Do Treasury Yields React to Tone or Semantic Novelty?

**Incremental explanatory power of FOMC statement tone and semantic novelty**

DATASCI 507 final project, University of Michigan, Fall 2026

**Report:** [`Final_Project.pdf`](Final_Project.pdf) (IEEE conference format, 5 pages)

## Question

On days when the Federal Open Market Committee (FOMC) releases a statement, the policy-rate decision is usually expected by markets in advance. Does the *wording* of the statement help explain the Treasury yield reaction beyond the decision itself?

Two text measures answer two separate questions:

| Model | Outcome | Text measure | Source |
|---|---|---|---|
| Direction | change in the 2-year yield (bp) | change in **tone** (hawkish minus dovish) | `roberta-base` fine-tuned on the hawkish/dovish sentences of Shah, Paturi and Chava (ACL 2023) |
| Magnitude | absolute change in the 2-year yield (bp) | **semantic novelty** relative to the previous statement | Hugging Face `sentence-transformers/all-MiniLM-L6-v2`, with TF-IDF as a baseline |

Both models control for the announced rate change, Summary of Economic Projections (SEP) days and the zero lower bound (ZLB). Inference uses HC3 robust standard errors and a pairs bootstrap; an out-of-sample check uses a time-ordered split.

## Main results (202 statements, 2000-2025)

- **The announced rate change explains almost none of the direction of the 2-year yield move** on statement days: in the baseline model with the SEP and ZLB controls, its coefficient is 0.005 bp per bp (p = 0.90) and R² = 0.012, consistent with markets pricing in most decisions in advance.
- **Tone:** a one-standard-deviation more hawkish shift is associated with a 0.44 bp higher 2-year yield, but this is not statistically significant (HC3 p = 0.42; bootstrap 95% CI [-0.48, 1.54]). In the ZLB subsample the effect is larger, 2.32 bp (HC3 p = 0.055; bootstrap CI [0.35, 4.86]), but in a pooled model the ZLB x tone interaction is only marginally significant (2.40 bp, p = 0.074), and this is one of twelve robustness specifications, so it is treated as suggestive.
- **Novelty:** transformer-based semantic novelty is not significant (0.45 bp per SD, p = 0.17), while **TF-IDF lexical novelty is** (0.78 bp per SD, p = 0.020; bootstrap CI [0.13, 1.48]). The estimate is similar without 2020 (0.73 bp, p = 0.047) and with scheduled statements only (0.67 bp, p = 0.058), but weaker for the 10-year yield (0.54 bp, p = 0.26). Because four novelty measures are tested, this is moderate evidence rather than a firm finding (it does not pass a Bonferroni threshold of 0.0125). With both in one model, the transformer measure shows no clear explanatory power beyond TF-IDF.
- **Out of sample** (trained on 2000-2017, tested on 2017-2025), adding TF-IDF novelty, with its vocabulary and weights fitted on training-period statements only, lowers the mean absolute error of the magnitude model from 3.78 to 3.48 bp (3.50 bp if TF-IDF is fitted on all statements); transformer novelty lowers it to 3.69 bp; tone barely changes the direction model.

Daily yields include other news from the same day, so all results are associations on announcement days, not causal effects. The tone classifier and the pretrained models use text from after many sample dates, so the out-of-sample check is retrospective, not a real-time forecast.

## Repository structure

```
Final_Project.pdf          the report (IEEE conference format)
01_build_dataset.ipynb     load statements, fix dates and encoding, remove non-statement documents
02_tone_classifier.ipynb   fine-tune roberta-base for hawkish/dovish/neutral sentences (weighted F1 0.669)
03_text_features.ipynb     semantic novelty, TF-IDF novelty, tone, each also without rate-decision sentences
04_market_data.ipynb       FRED yields and policy rate, rate decisions, SEP/ZLB/unscheduled flags
05_models.ipynb            direction and magnitude models, bootstrap, robustness, out-of-sample test
data/                      raw and processed data (see "Data" below)
results/                   tables and JSON summaries used in the report
figures/                   figures used in the report
requirements.txt
```

## How to run

1. Clone the repository, move into this folder and install the packages (tested with Python 3.14):

   ```
   git clone https://github.com/fangheng-2026/stats507.git
   cd stats507/final_project
   pip install -r requirements.txt
   ```

   Jupyter is not in `requirements.txt`; install it with `pip install jupyterlab` if needed. The notebooks use paths relative to `final_project/`, so start Jupyter from this folder.
2. Run the notebooks **in order**, 01 to 05 ("Run All" in each). Notebook 02 does not retrain the classifier by default; it shows the saved metrics from `results/tone_classifier_metrics.json`.

All downloaded inputs are saved under `data/` on the first run, so later runs give the same numbers. The repository already includes these files, so the notebooks run without downloading anything except the two Hugging Face models (`roberta-base` and `all-MiniLM-L6-v2`).

**The fine-tuned tone model is not in the repository** (about 500 MB). It is only needed to recompute the saved sentence-level tone file `data/sentence_tone_fomc_tone_roberta.csv`. To retrain it:

1. In `02_tone_classifier.ipynb`, set `RETRAIN = True` and run the notebook. It trains the model on the three published splits (about 10-30 minutes on an Apple Silicon laptop) and saves it to `models/fomc_tone_roberta/`.
2. Delete `data/sentence_tone_fomc_tone_roberta.csv`; otherwise notebook 03 keeps using the saved probabilities instead of the new model.
3. Run notebooks 03 to 05 again.

Fine-tuning on a GPU is not deterministic, so a retrained model can give slightly different tone values.

## Data

| Data | Source | License / terms |
|---|---|---|
| FOMC statements (206 records, 2000-2025) | Hugging Face dataset `fishie-lee/fomc-statements` | MIT |
| Hawkish/dovish labelled sentences (2,379) | GitHub `gtfintechlab/fomc-hawkish-dovish` (Shah, Paturi and Chava, 2023) | CC BY-NC 4.0 |
| 2-year and 10-year Treasury yields (`DGS2`, `DGS10`) | FRED, Federal Reserve Bank of St. Louis | public |
| Federal funds target rate and range (`DFEDTAR`, `DFEDTARU`, `DFEDTARL`) | FRED | public |

Data-quality steps (details in `results/data_quality.json`): one misdated record corrected (2007-06-18 to 2007-06-28), garbled characters repaired in 44 records, web-page headers, footers and voting lists removed, and two documents that are not post-meeting statements dropped. The source dataset includes the 2020 unscheduled statements but not the 2001 and 2008 intermeeting statements.

## Use of generative AI

Following the University of Michigan GenAI guidelines, LLM assistants (Claude and ChatGPT) were used to discuss the research design, explain unfamiliar methods and library functions, draft and debug code, and review the writing. All code was run and checked by the author, every number in the report comes from these notebooks, and every reference was checked against its publisher or official page.
