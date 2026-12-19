# Does Script Matter? Cross-Script Factual Consistency in Urdu

CS 5316 NLP Theory and Applications, Fall 2026. Group 25: Ayaan (27100308), Fazal Rehman (27100294), Mirza Asad Ullah (27100349).

Language models often rank the answers to the same factual question differently in different languages. We keep the language fixed (Urdu) and change only the script: Perso-Arabic, Devanagari and Roman. We then measure how much the model's ranking of the candidate answers changes. The project extends [Qi et al., EMNLP 2023](https://doi.org/10.18653/v1/2023.emnlp-main.658), who introduced the RankC metric and the BMLAMA dataset.

The full paper is in `report/final/main.tex`.

## Main results

Five models, 3,036 facts. RankC differences are in percentage points, after correcting for token count.

| | BLOOM-560M | BLOOM-3B | BLOOM-7.1B | XGLM-7.5B | Qwen2.5-7B |
|---|---|---|---|---|---|
| RankC, original Urdu vs. the same prompts reworded* | 75.2 | 73.3 | 73.2 | 63.4 | 62.7 |
| RankC, original Urdu vs. Devanagari* | 28.1 | 26.6 | 26.3 | 27.1 | 34.8 |
| RankC, original Urdu vs. Roman* | 20.1 | 17.9 | 18.6 | 19.8 | 32.4 |
| Agreement with English: Roman minus original Urdu | +12.3 | +10.6 | +10.2 | +0.7 | +0.6 |
| Agreement with English: phonetic minus customary Roman | -14.4 | -12.3 | -13.8 | -9.2 | -11.2 |

\* On the 2,888 facts that have a reworded prompt. Random rankings score 16.8 on these facts.

- Changing the script changes rankings far more than rewording the prompt.
- Roman Urdu looks closer to English under the standard scoring rule, but much of that comes from token count.
- English-like spelling raises agreement with English in every model.

## Method in brief

1. **Convert the script.** One lexicon of 1,007 Urdu word forms gives each word a fixed Roman and Devanagari spelling. Row order, candidate order and the correct answer stay the same.
2. **Build the conditions.** `ur` (original), `ur_deva` (Devanagari), `ur_roman` (customary Roman), `ur_roman_p` (phonetic Roman, a control that removes English-like spelling), plus natural Hindi and English.
3. **Score each candidate.** We compare the mean, sum and candidate-mean rules with a *calibrated* rule that removes the part of the loss explained by token count.
4. **Compare rankings** with RankC, a rewording baseline, and candidate pairs of equal token length. Intervals are bootstrapped over relations.

## Repository layout

| Path | Contents |
|---|---|
| `data/BMLAMA17/`, `data/BMLAMA53/` | Original data from Qi et al. (licence: `data/LICENSE-BMLAMA`) |
| `data/transliterated/` | Our lexicon and the first version of the converted data |
| `data/v2/` | Corrected Roman versions and the reworded prompts, used in the final report |
| `data/wrong_links_en_ur.tsv` | 31 wrong English-Urdu entity pairs found in BMLAMA-53 |
| `src/` | Conversion, scoring and analysis code |
| `modal_run.py`, `modal_tokens.py` | Cloud runs for scoring (GPU) and tokenizer statistics (CPU) |
| `kaggle_full_run.ipynb` | Earlier BLOOM-560M and 3B run, used to check the final scorer |
| `results/modal/` | Saved scores and analysis results for the five models |
| `reference_code/` | Scripts from the original authors' repository |
| `report/` | LaTeX source of the reports |

## Reproduce the results

The saved scores are included, so the analysis runs on a normal computer without a GPU. It needs Python 3.10 or newer and NumPy. Run everything from the repository root. On Windows PowerShell, first run `$env:PYTHONUTF8 = "1"`.

```bash
pip install numpy

# for each model tag: b560m, b3b, b7b, xglm, qwen
python src/final_numbers.py b560m              # accuracy, RankC and differences for all scoring rules
python src/length_control.py modal/b560m_ v2   # calibrated rule and equal-length pairs
python src/ceiling.py modal/b560m_             # rewording baseline
python src/judge_sensitivity.py b560m          # main effects without facts flagged by the LLM judges

python src/check_final_report.py               # compares the report's result tables and figure with the results
```

To rebuild the data and score the models again (optional, needs a [Modal](https://modal.com) account and uses paid GPU time):

```bash
python src/build_scripts.py          # first version of the conversion
python src/build_v2.py               # corrected version and reworded prompts

pip install modal
python -m modal setup
python -m modal run modal_run.py     # five models on one H100; skips files already in results/modal
python -m modal run modal_tokens.py  # tokens per word and subword overlap (CPU)
```

Each `.npz` file has one row per fact and candidate: fact index, candidate index, total loss, token count, candidate loss, candidate token count, mean loss.

## Limitations

- Conversion quality was checked by two LLM judges on a sample (87% and 96% of 381 judgments accepted), not by human annotators. Removing every fact with a flagged, uncorrected item leaves 1,871 facts and changes the main effects by at most 1.5 points (`src/judge_sensitivity.py`). The reworded Urdu prompts were checked separately by one author, on one example per relation: same meaning, acceptable but slightly stiff Urdu.
- Accuracy in original and Devanagari Urdu is close to chance in the BLOOM models.
- BLOOM-7.1B reproduces the published English accuracy within 0.8 points but is 2.7 points low in French. The cause is unknown.

## Credits

Dataset, RankC and reference code: J. Qi, R. Fernández and A. Bisazza, [Cross-Lingual-Consistency](https://github.com/Betswish/Cross-Lingual-Consistency). AI tools assisted with the code, the first draft of the lexicon, the reworded prompts, the data audit and the writing.
