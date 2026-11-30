# Label-Coverage-Aware Client Selection

English CS260D research presentation with 10 main slides and 5 Q&A slides.

- [PowerPoint](label-coverage-presentation.pptx) has editable text, diagrams, and tables, plus speaker notes.
- [Projection PDF](label-coverage-presentation.pdf) has one page per slide.
- [Reveal.js deck](slides/index.html) is the browser version. All presentation assets are local.

## Present

Open the PowerPoint in Presenter View, or serve the browser version from this directory.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory slides
```

Open [the local deck](http://127.0.0.1:8000/) in Chrome. Use the arrow keys to advance, **S** for the presenter window, and **Esc** for the overview. The score on slide 5 is revealed on one advance. The PowerPoint and PDF show both scores on the same slide. Stop at slide 10 for Q&A.

| Section | Slides | Time |
|---|---:|---:|
| Define the problem and related work | 1–3 | 2:25 |
| Propose the method and hypotheses | 4–6 | 3:00 |
| Conduct experiments | 7 | 0:55 |
| Analyze the results | 8–9 | 1:55 |
| Plan next steps | 10 | 0:45 |
| Q&A | 11–15 | As needed |

## Figures and evidence

The label timeline, client counts, selection example, round flow, and matched-exposure schedules are original illustrations. The full-grid results table uses [table1.csv](../baseline_experiment_fedemd/core_analysis/table1.csv). The hypothesis comparison and the per-dataset breakdown use [matched_configurations.csv](../baseline_experiment_fedemd/core_analysis/matched_configurations.csv). The analysis compares three-seed setting means descriptively.

- [Method and experiment protocol](../label_coverage_experiment/REPRODUCE.md)
- [Full-grid experiment summary](../baseline_experiment_fedemd/core_analysis/summary_table_all.md)
- [FedEMD calibration](../baseline_experiment_fedemd/calibration/beta_lock.json)
- [Fed-CBS, ICML 2023](https://proceedings.mlr.press/v202/zhang23y.html)
- [Disentangling Federated Learning Heterogeneity, AISTATS 2026](https://proceedings.mlr.press/v300/zeng26b.html)

## Rebuild

Install `python-pptx` in a Python 3.10+ environment and run `python build_deck.py` from this directory. The script rebuilds the HTML and PPTX from the shared slide content and committed CSVs. To rebuild the projection PDF, export the PPTX in PowerPoint or LibreOffice using one slide per page. The layout and speaker-note workflow are adapted from [explain-with-slides](https://github.com/allenwang2333/pi-arsenal/tree/main/skills/explain-with-slides). The browser ships with reveal.js 6.0.2 and the accompanying license in `slides/vendor/`.
