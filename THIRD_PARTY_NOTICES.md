# Third-Party Notices

This repository adapts and redistributes source code from the projects listed below. Their
original licence terms continue to apply to the corresponding files, independently of the
MIT licence covering our own contributions (see [LICENSE](LICENSE)).

---

## 1. DyGLib

- **Source:** https://github.com/yule-BUAA/DyGLib
- **Licence:** MIT
- **Paper:** Yu, L., Sun, L., Du, B., Lv, W. *Towards Better Dynamic Graph Learning: New
  Architecture and Unified Library.* NeurIPS 2023.

The benchmark harness, data loaders, evaluation protocol and the following baseline model
implementations originate from DyGLib:

```
models/TGAT.py          models/CAWN.py         models/TCL.py
models/GraphMixer.py    models/DyGFormer.py    models/EdgeBank.py
models/MemoryModel.py   models/modules.py      (JODIE / DyRep / TGN)
utils/DataLoader.py     utils/EarlyStopping.py utils/metrics.py
utils/utils.py          utils/load_configs.py
train_link_prediction.py    evaluate_link_prediction.py
train_node_classification.py evaluate_node_classification.py
preprocess_data/
```

Several of these files have been modified by us; see
[README §Relationship to prior codebases](README.md#relationship-to-prior-codebases).

### DyGLib licence (reproduced in full as required by the MIT terms)

```
MIT License

Copyright (c) 2023 Yu Le

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. DyG-Mamba

- **Source:** https://github.com/Clearloveyuan/DyG-Mamba
- **Licence:** **not specified by the upstream authors**
- **Paper:** Li, D. et al. *DyG-Mamba: Continuous State Space Modeling on Dynamic Graphs.*
  2024.

Our work started from the DyG-Mamba codebase, which is itself derived from DyGLib. Files
originating specifically with DyG-Mamba (rather than inherited from DyGLib) are:

```
models/DyGMamba.py
models/mamba_simple.py
```

> **Note.** At the time of writing, the DyG-Mamba repository does not include a licence
> file, so the terms under which these two files may be redistributed are not stated. We
> reproduce them here solely for research reproducibility and attribute them to their
> authors. Anyone intending to reuse these two files should contact the DyG-Mamba authors
> directly. Removing them does not affect DyGLA: they are required only to *train* the
> DyG-Mamba baseline, and the baseline numbers reported in our paper are quoted from the
> DyG-Mamba publication rather than re-run here.

---

## 3. Temporal Graph Benchmark (TGB)

- **Source:** https://github.com/shenyangHuang/TGB — https://tgb.complexdatalab.com
- **Paper:** Huang, S. et al. *Temporal Graph Benchmark for Machine Learning on Temporal
  Graphs.* NeurIPS 2023 Datasets and Benchmarks.

TGB datasets and evaluation code are obtained through the `py-tgb` package and are governed
by their own licence terms. They are not redistributed in this repository.

---

## 4. Datasets

The dynamic graph benchmark datasets (Wikipedia, Reddit, MOOC, LastFM, Enron, SocialEvo,
UCI, CanParl, USLegis, UNTrade, UNVote, Contact) are redistributed by neither this repository
nor DyGLib; they retain their original sources and terms. See
[REPRODUCIBILITY.md §1.1](REPRODUCIBILITY.md) for retrieval instructions.
