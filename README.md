# Wilson gap verifier

How many digits of a spectral gap survive when a calculation drops states? This release checks 17 calculations for the Wilson transfer operator on finite, open SU(2) lattices. It includes the input vectors, a Python verifier, comparison data and 13 tests. See the [interactive results](https://benxuket.com/) or the [research note](https://benxuket.com/research.html).

## Reproduce the results

Extract all files. From the directory containing this README, use Python 3.11 or later. The verifier uses the standard library and runs offline on a CPU. For Windows, substitute `py -3` for `python` if necessary.

```sh
python -I -B integrity.py
python -I -B verify.py --quick
python -I -B tests/checks.py
python -I -B verify.py --jobs 3
```

The first command checks the file manifest. The quick run covers four small cases. The last command replays all 17 cases, including the slower 3,868-state example. Use one worker by omitting `--jobs 3`. A successful replay means that recomputing the bounds from the stored witnesses reproduced the decimal endpoints. It does not establish the mathematical validity of every step.

## What to look for

| Open patch | Couplings | Retained states | Result |
| --- | --- | ---: | --- |
| 2 × 3 | Both 2 | 1,718 | Full gap interval has width about 0.0004901 |
| 3 × 3 | Both 2 | 273 and 977 | Two finite estimates differ by more than 0.02579. Both full bounds are inconclusive |
| 3 × 3 | Both 2 | 3,868 | Full gap interval has width about 3.44 |

Fifteen records enclose a positive gap. The other two deliberately print `INCONCLUSIVE`. They illustrate how a small numerical error for a finite matrix can coexist with substantial error from omitted states. They do not imply a zero gap.

To inspect the two inconclusive cases independently, run

```sh
python -I -B verify.py certificates/grid3_fail_a.json certificates/grid3_fail_b.json
```

[results.csv](evidence/results.csv) uses the certificate filename without its extension as the case ID. The columns ending in `_lo` and `_hi` give interval endpoints. The prefixes `truncated`, `norm` and `full` distinguish the finite calculation, the global norm estimate and the refined bound. Blank endpoints mean that the method could not establish a positive full lower bound. The spatial-zero case is a calibration check.

## Scope and attribution

[Method](METHOD.md) describes the basis, rounding and omitted-state estimates. The included checks cover finite examples, including small instances using independently computed quantities and tests of modified input. This is a research prototype with AI-assisted code development. It has not undergone independent peer review. The calculations concern finite lattices at fixed spacing. They do not establish a continuum or infinite-volume mass gap. The package replays existing witnesses and omits the candidate generator.

## Citation

Pan, C. (2026). *Wilson gap verifier* (Version 1.0.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25570758](https://doi.org/10.5281/zenodo.25570758)

The [Zenodo archive](https://zenodo.org/records/25570758) preserves the original ZIP for all 17 cases. [Citation metadata](CITATION.cff) credits Pan Chenyang, Benxu Ket (本序矢量).

- All Python source and tests are distributed under the [MIT License](LICENSE).
- The numerical certificates, tables and documentation are distributed under [CC BY 4.0](LICENSE-DATA.md).
