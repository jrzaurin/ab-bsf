# Frequentist

## Design

```python
from ab_bsf.frequentist.experiments import BinaryFrequentistTest

design = BinaryFrequentistTest(n1=1000, p1=0.05, p1_observed_var=0.0475)
design.sample_size_given_power(p2=0.10)  # (172, 172)
design.minimum_detectable_effect()  # (relative MDE, p2_min) at n1
design.test_duration(daily_observations=100, mde=0.3)  # dict, "duration_days": 10.0
design.mde_given_duration(daily_observations=100, days=14)  # dict, "mde_relative": 0.35
```

`ContinuousFrequentistTest` and `DeltaLognormalFrequentistTest` expose the same
methods. Pass `n_variants` for a Bonferroni-corrected multi-arm design.

## Analysis

```python
from ab_bsf.datasets import make_conversion_data, make_did_data
from ab_bsf.frequentist.metrics import t_test, t_test_did

df = make_conversion_data()  # synthetic data
t_test(df, "conversion")["treatment_vs_control"]
# {'mean_differences': 0.0085, 'relative_difference': 0.0697, 'p_values': 0.0012, ...}

t_test_did(make_did_data(), "post", "pre")  # per-user pre/post changes
```

By default, the frequentist tests are one-sided (`alternative="larger"`: is the
treatment better?) with alpha 0.1 and 90% confidence, so `ci_upper` is `inf`.

The t-tests return `{"<group>_vs_<reference>": {metric: value}}`. The regressions
return the fitted `statsmodels` model; use `summarise_treatment_effects` to get the
effects. The reference group defaults to `"control"`, or the first group
alphabetically.
