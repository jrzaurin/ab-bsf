# Frequentist

## Design

```python
from ab_bsf.frequentist.experiments import BinaryFrequentistTest

design = BinaryFrequentistTest(n1=1000, p1=0.05, p1_observed_var=0.0475)
design.sample_size_given_power(p2=0.10)  # (235, 235)
design.minimum_detectable_effect()  # (relative MDE, p2_min) at n1
design.test_duration(daily_observations=100, mde=0.3)  # dict, "duration_days": 17.0
design.mde_given_duration(daily_observations=100, days=14)  # dict, "mde_relative": 0.41
```

`ContinuousFrequentistTest` and `DeltaLognormalFrequentistTest` expose the same
methods. Pass `n_variants` for a Bonferroni-corrected multi-arm design.

## Analysis

```python
from ab_bsf.datasets import make_conversion_data, make_did_data
from ab_bsf.frequentist.metrics import t_test, t_test_did

df = make_conversion_data()  # synthetic data
t_test(df, "conversion")["treatment_vs_control"]
# {'mean_differences': 0.0085, 'relative_difference': 0.0697, 'p_values': 0.0025, ...}

t_test_did(make_did_data(), "post", "pre")  # per-user pre/post changes
```

Every frequentist analysis function returns
`{"<group>_vs_<reference>": {metric: value}}`. The reference group defaults to
`"control"`, or the first group alphabetically.
