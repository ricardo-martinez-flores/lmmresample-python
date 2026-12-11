# lmmresample (Python)

Python implementation of the R package
[lmmresample](https://CRAN.R-project.org/package=lmmresample): permutation
tests and bootstrap confidence intervals for linear mixed models of
trial-structured physiological time series (pupillometry, eye movements,
EEG, fNIRS).

**Status: in development.** The native linear mixed model fitter is in place
and reproduces lme4 (criterion within 1e-6, fixed effects within 1e-4
standard errors on the reference models in `tests/reference`). The
resampling functions are being ported.

```python
import pandas as pd
from lmmresample import lmer

m = lmer("y ~ condition * time + (1 + condition | participant)", data)
print(m)
```

License: MIT.
