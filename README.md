# What Moved US High-Yield Spreads in 2026?

An out-of-sample factor decomposition of daily changes in the ICE BofA US High
Yield option-adjusted spread (OAS). The project is designed as a concise,
reproducible credit-research case study for graduate finance applications.

## Headline result

Through 29 July 2026, US HY OAS was 6.0 bps wider year to date. A model fitted
only on pre-2026 observations predicted 15.1 bps of tightening, leaving a
+21.1 bp cumulative out-of-sample forecast error. The model still explained
60.3% of the variance in daily 2026 spread changes: the factor structure held,
but the cumulative level did not.

The historical model attributed +6.0 bps to the IG credit factor, +6.8 bps to
VIX changes and -18.4 bps to the two rates factors. Together, the observable
factors predicted only 5.6 bps of tightening, so the factor-only gap is +11.6
bps. The full-model gap is +21.1 bps because the fitted model also accumulates
9.5 bps of predicted tightening from its -0.066 bp daily intercept. The model is
not re-estimated without that intercept: both decompositions are reported. The
factor-only measure is emphasised because it does not depend on accumulating a
drift estimate that is statistically indistinguishable from zero (HAC p=0.69).
Both comparisons have the same sign and imply HY underperformance.

May contributed +19.2 bps to the +21.1 bp year-to-date full-model error: HY
tightened 11.0 bps while the model predicted 30.2 bps. The miss was positive on
15 of 20 May observations. An exact two-sided binomial sign test rejects equal
positive and negative probabilities at the 5% level (p=0.041), strengthening
the interpretation of a sustained compression shortfall rather than a single
daily break. None of the four loading changes between the pre-2026 and 2026
samples was statistically distinguishable at the 10% level (approximate
independent-sample z-tests).

A robustness test interacts the daily IG spread change with the prior day's HY
OAS level. The interaction is positive (+0.79; HAC p=0.04), consistent with
HY's IG sensitivity falling when HY spreads start tight. It raises daily
out-of-sample R² from 60.3% to 62.1% and lowers RMSE from 3.41 to 3.33 bps. It
does not explain the cumulative miss: the nonlinear model's forecast error is
+23.0 bps.

Because the actual YTD move was close to zero, percentage shares would be
unstable and potentially misleading. The analysis reports basis-point
contributions instead.

## Model

The regression is estimated in daily first differences:

```text
ΔHY OAS = α + β₁ΔIG OAS + β₂ΔVIX + β₃Δ10y + β₄Δ2s10s + ε
```

- IG OAS represents the common credit component.
- VIX represents equity-market risk appetite.
- The 10-year yield and 2s10s slope capture conditional rates relationships.
- The intercept is reported separately from the residual.
- Newey-West/HAC standard errors use five lags.

The factors were selected because they have clean daily data and a direct
economic interpretation across common credit risk, equity risk appetite and
the rates environment. Credit fundamentals, issuance and fund flows are
important omissions, but either lack the same daily frequency or require a
larger sector- and rating-level design.

The pre-2026 coefficients are frozen and applied to 2026. That prevents the
unexplained cumulative component from being forced to zero by an in-sample
OLS identity.

## Reproduce locally

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hy_spread_analysis.py
python -m unittest discover -s tests -v
```

The dated defaults reproduce the completed note. They can be overridden:

```bash
python hy_spread_analysis.py --start 2023-08-01 --break-date 2026-01-01 \
  --end 2026-07-29 --output-dir output
```

The script writes the decomposition, coefficient comparison, diagnostics,
linear-versus-nonlinear model comparison, full regression output and three
publication-quality charts to `output/`. It also writes an exact May sign test
and Ljung-Box residual-autocorrelation diagnostics.

## Interpretation

May was broadly constructive for risk assets: a contemporary market review
reported US IG spreads narrowing roughly 6 bps and HY roughly 11 bps. The
model's roughly 3x historical IG loading therefore expected substantially more
HY compression. Contemporaneous Federal Reserve and S&P Global commentary also
documented strong corporate issuance and software/refinancing risks. Those
conditions would be consistent with a compression floor or lower-quality
dispersion, but this index-level model does not establish either as the cause.

This is not enough to call HY "21 bps cheap." First, 9.5 bps of that number is
an insignificant fitted drift. Second, the linear model was trained from August
2023 through end-2025, a broadly spread-tightening period, and may extrapolate
too much compression when spreads are already tight. The defensible conclusion
is that HY finished 11.6 bps wider than the observable factors alone implied,
with most of the full-model miss arising in May.

The nonlinear-beta test offers limited support for a compression floor, but it
improves daily fit without reducing the cumulative gap. The next extension
would use sector- or rating-level OAS, issuance and fund-flow data to test the
dispersion and supply channels directly.

Residual diagnostics add a final qualification. Across all 143 out-of-sample
observations, the residuals have negative lag-one autocorrelation (-0.22;
Ljung-Box p=0.008), although the joint tests through five and ten lags do not
reject at 5% (p=0.083 and p=0.138). Within May, the corresponding p-values are
0.471 and 0.360. The May sign bias is therefore not accompanied by detectable
May residual autocorrelation in this small sample.

## Data and publication note

Inputs are downloaded at runtime from FRED: [US HY OAS](https://fred.stlouisfed.org/series/BAMLH0A0HYM2),
[US Corporate IG OAS](https://fred.stlouisfed.org/series/BAMLC0A0CM),
[10-year Treasury](https://fred.stlouisfed.org/series/DGS10),
[2-year Treasury](https://fred.stlouisfed.org/series/DGS2) and
[VIX](https://fred.stlouisfed.org/series/VIXCLS).

Market-context references: [Janus Henderson, *Market Moves & Themes That
Mattered: May 2026*](https://www.janushenderson.com/en-us/offshore/article/market-moves-themes-that-mattered-may-2026/);
[Federal Reserve, *Financial Stability Report*, May
2026](https://www.federalreserve.gov/publications/files/financial-stability-report-20260508.pdf);
[S&P Global, *Assessing Credit Quality and Duration Across S&P U.S. Corporate
Bond Indices*](https://www.spglobal.com/market-intelligence/en/news-insights/research/2026/06/assessing-credit-quality-and-duration-across-sp-us-corporate-bond-indices).

FRED notes that the two ICE BofA series contain only three years of observations
from April 2026 and are subject to ICE Data terms. This repository intentionally
does not cache or redistribute the source observations, and generated `output/`
files are excluded from version control. Review the linked series notes before
publishing derived exhibits.

## Limitations

- The decomposition is descriptive, not causal; correlated regressors make
  attribution specification-dependent.
- IG OAS absorbs common credit variation, so the residual is HY-specific, not
  credit-specific.
- Index OAS masks dispersion by issuer, sector and rating.
- The available pre-period begins in August 2023, so it does not include a full
  credit cycle and is biased toward a benign spread-tightening regime.
- The state-dependent beta is statistically significant in this short sample,
  but it improves daily fit without explaining the cumulative level gap.
- The full out-of-sample residual series shows short-run mean reversion at one
  lag, so daily forecast errors should not be treated as independent throughout.

Author: Noah Denton
