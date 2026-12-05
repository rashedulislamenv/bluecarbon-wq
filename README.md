# bluecarbon-wq

A small Python toolkit for coastal "blue carbon" ecosystems (mangrove, salt
marsh, seagrass). It provides four tools, each usable as a Python function
and as a command-line subcommand with CSV/JSON input and output:

| Tool | Module | What it does |
|------|--------|--------------|
| `stock` | `bluecarbon/stock.py` | Soil organic carbon stock (Mg C/ha) from sediment core intervals, site mean with standard error and 95 % confidence interval, CO2-equivalent, scaling by habitat area |
| `sequester` | `bluecarbon/sequester.py` | Burial rate from accretion rate and carbon density, multi-year projection under area-change scenarios, optional emission from converted area, Monte Carlo uncertainty |
| `predict` | `bluecarbon/predict.py` | Random forest / gradient boosting predictor of soil carbon density from site covariates, grouped K-fold cross-validation by site, permutation importance, model save/load |
| `wqi` | `bluecarbon/wqi.py` | CCME Water Quality Index (CCME, 2001) per station and optionally per period, with user-supplied objectives |

It is a simplified research and screening tool. Please read the
[Limitations](#limitations) section before using any result.

## Install

Python 3.10 or newer with numpy, scipy, pandas, scikit-learn and joblib.

```
pip install -e .
```

This installs the `bluecarbon` command (and the shortcuts `bluecarbon-stock`,
`bluecarbon-sequester`, `bluecarbon-predict`, `bluecarbon-wqi`). Without
installing, run the same commands from the repository root as
`python -m bluecarbon.cli <tool> ...`, which is the form used below.

Run the tests (standard-library `unittest`, no extra dependencies):

```
python -m unittest discover -s tests -v
```

## Sample data

Everything in `examples/` is **synthetic**. The CSV and JSON files are
produced by `examples/generate_sample_data.py` from simple random models with
a fixed seed. They are not field measurements and do not describe any real
site. The water-quality objectives in `examples/wq_objectives.json` are
illustrative values and are not the official guidelines of any jurisdiction.
The scenario in `examples/sequester_scenario.json` is likewise illustrative.

`python examples/run_demo.py` runs every tool on the sample data through the
Python API.

All output shown below was copied from runs of the stated commands on the
synthetic sample data (Python 3.12, numpy 2.5, pandas 3.1, scikit-learn 1.9).
The numbers illustrate the software only. Results of the `predict` tool can
differ slightly with other scikit-learn versions.

## Tools

### 1. stock

Input CSV columns: `core_id`, `depth_top_cm`, `depth_bottom_cm`,
`dry_bulk_density_g_cm3`, `organic_carbon_pct`, and optionally `site_id`
(without it all cores are treated as one site).

```
python -m bluecarbon.cli stock --input examples/cores.csv --areas-json examples/site_areas.json --complete-only --decimals 1
```

```
site_id,n_cores,n_cores_incomplete,mean_stock_Mg_ha,sd_Mg_ha,se_Mg_ha,ci_low_Mg_ha,ci_high_Mg_ha,mean_CO2e_Mg_ha,area_ha,total_stock_Mg,total_ci_low_Mg,total_ci_high_Mg,total_CO2e_Mg
mangrove_A,4,1,533.2,16.8,8.4,506.4,560.0,1954.9,120.0,63979.7,60762.8,67196.5,234592.1
saltmarsh_B,4,1,351.7,21.9,11.0,316.8,386.6,1289.5,85.0,29893.6,26927.9,32859.3,109609.7
seagrass_C,3,1,128.6,9.2,5.3,105.7,151.4,471.5,240.0,30860.1,25376.4,36343.9,113153.7
```

The sample data contain, on purpose, two cores that stop above 100 cm and one
core with an unsampled 30-50 cm interval. By default such cores are reported
with their measured stock only and flagged; `--complete-only` leaves them out
of the site statistics (they are counted in `n_cores_incomplete`).

Options: `--reference-depth-cm` (default 100), `--gap-fill none|interpolate`,
`--extrapolate`, `--complete-only`, `--confidence`, `--area-ha` or
`--areas-json`, `--intervals-out`, `--cores-out`, `--output`, `--decimals`.

Python:

```python
import pandas as pd
from bluecarbon import stock

cores = stock.core_stocks(pd.read_csv("examples/cores.csv"), reference_depth_cm=100)
summary = stock.site_summary(cores, area_ha={"mangrove_A": 120, "saltmarsh_B": 85, "seagrass_C": 240})
```

### 2. sequester

The scenario is a JSON file with `years`, `parameters` (single numbers, used
for the deterministic projection) and an optional `uncertainty` block that
replaces named parameters with distributions for the Monte Carlo run.

Deterministic projection (first three of 30 yearly rows shown):

```
python -m bluecarbon.cli sequester --scenario examples/sequester_scenario.json --decimals 1
```

```
year,area_ha,burial_Mg_C,emission_Mg_C,net_Mg_C,cumulative_burial_Mg_C,cumulative_emission_Mg_C,cumulative_net_Mg_C,cumulative_net_CO2e_Mg
1,495.0,597.0,71.4,525.6,597.0,71.4,525.6,1927.3
2,490.0,591.0,135.2,455.8,1188.0,206.6,981.4,3598.5
3,485.1,585.1,192.3,392.8,1773.1,398.9,1374.2,5038.8
```

Monte Carlo:

```
python -m bluecarbon.cli sequester --scenario examples/sequester_scenario.json --draws 5000 --seed 42
```

```
{
  "years": 30,
  "n_draws": 5000,
  "seed": 42,
  "cumulative_net_CO2e_Mg_p05": -53670.794116629324,
  "cumulative_net_CO2e_Mg_median": 6919.817586071617,
  "cumulative_net_CO2e_Mg_p95": 68862.25564349645,
  "cumulative_net_CO2e_Mg_mean": 7484.623521971276
}
```

In this illustrative scenario the 5-95 % interval spans net emission to net
removal, because the assumed area-loss rate and emission fraction are varied
together with the burial inputs. Positive values are net removals.

Options: `--draws`, `--seed`, `--output` (yearly deterministic table),
`--mc-output` (yearly quantiles), `--summary-json`, `--decimals`.

Python:

```python
from bluecarbon import sequester

params = {"accretion_cm_yr": 0.4, "carbon_density_g_cm3": 0.03, "initial_area_ha": 500.0}
sequester.burial_rate(0.4, 0.03)        # 120.0 g C/m2/yr
table = sequester.project(30, params)   # yearly DataFrame
mc = sequester.monte_carlo(
    30, {**params, "accretion_cm_yr": {"dist": "normal", "mean": 0.4, "sd": 0.1, "min": 0.0}},
    n_draws=5000, seed=42)
```

Supported distributions: `normal` (optional `min`/`max` truncation),
`lognormal` (arithmetic `mean` and `sd`), `uniform`, `triangular`.

### 3. predict

Cross-validation grouped by site (random forest, 4 folds):

```
python -m bluecarbon.cli predict cv --data examples/covariates.csv --target carbon_density_g_cm3 --group site_id --exclude point_id --model rf --splits 4
```

```
{
  "model": "rf",
  "target": "carbon_density_g_cm3",
  "group": "site_id",
  "features": [
    "salinity_psu",
    "elevation_msl_m",
    "distance_to_channel_m",
    "mud_fraction",
    "vegetation_type"
  ],
  "n_rows": 150,
  "n_groups": 12,
  "n_splits": 4,
  "n_estimators": 300,
  "random_state": 0,
  "r2_fold_mean": 0.5942890176181563,
  "r2_fold_sd": 0.32088118713154046,
  "rmse_fold_mean": 0.004775148492199655,
  "rmse_fold_sd": 0.001186523686059689,
  "mae_fold_mean": 0.004041198435277391,
  "mae_fold_sd": 0.0011471965859587957,
  "r2_pooled": 0.7767365007667586,
  "rmse_pooled": 0.00487219917012158,
  "mae_pooled": 0.004029748888888896
}
```

These scores describe a synthetic table whose target was generated from the
covariates plus noise; they are not evidence of skill on real data. Note the
large spread of R2 between folds with only three sites per test fold.

Train on all rows, then predict for new points (first three rows shown):

```
python -m bluecarbon.cli predict train --data examples/covariates.csv --target carbon_density_g_cm3 --exclude point_id site_id --model rf --model-out model.joblib
python -m bluecarbon.cli predict apply --model-file model.joblib --data examples/new_sites.csv --decimals 4
```

```
point_id,site_id,vegetation_type,salinity_psu,elevation_msl_m,distance_to_channel_m,mud_fraction,predicted_carbon_density_g_cm3
N01-P01,N01,mangrove,29.0,0.22,181.1,0.553,0.0337
N01-P02,N01,mangrove,24.4,0.59,187.3,0.853,0.0373
N02-P01,N02,salt_marsh,21.2,1.17,104.3,0.507,0.0315
```

Options of `predict cv`: `--features` or `--exclude`, `--model rf|gb`,
`--splits`, `--n-estimators`, `--repeats`, `--seed`, `--folds-out`,
`--importance-out`, `--output`.

Python:

```python
import pandas as pd
from bluecarbon import predict

data = pd.read_csv("examples/covariates.csv")
cv = predict.cross_validate_grouped(data, target="carbon_density_g_cm3", group="site_id",
                                    exclude=["point_id"], model="gb", n_splits=4)
cv.summary, cv.folds, cv.importance
bundle = predict.train(data, target="carbon_density_g_cm3", exclude=["point_id", "site_id"])
predict.save_model(bundle, "model.joblib")
values = predict.predict(predict.load_model("model.joblib"), pd.read_csv("examples/new_sites.csv"))
```

Model files are joblib pickles: load only files you created or trust, with
the scikit-learn version that wrote them.

### 4. wqi

Input: a CSV with a station column, a date column and either one column per
variable (wide) or `variable` and `value` columns (long). Objectives come from
a JSON file:

```json
{"objectives": {"dissolved_oxygen_mg_L": {"min": 5.0}, "pH": {"min": 7.0, "max": 8.7}, "turbidity_NTU": {"max": 10.0}}}
```

```
python -m bluecarbon.cli wqi --input examples/water_quality.csv --objectives examples/wq_objectives.json --decimals 2
```

```
station,period,n_variables,n_tests,n_failed_variables,n_failed_tests,F1,F2,nse,F3,wqi,category,min_samples_per_variable,meets_minimum_data
ST1,all,6,72,0,0,0.0,0.0,0.0,0.0,100.0,Excellent,12,True
ST2,all,6,72,2,3,33.33,4.17,0.01,0.86,80.6,Good,12,True
ST3,all,6,72,5,25,83.33,34.72,0.09,8.26,47.66,Marginal,12,True
ST4,all,6,72,6,54,100.0,75.0,0.37,26.76,26.19,Poor,12,True
```

With `--period year|quarter|month` one index is computed per station and
period. Splitting the monthly sample data by quarter leaves three samples per
variable, so the command prints the warning below and every row has
`meets_minimum_data` set to `False`:

```
warning: 16 of 16 index value(s) are based on fewer than 4 variables or on a variable sampled fewer than 4 times, which is below the CCME (2001) minimum data recommendation.
```

Options: `--layout auto|long|wide`, `--period`, `--station-col`, `--date-col`,
`--output`, `--decimals`.

Python:

```python
import pandas as pd
from bluecarbon import wqi

objectives = wqi.load_objectives("examples/wq_objectives.json")
table = wqi.wqi_table(pd.read_csv("examples/water_quality.csv"), objectives, period="none")
```

## Method background

### Carbon stock

For interval *i* of a core, with dry bulk density BD (g/cm3), organic carbon
content OC (% of dry mass) and thickness h (cm) above the reference depth:

```
carbon density  rho_i = BD_i * OC_i / 100          [g C/cm3]
interval stock  S_i   = rho_i * h_i * 100          [Mg C/ha]
core stock      S     = sum_i S_i                  [Mg C/ha]
```

The factor 100 is a unit conversion: 1 g C/cm2 = 10^8 g C/ha = 100 Mg C/ha
(1 ha = 10^8 cm2, 1 Mg = 10^6 g).

Depth handling:

- An interval that straddles the reference depth is truncated at it.
- Unsampled gaps are reported in `gap_cm`. With `--gap-fill none` (default)
  they contribute nothing, so the stock is a measured-only lower bound. With
  `--gap-fill interpolate` a gap between two intervals is assigned the mean
  of their carbon densities, and a gap between the surface and the first
  interval the carbon density of the first interval.
- A core that ends above the reference depth is reported with
  `sampled_depth_cm` and `shortfall_cm`. Only with `--extrapolate` is it
  extended to the reference depth using the carbon density of its deepest
  interval; such cores are flagged `extrapolated = True`.

Site statistics over n cores: mean, sample standard deviation sd,
standard error se = sd / sqrt(n), and the confidence interval
mean +/- t(1 - alpha/2, n - 1) * se (Student's t). CO2-equivalent is
C * 44/12. Totals are mean * area (ha), with area treated as exactly known.

### Sequestration projection

```
burial [g C/m2/yr]  = accretion [cm/yr] * carbon density [g C/cm3] * 10^4
burial [Mg C/ha/yr] = burial [g C/m2/yr] * 0.01
```

For year t = 1..T, with area A (ha), fractional area change rate r (1/yr,
negative for loss, positive for restoration), burial rate b (Mg C/ha/yr),
soil stock of converted area S (Mg C/ha), emitted fraction f and first-order
release constant k (1/yr):

```
A_t        = A_(t-1) * (1 + r)
burial_t   = b * (A_(t-1) + A_t) / 2
lost_t     = max(A_(t-1) - A_t, 0)
pool_t     = pool_(t-1) + lost_t * S * f
emission_t = pool_t * (1 - exp(-k))
pool_t     = pool_t - emission_t
net_t      = burial_t - emission_t
cumulative net CO2e = sum_t net_t * 44/12
```

`f` and `k` are assumptions set by the user, not measured quantities. In the
Monte Carlo run each uncertain parameter is sampled independently from its
distribution with `numpy.random.default_rng(seed)`, the recursion is evaluated
for every draw, and the 5th, 50th and 95th percentiles of cumulative net CO2e
are reported per year.

### Soil carbon density predictor

A scikit-learn `Pipeline`: one-hot encoding of categorical covariates
(unknown categories at prediction time are encoded as all zeros), numeric
covariates passed through, then `RandomForestRegressor` or
`GradientBoostingRegressor` with scikit-learn default hyper-parameters apart
from the number of trees and the random seed. Skill is estimated with
`GroupKFold`, so all points of a site fall in the same fold. Metrics:

```
R2   = 1 - sum((y - p)^2) / sum((y - mean(y))^2)
RMSE = sqrt(mean((y - p)^2))
MAE  = mean(|y - p|)
```

They are reported per fold (mean and standard deviation across folds) and
pooled over all out-of-fold predictions. Permutation importance is the
decrease in held-out R2 when one covariate column is shuffled, averaged over
repeats and folds.

### CCME Water Quality Index

A test is one measured value of one variable that has an objective.

```
F1 (scope)     = failed variables / total variables * 100
F2 (frequency) = failed tests / total tests * 100
excursion      = failed value / objective - 1     (value must not exceed the objective)
excursion      = objective / failed value - 1     (value must not fall below the objective)
nse            = sum(excursions) / total tests
F3 (amplitude) = nse / (0.01 * nse + 0.01)
CCME WQI       = 100 - sqrt(F1^2 + F2^2 + F3^2) / 1.732
```

Categories: Excellent 95-100, Good 80-94, Fair 65-79, Marginal 45-64,
Poor 0-44. The unrounded index is compared with the lower bound of each
category. For a range objective (for example pH minimum and maximum) each
measurement is one test and the excursion is computed against the violated
bound. Implementation details:

- Variables without an objective are ignored, and objectives without data
  are not counted; both produce a warning.
- Missing values are not tests.
- A value of 0 below a minimum objective (or any exceedance of a maximum
  objective of 0) has an infinite excursion; F3 is then set to its limit, 100.
- Negative values are rejected because the ratio-based excursion is not
  defined for them.
- The index is floored at 0 (dividing by 1.732 instead of sqrt(3) gives about
  -0.003 when all three factors equal 100).
- CCME recommends at least four variables sampled at least four times. Index
  values below that are still computed, but a warning is issued and
  `meets_minimum_data` is `False`.

### References for the methods

- Canadian Council of Ministers of the Environment (2001). Canadian water
  quality guidelines for the protection of aquatic life: CCME Water Quality
  Index 1.0, Technical Report. In: Canadian environmental quality guidelines,
  1999. CCME, Winnipeg.
- Howard, J., Hoyt, S., Isensee, K., Pidgeon, E., Telszewski, M. (eds.)
  (2014). Coastal Blue Carbon: Methods for assessing carbon stocks and
  emissions factors in mangroves, tidal salt marshes, and seagrass meadows.
  Conservation International, IOC-UNESCO, IUCN.

The carbon-stock arithmetic follows the general bulk density x organic carbon
x thickness approach described in such manuals. This software does not claim
conformity with any of them.

## Limitations

This is a simplified research and screening tool. It is **not** a
carbon-credit verification methodology and **not** a regulatory water-quality
determination. It has not been validated against field campaigns or
benchmarked against other software. In particular:

- `stock`: soil organic carbon only (no biomass, no inorganic carbon). No
  correction for core compaction and no equivalent-soil-mass adjustment.
  Organic carbon must already be determined by the user (no loss-on-ignition
  conversion). The confidence interval assumes cores are independent random
  samples of a homogeneous site and treats habitat area as exact. Gap filling
  and extrapolation are simple assumptions and are optional.
- `sequester`: constant accretion rate and carbon density over time; no
  sea-level rise, sediment supply, erosion, decomposition of buried carbon,
  methane or nitrous oxide fluxes. Restored area is assumed to bury carbon at
  the full rate immediately. Emission from converted area uses a user-set
  fraction and a first-order rate, which are assumptions. Monte Carlo inputs
  are sampled independently (no correlations), and the result is only as good
  as the distributions supplied.
- `predict`: a generic statistical model with default hyper-parameters and no
  tuning. Cross-validation by site reduces but does not remove spatial
  dependence. Predictions outside the range of the training data (other
  regions, vegetation types or covariate ranges) are unreliable. No
  prediction intervals are produced.
- `wqi`: implements the CCME WQI 1.0 formula only. The result depends
  entirely on the variables and objectives chosen by the user; the shipped
  objectives are illustrative. Values below detection limits must be handled
  by the user before input. Index values from different variable sets or
  objectives are not comparable.
- All sample data are synthetic.

## Related publications

This software is an independent open toolkit on the same topics as the
publications below. It is not the code or data used in those papers.

1. Jahan, F., Islam, M. R. (2025). Carbon sequestration in coastal
   ecosystems: A review of modeling techniques and applications. Available at
   SSRN 5139795, 1(01), 41-70.
2. Islam, M. R. (2025). Modeling of an AI-Integrated Predictive Framework for
   Coastal Ecosystem Carbon Sequestration and Water Quality Assessment.
   Review of Applied Science and Technology, 4(2), 669-696.

Citation metadata for the software is in `CITATION.cff`.

## License

MIT License. Copyright (c) 2026 Md. Rashedul Islam. See `LICENSE`.
