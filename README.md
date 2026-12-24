# Towards-Predictive-Digital-Modelling-of-Biomass-Gasification
Code for estimating the experimental conditions and measurements needed to model leather-waste and bubbling-bed biomass gasification, including condition selection, repeated validation, and manuscript figures.

This repository contains `MinSet.py`, a single-file workflow for a retrospective study of how many experimental conditions and within-condition measurements are needed to train gasification predictors.

The study uses two workbooks:

- Leather-waste gasification data: 3748 reported records from 59 reconstructed operating conditions. Targets are H2, CO, CO2 and CH4.
- Bubbling fluidized-bed biomass gasification data: gas composition (H2, CO, CO2 and CH4, N2-free vol%) and gas yield (Nm3/kg daf).

The script fits nine predictors (ET, RF, CatBoost, XGBoost, LightGBM, GBRT, MLP, GRU and LSTM) and compares ten condition-selection strategies: Random, K-center, GPR-MaxVar, GPR-ALC, RF-Variance, QBC, EMCM, iGS, RD-iGS and Hybrid. Evaluation uses repeated grouped outer folds. Reported quantities include learning curves, equivalent-performance condition budgets, feature effects, temporal sampling density, condition-space coverage, and target-specific attainment.

Results are finite-pool and retrospective. They do not represent online stopping, independent reactors, or guaranteed transfer to another reactor.

## Run

Place the two Excel workbooks next to `MinSet.py`, or pass their paths explicitly. The script checks each workbook by SHA-256.

```bash
python MinSet.py --mode full --leather-data "Leather Waste Gasification Data.xlsx" --bubbling-data "Bubbling Bed Biomass Gasification Dataset.xlsx" --output outputs/Gasification_FULL
python MinSet.py --enhance --results outputs/Gasification_FULL --enhance-output additional_analysis_dense
