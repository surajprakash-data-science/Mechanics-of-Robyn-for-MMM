# Mechanics of Robyn

A technical walkthrough of the seven mechanisms behind **[Robyn](https://github.com/facebookexperimental/Robyn)**, Meta's open-source Marketing Mix Modelling (MMM) package. It explains how Robyn goes from raw weekly sales and media spend to channel ROI and an optimal budget split.

---

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Prophet: Baseline Decomposition](#1-prophet-baseline-decomposition)
3. [Adstock: Geometric and Weibull](#2-adstock-geometric-and-weibull)
4. [Hill Function: Saturation](#3-hill-function-saturation)
5. [Ridge Regression via glmnet](#4-ridge-regression-via-glmnet)
6. [Nevergrad: Hyperparameter Optimisation](#5-nevergrad-hyperparameter-optimisation)
7. [K-Means Clustering and Bootstrapping](#6-k-means-clustering-and-bootstrapping)
8. [nloptr: Budget Allocation](#7-nloptr-budget-allocation)
9. [Notation](#notation)

---

## Pipeline Overview

| # | Mechanism | Role in Robyn |
|---|-----------|---------------|
| 1 | **Prophet** | Separates trend, seasonality and holidays from marketing effects |
| 2 | **Geometric / Weibull adstock** | Models the carryover effect of media over time |
| 3 | **Hill function** | Models diminishing returns (saturation) |
| 4 | **Ridge regression (glmnet)** | Estimates a stable coefficient for each channel |
| 5 | **Nevergrad (TwoPointsDE)** | Searches for the best adstock, saturation and penalty hyperparameters |
| 6 | **K-means and bootstrapping** | Narrows thousands of candidate models to a few, with confidence intervals |
| 7 | **nloptr (AUGLAG + SLSQP)** | Finds the budget split that maximises predicted sales |

```mermaid
flowchart LR
    A[Raw data<br/>sales, spend, controls] --> B[Prophet<br/>trend, season, holiday]
    A --> C[Adstock<br/>carryover]
    C --> D[Hill<br/>saturation]
    B --> E[Ridge regression<br/>glmnet]
    D --> E
    E --> F[Nevergrad<br/>NRMSE + DECOMP.RSSD]
    F -->|new hyperparameters| C
    F --> G[Pareto front]
    G --> H[K-means clustering<br/>+ bootstrap CIs]
    H --> I[Selected model]
    I --> J[nloptr<br/>budget allocator]
```

---

## 1. Prophet: Baseline Decomposition

Robyn uses [Prophet](https://facebook.github.io/prophet/) to separate the parts of sales that have nothing to do with marketing.

$$
y(t) = g(t) + s(t) + h(t) + \varepsilon(t)
$$

| Term | Component | Description |
|------|-----------|-------------|
| $g(t)$ | **Trend** | Piecewise linear or logistic. The slope can change at *changepoints*, so if the business growth rate really changes, the trend bends instead of forcing one straight line through all the data. |
| $s(t)$ | **Seasonality** | A Fourier series (sine and cosine waves at different frequencies). It fits yearly and weekly patterns without the shape being specified by hand. |
| $h(t)$ | **Holidays** | Binary indicators, one per listed holiday date. |
| $\varepsilon(t)$ | **Noise** | Whatever the model does not explain. |

All components are fitted together by **maximum a posteriori (MAP) estimation**, using the L-BFGS optimiser.

> **How Robyn uses the output:** Robyn does **not** subtract Prophet's estimate from sales. It adds the fitted `trend`, `season`, `holiday` (and `weekday` for daily data) series to the ridge regression as **baseline control variables**. The regression then splits sales between these baseline drivers and the media channels.

---

## 2. Adstock: Geometric and Weibull

Adstock captures the idea that advertising keeps working after the week it runs.

### Geometric adstock

The simplest form, with a single decay parameter $\theta$:

$$
\text{adstock}(t) = \text{spend}(t) + \theta \cdot \text{adstock}(t-1)
$$

- $\theta$ is a **fixed decay rate** between 0 and 1.
- Each week carries over a fraction $\theta$ of the previous week's adstock.
- The effect is always largest in the week of spend and fades at a constant rate.

### Weibull adstock

Weibull adstock removes the constant-decay assumption by using two parameters: **shape** and **scale**.

| Variant | How it works | When to use it |
|---------|--------------|----------------|
| **Weibull CDF** | Builds a decay rate from the Weibull survival function ($1 - \text{CDF}$), so the decay rate **changes over time** instead of staying constant. | Channels whose effect fades faster or slower as time passes |
| **Weibull PDF** | Uses the Weibull density itself as the weighting curve. With shape $> 1$, the curve **peaks after a delay** instead of at week 0. | Channels with a **lagged effect**, such as TV, where recall and purchase intent build up over one or two weeks before conversion |

---

## 3. Hill Function: Saturation

The Hill function models **diminishing returns**: each extra pound spent on a channel brings in less than the one before.

$$
s(x) = \frac{x^{\alpha}}{x^{\alpha} + \gamma^{\alpha}}
$$

| Symbol | Meaning |
|--------|---------|
| $x$ | Adstocked spend |
| $\gamma$ | Half-saturation point. When $x = \gamma$, $s(x) = 0.5$ |
| $\alpha$ | Controls the shape of the curve |

**Effect of $\alpha$:**

- **$\alpha = 1$:** a plain concave curve. Returns diminish from the very first pound.
- **$\alpha > 1$:** an **S-shaped** curve. The response stays close to zero for small $x$, then rises sharply as $x$ approaches $\gamma$. This suits channels that need a **minimum threshold of exposure** before anything registers.

> **Implementation note:** In Robyn, $\gamma$ is set as a value between 0 and 1 and then scaled to the range of the channel's adstocked spend. This keeps the hyperparameter comparable across channels with very different budgets.

---

## 4. Ridge Regression via glmnet

### From OLS to ridge

Ordinary least squares (OLS) minimises:

$$
\sum (y - X\beta)^2
$$

Ridge regression adds an **L2 penalty**:

$$
\sum (y - X\beta)^2 + \lambda \sum \beta^2
$$

As $\lambda$ grows, every coefficient is pulled towards zero.

### Why glmnet

- [glmnet](https://glmnet.stanford.edu/) solves this efficiently with **coordinate descent**.
- It fits the **whole solution path** across many $\lambda$ values at once, instead of one at a time.
- Robyn passes it every channel's adstocked and saturated spend, plus control variables (price, trend, distribution and so on), and gets back **one coefficient per variable**.
- Robyn also sets a **lower bound of zero** on media coefficients, so a channel can never be credited with negative sales.

Marketing channels are often correlated with each other. The ridge penalty is what stops their coefficients from swinging to unstable values.

### Worked example: the collinearity trap

Imagine a major product launch where **TV** and **Social** ads always ramp up and down at exactly the same time, generating **£100k** in incremental sales.

**Plain OLS ($\lambda = 0$)**

Because TV and Social move in lockstep, OLS cannot separate their individual effects. Tiny random noise in weekly sales can make the coefficients swing wildly in opposite directions while still adding up to the same total prediction.

| Channel | Estimated contribution |
|---------|------------------------|
| TV | £160k (badly overestimated) |
| Social | −£60k (nonsensical negative sales) |
| **Penalty** $\sum\beta^2$ | $160^2 + (-60)^2 = $ **29,200** |

**Ridge ($\lambda > 0$)**

glmnet heavily penalises that large $\sum\beta^2$ and pulls both estimates towards a balanced, realistic middle ground.

| Channel | Estimated contribution |
|---------|------------------------|
| TV | £52k |
| Social | £48k |
| **Penalty** $\sum\beta^2$ | $52^2 + 48^2 = $ **5,008** |

The ridge solution explains almost the same £100k total, with a much smaller penalty and believable numbers for each channel.

---

## 5. Nevergrad: Hyperparameter Optimisation

[Nevergrad](https://facebookresearch.github.io/nevergrad/) is Meta's **gradient-free** optimisation library. Robyn uses its **TwoPointsDE** (two-point differential evolution) algorithm.

### Why not gradient descent?

In a neural network, gradient descent uses backpropagation to update the model's **weights**. Robyn's **hyperparameters** (adstock $\theta$ or shape/scale, Hill $\alpha$ and $\gamma$, and ridge $\lambda$) have no usable gradient:

- The pipeline behaves like a **black box**. Changing an adstock or saturation parameter transforms the entire input matrix $X$, which means glmnet has to refit the model from scratch.
- Robyn is optimising **several competing objectives at once**, so there is no single derivative to follow.

### The objectives

| Objective | What it measures |
|-----------|------------------|
| **NRMSE** | Prediction error: RMSE divided by the range of $y$ |
| **DECOMP.RSSD** | "Business logic" error: the distance between each channel's share of **spend** and its share of **effect**. It penalises models that give almost all the credit to one small channel. |
| **MAPE.LIFT** | Calibration error against experiment results (lift tests), used only when calibration data is supplied |

### How the search works

```text
repeat for thousands of iterations:
    1. Nevergrad proposes a batch of candidate hyperparameter sets
    2. Robyn applies adstock + Hill to the media spend using each set
    3. glmnet fits a ridge regression for each candidate
    4. Each model is scored on NRMSE, DECOMP.RSSD (and MAPE.LIFT)
    5. Nevergrad mutates and recombines the best candidates
       to build a smarter next batch
```

The end result is a **Pareto front**: the set of models where no objective can be improved without making another one worse.

---

## 6. K-Means Clustering and Bootstrapping

### K-means clustering

Nevergrad can produce hundreds or thousands of Pareto-optimal models, too many to review by hand. Robyn runs **k-means clustering** on them, grouping models with **similar channel-level ROI (or CPA) profiles**. It then picks the best model from each cluster, so you only need to review a handful.

### Bootstrapping

Within each cluster, Robyn **bootstraps the channel ROI estimates** of the models in that cluster. It resamples them with replacement many times to see how much each channel's ROI varies.

The spread becomes a **confidence interval**. It shows whether a channel's ROI is a confident number, or one that would change noticeably with slightly different modelling choices.

---

## 7. nloptr: Budget Allocation

[nloptr](https://cran.r-project.org/package=nloptr) is the R interface to **NLopt**, a general non-linear optimisation library. Robyn uses it for the final **budget allocation**.

**The problem:** given each channel's fitted Hill saturation curve, find the spend split across channels that **maximises total predicted sales**, subject to a **fixed total budget** and per-channel lower and upper bounds.

The two algorithms work together:

| Algorithm | Role |
|-----------|------|
| **AUGLAG** (augmented Lagrangian) | The **outer loop**. It folds the budget and bound constraints into the objective as penalty terms and adjusts their weights over successive rounds. This makes it robust even with awkward constraints. |
| **SLSQP** (sequential least squares quadratic programming) | The **inner solver**. It solves each AUGLAG subproblem by approximating it as a sequence of small quadratic problems it can solve exactly, giving a precise local solution. |

In short, **AUGLAG handles the constraints** and **SLSQP finds the precise numbers**.

---

## Notation

| Symbol | Name | Meaning |
|--------|------|---------|
| $\sum$ | Sigma | Summation |
| $\lambda$ | Lambda | Ridge penalty strength |
| $\beta$ | Beta | Regression coefficient |
| $\alpha$ | Alpha | Hill shape parameter |
| $\gamma$ | Gamma | Hill half-saturation point |
| $\theta$ | Theta | Geometric adstock decay rate |

---

## References

- [Robyn on GitHub](https://github.com/facebookexperimental/Robyn)
- [Robyn documentation](https://facebookexperimental.github.io/Robyn/)
- [Prophet documentation](https://facebook.github.io/prophet/)
- [Nevergrad documentation](https://facebookresearch.github.io/nevergrad/)
- [glmnet documentation](https://glmnet.stanford.edu/)
- [NLopt algorithms](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/)
#   M e c h a n i c s - o f - R o b y n - f o r - M M M  
 