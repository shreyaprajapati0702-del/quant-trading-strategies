# Quantitative Trading Strategies

A systematic study of momentum-based trading strategies using historical market data, statistical analysis and quantitative backtesting.

## 1. Data and Exploratory Analysis

Historical daily data for **QQQ** and **SPY** was collected using `yfinance`, covering January 2015–December 2025.

The analysis includes adjusted closing prices, daily returns, logarithmic returns, return distributions, volatility, correlation and drawdown behaviour.

### Return Calculations

Simple daily returns:

$$
r_t = \frac{P_t}{P_{t-1}} - 1
$$

Logarithmic returns:

$$
r_t^{\log} = \ln\left(\frac{P_t}{P_{t-1}}\right)
$$

Cumulative returns:

$$
R_{\text{cum}} = \prod_{t=1}^{T}(1+r_t)-1
$$

### Risk and Dependence

Annualized volatility, assuming 252 trading days:

$$
\sigma_{\text{annual}} = \sigma_{\text{daily}}\sqrt{252}
$$

Return correlation:

$$
\rho_{X,Y} =
\frac{\operatorname{Cov}(r_X,r_Y)}
{\sigma_X\sigma_Y}
$$

## 2. Momentum Strategy: Moving Average Crossover

The first strategy uses two Simple Moving Averages (SMAs) to identify market trends.

For a window of length \(n\):

$$
SMA_n(t) = \frac{1}{n}\sum_{i=0}^{n-1}P_{t-i}
$$

Three parameter combinations were investigated:

| Strategy | Fast SMA | Slow SMA |
|---|---:|---:|
| Short-term | 10 | 30 |
| Medium-term | 20 | 50 |
| Long-term | 50 | 200 |

### Trading Logic

The binary trading signal is:

$$
s_t =
\begin{cases}
1, & SMA_{\text{fast}}(t)>SMA_{\text{slow}}(t)\\
0, & \text{otherwise}
\end{cases}
$$

The position is lagged by one trading day to avoid look-ahead bias:

$$
w_t=s_{t-1}
$$

Daily strategy returns before transaction costs:

$$
r_t^{\text{strategy}}=w_t r_t^{QQQ}
$$

The strategy takes long positions or remains in cash; it does not short the underlying asset.

## 3. Backtesting and Transaction Costs

Portfolio turnover is defined as:

$$
TO_t=|w_t-w_{t-1}|
$$

Transaction costs are modelled at 10 basis points per unit of turnover:

$$
C_t=0.001 \times TO_t
$$

Net strategy returns:

$$
r_t^{\text{net}} =
(1+r_t^{\text{strategy}})(1-C_t)-1
$$

Strategy performance is compared against a buy-and-hold QQQ benchmark.

## 4. Performance Evaluation

**Total Return**

$$
R_{\text{total}}=\prod_{t=1}^{T}(1+r_t)-1
$$

**Annualized Return**

$$
R_{\text{annual}}=
(1+R_{\text{total}})^{252/N}-1
$$

**Annualized Volatility**

$$
\sigma_{\text{annual}}=
\sigma_{\text{daily}}\sqrt{252}
$$

**Sharpe Ratio**

$$
S=\sqrt{252}\frac{\overline{r-r_f}}{\sigma_r}
$$

where \(r_f\) is the daily risk-free rate, assumed to be zero by default.

**Maximum
