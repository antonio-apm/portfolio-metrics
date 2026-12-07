# Copula Modeling of Portfolio Tail Risk
## Portfolio Risk Management Dashboard 
### Website: https://portfoliometrics-dashboard.streamlit.app
- Individual security returns are modelled using stationary probability distributions and dependence is modelled through an elliptical copula. 
- More details on methodology on the website and at the bottom of this README.
## Monte Carlo study of tail risk
- Estimate the expected shortfall (ES) and value-at-risk (VaR) of your stock portfolio.
### Stress test portfolio under increased concentration risk
- Apply stress to the dependence of your holdings to forecast risk under market crash scenarios.
![Figure 1](figures/fig1.png)
## Analyze in-sample risk and return across assets
- Compare risk and return metrics across different assets and from the combined portfolio
  - Mean return, volatility, skewness, kurtosis, Sharpe ratio, Sortino ratio
- Visualize risk-return tradeoff and diversification benefits with plot of empirical tail risk vs. mean return.
![Figure 2](figures/fig2.png)
- Understand portfolio concentration with correlation matrix and look at performance drivers with cumulative price plots
## Methodology
![Figure 3](figures/fig3.png)
