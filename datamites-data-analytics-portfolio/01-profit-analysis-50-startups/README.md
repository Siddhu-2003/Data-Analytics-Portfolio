# Project 1 - Profit Analysis of 50 Startups

**Question:** how do R&D, Administration and Marketing spend affect a startup's profit, and what profit should two new spending plans produce?

**Tools:** MySQL (data extraction), Python (pandas, SciPy, scikit-learn), Power BI.

## Data
Table `startup` with 50 rows and 5 columns (R&D Spend, Administration, Marketing Spend, State, Profit); 17 California, 16 Florida and 17 New York startups. No missing values or duplicates. Provided by DataMites as a MySQL table and not included here.

## Method
1. Extracted the table from MySQL, cleaned and explored it (correlations, state comparison, R&D quartiles).
2. Fitted a multiple linear regression and checked it with 5-fold cross-validation, VIF, residual checks and a simpler R&D-only model.
3. Predicted profit for the two spending plans with 95% prediction intervals.
4. Built a Power BI dashboard, a written report and a presentation.

## Key results
- Profit = 50,122 + 0.8057 x R&D - 0.0268 x Administration + 0.0272 x Marketing.
- **R-squared 0.9507**, cross-validated R-squared 0.934.
- R&D is the only significant driver: about **$0.81 of extra profit per $1 of R&D** (p < 0.001). Marketing (p = 0.105) and Administration (p = 0.60) are not significant. State adds nothing (ANOVA p = 0.57).
- Predicted profit for both plans is about $70,000 (95% interval roughly $51,000 to $89,000).

![Dashboard](screenshots/01_full_dashboard.png)

## Files
- `Analysis_Report.docx` - full written report
- `Presentation.pptx` - slides
- `profit_regression.py` - regression script (usage: `python profit_regression.py startup.csv`)
- `regression_output.txt` - model output
- `screenshots/` - dashboard visuals

**Limits:** only 50 observations; results show association, not cause and effect.
