# Project 4 - Customer Segmentation (Client Project)

**Questions:** (1) which categories should get discounts, (2) how does card spending vary by age, season and location, and (3) how can customers be grouped for targeted campaigns?

**Tools:** Python (pandas, SciPy, scikit-learn, Matplotlib), Power BI, DAX.

## Data
Table `shopping_trends`, 3,900 customers and 18 columns (matches the brief). No missing values or duplicates. Not included here; export the table to CSV and run the script below on it.

## Key results
- The average purchase is **$255.48** and barely differs by category, season, location, payment method, age group, gender or frequency. Only 1 of 20 statistical tests was significant at 5%, which is about what chance alone produces; none survives a multiple-testing correction.
- Discounts are used in **48.6%** of purchases, evenly across categories, and do not change spend. Recommendation: test a discount in Accessories and Electronics (the weakest categories) against a control group; keep Clothing at full price.
- Card payments are **40.4%** of purchases and 40.7% of revenue; card spending does not depend on age, season or city.
- Clustering on age, spend, rating, previous purchases and frequency gives **6 segments**. The most valuable to fix first is Segment 2 (17% of customers, 26% of revenue, average purchase $385, rating 1.7).
- **Honest limit:** the silhouette score is 0.16, the same as for shuffled data. The segments are a practical grouping, not natural clusters, so campaigns should be tested rather than assumed.

![Customer segments](charts/08_cluster_pca.png)
![Segment profile](charts/09_cluster_profile.png)

## Files
- `Analysis_Report.docx` - full report with recommendations
- `Presentation.pptx` - presentation
- `scripts/seg_analyse.py` - cleaning, statistical tests, clustering and charts (`python seg_analyse.py shopping_trends.csv`; needs `pandas numpy scipy scikit-learn matplotlib`)
- `charts/` - analysis charts
- `dashboard/` - Power BI DAX measures and expected dashboard values
- `data_notes.txt` - notes on the data

## Add here
Power BI dashboard screenshots and the `.pbix` file go in `dashboard/`.
