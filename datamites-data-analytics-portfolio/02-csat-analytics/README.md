# Project 2 - CSAT Analytics (Customer Service Calls)

**Question:** what patterns in 32,941 customer-service calls can improve service and customer satisfaction?

**Tools:** Python (cleaning, statistics), SQL, Power BI, DAX.

## Data
Table `CSAT`, 32,941 call records and 13 columns, 1 to 31 Oct 2020. Provided by DataMites and not included here (the `.pbix` file contains the loaded data).

## Data preparation
- Unified two date formats (MM/DD/YYYY and MM-DD-YYYY) into one date field.
- A CSAT score of 0 means no survey answer (62.7% of calls), so averages use only the 12,271 scored calls.
- 31 Oct 2020 has 1 call against about 1,098 on other days, so it is flagged as an incomplete day and excluded from daily averages.

## Key results
- Average CSAT **5.55 / 10**; survey response rate **37.3%**; negative sentiment **52%**; handled within SLA **63%**; average call duration 25 minutes.
- **Sentiment is the strongest driver of CSAT**: the average rises from 2.46 (Very Negative) to 9.49 (Very Positive).
- Billing Questions are **71% of all calls**.
- Channel, call reason, call centre and SLA category differ very little in CSAT (gaps of 0.14 points or less).
- Call volume is steady at about 1,098 calls a day, with no weekday pattern.

![Dashboard](screenshots/01_full_dashboard.png)

## Files
- `Insights_Report.docx` - written insights report with recommendations
- `Presentation.pptx` - 14-slide presentation
- `CSAT_Dashboard.pbix` - Power BI dashboard (open in Power BI Desktop)
- `screenshots/` - individual dashboard visuals
