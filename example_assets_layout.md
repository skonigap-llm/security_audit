
# Example assets layout

Create a folder:
`docs/assets`

Example files:
- `credit_score_trend.png`
- `credit_score_trend.caption.txt`
- `credit_score_trend.ocr.txt`
- `credit_score_trend.json`

Example `credit_score_trend.caption.txt`
```
Line chart showing average credit score increasing gradually from 2020 Q4 to 2021 Q4.
```

Example `credit_score_trend.ocr.txt`
```
x-axis: quarter
y-axis: average credit score
labels: 2020Q4, 2021Q1, 2021Q2, 2021Q3, 2021Q4
```

Example `credit_score_trend.json`
```json
{
  "source": "snowflake_visualization.py",
  "metric": "avg_credit_score",
  "modality": "image",
  "chart_type": "line"
}
```
