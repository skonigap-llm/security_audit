import matplotlib.pyplot as plt
from snowflake_connector import run_query, get_table_name

table = get_table_name()

df = run_query(f"""
SELECT ORIGINATIONVINTAGE, COUNT(*) as total
FROM {table}
GROUP BY ORIGINATIONVINTAGE
ORDER BY ORIGINATIONVINTAGE
""")

plt.figure()
plt.plot(df.iloc[:,0], df.iloc[:,1])
plt.xticks(rotation=45)
plt.title("Loan Origination Trend")
plt.savefig("outputs/origination_trend.png")
plt.close()