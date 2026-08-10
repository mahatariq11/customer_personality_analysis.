import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Directory setup for saving figures
os.makedirs('../reports/dashboard_screenshots', exist_ok=True)
sns.set_theme(style="whitegrid")

print("--- Step 1: Loading Dataset ---")
try:
    df = pd.read_csv('../data/marketing_campaign.csv', sep='\t')
except FileNotFoundError:
    df = pd.read_csv('../data/marketing_campaign.csv')

print(f"Dataset Loaded Successfully! Total Records: {len(df)}")

# Spending Feature Engineering
spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
df['MntTotal'] = df[spending_cols].sum(axis=1)

# Rule-Based Cluster Allocation
if 'Cluster' not in df.columns:
    conditions = [
        (df['MntTotal'] >= 1000) & (df['Income'] >= 60000),
        (df['MntTotal'] < 300) & (df['NumDealsPurchases'] >= 3),
        (df['Recency'] >= 75),
    ]
    choices = [0, 1, 2] # 0: Premium, 1: Budget, 2: At-Risk
    df['Cluster'] = np.select(conditions, choices, default=3) # 3: New/Emerging

cluster_names = {
    0: 'Premium Loyal Customers',
    1: 'Budget Buyers',
    2: 'At-Risk Customers',
    3: 'New & Emerging Buyers'
}
df['Business_Name'] = df['Cluster'].map(cluster_names)

# TASK 1: SUMMARY TABLE
print("\n--- TASK 1: Summary Table ---")
segment_summary = df.groupby(['Cluster', 'Business_Name']).size().reset_index(name='Customers')
segment_summary['Percentage'] = ((segment_summary['Customers'] / len(df)) * 100).round(1).astype(str) + '%'
print(segment_summary.to_string(index=False))

# TASK 11: DASHBOARD VISUALIZATIONS (FIXED WARNINGS)
print("\n--- Generating Clean Business Dashboard Charts ---")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Customer Personality Analysis - Business Insights Dashboard', fontsize=16, fontweight='bold')

# Chart 1: Customer Base Distribution
axes[0, 0].pie(segment_summary['Customers'], labels=segment_summary['Business_Name'], autopct='%1.1f%%', 
               colors=sns.color_palette("Set2"), startangle=140)
axes[0, 0].set_title("Customer Base Distribution by Segment", fontweight='bold')

# Chart 2: Total Spending Share by Segment
spending_share = df.groupby('Business_Name')['MntTotal'].sum().reindex(segment_summary['Business_Name'])
sns.barplot(x=spending_share.index, y=spending_share.values, hue=spending_share.index, ax=axes[0, 1], palette="Blues_d", legend=False)
axes[0, 1].set_title("Total Spending ($) Contribution by Segment", fontweight='bold')
axes[0, 1].set_ylabel("Total Spend ($)")
axes[0, 1].tick_params(axis='x', rotation=15)

# Chart 3: Recency (Risk Analysis)
recency_means = df.groupby('Business_Name')['Recency'].mean()
sns.barplot(x=segment_summary['Business_Name'], y=recency_means, hue=segment_summary['Business_Name'], ax=axes[1, 0], palette="Reds_d", legend=False)
axes[1, 0].set_title("Average Days Since Last Purchase (Risk Analysis)", fontweight='bold')
axes[1, 0].set_ylabel("Avg Recency (Days)")
axes[1, 0].tick_params(axis='x', rotation=15)

# Chart 4: Deals Purchase Dependency
deals_means = df.groupby('Business_Name')['NumDealsPurchases'].mean()
sns.barplot(x=segment_summary['Business_Name'], y=deals_means, hue=segment_summary['Business_Name'], ax=axes[1, 1], palette="Greens_d", legend=False)
axes[1, 1].set_title("Average Deal Purchases per Customer", fontweight='bold')
axes[1, 1].set_ylabel("Avg Deal Purchases")
axes[1, 1].tick_params(axis='x', rotation=15)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('../reports/dashboard_screenshots/business_dashboard.png', dpi=300)
plt.show()

print("\nDashboard image successfully saved to: reports/dashboard_screenshots/business_dashboard.png")
