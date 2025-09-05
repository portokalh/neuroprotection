import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from statannotations.Annotator import Annotator

# === Load Data ===
excel_path = "../data/Mouse_HFD_GLP1_June2025_CohortB.xlsx"
df = pd.read_excel(excel_path, sheet_name='Sheet1')
df.columns = [
    'Animal_ID', 'Cage', 'Sex', 'Genotype', 'DOB', 'Age_Years',
    'Age_Days', 'Age_Months', 'Ear_Marks', 'Group', 'Weight_Start',
    'Initial_Glucose', 'HFD_Start_Date', 'Weight_1mo', 'FoodWeight_1mo'
]

df['Weight_Start'] = pd.to_numeric(df['Weight_Start'], errors='coerce')
df['Weight_1mo'] = pd.to_numeric(df['Weight_1mo'], errors='coerce')
df['Age_Months'] = pd.to_numeric(df['Age_Months'], errors='coerce')
df_clean = df.dropna(subset=['Sex', 'Genotype', 'Weight_Start', 'Weight_1mo', 'Age_Months'])
df_clean['Weight_Change'] = df_clean['Weight_1mo'] - df_clean['Weight_Start']

# === Save Dir ===
results_dir = "../results"
os.makedirs(results_dir, exist_ok=True)

sns.set(style="whitegrid", context="talk")
genotypes = df_clean['Genotype'].unique()
pairs = [((g, 'F'), (g, 'M')) for g in genotypes]

# === Plot 1: Weight Change by Genotype and Sex ===
plt.figure(figsize=(10, 6))
ax = sns.violinplot(data=df_clean, x='Genotype', y='Weight_Change', hue='Sex',
                    palette='coolwarm', inner=None, cut=0)
sns.stripplot(data=df_clean, x='Genotype', y='Weight_Change', hue='Sex',
              dodge=True, color='black', alpha=0.5, jitter=True, marker='o', linewidth=0.5)

# Annotate stats
annot = Annotator(ax, pairs, data=df_clean, x='Genotype', y='Weight_Change', hue='Sex')
annot.configure(test='t-test_ind', text_format='star', loc='inside', verbose=0)
annot.apply_and_annotate()

plt.title("Body Weight Change After 1 Month by Genotype and Sex")
plt.ylabel("Weight Change (g)")
plt.xticks(rotation=45)
plt.legend(title='Sex', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weight_change_with_stats.png"), dpi=300)
plt.close()

# === Plot 2: Age (Months) by Genotype and Sex ===
plt.figure(figsize=(10, 6))
ax = sns.violinplot(data=df_clean, x='Genotype', y='Age_Months', hue='Sex',
                    palette='pastel', inner=None, cut=0)
sns.stripplot(data=df_clean, x='Genotype', y='Age_Months', hue='Sex',
              dodge=True, color='black', alpha=0.5, jitter=True, marker='o', linewidth=0.5)

annot = Annotator(ax, pairs, data=df_clean, x='Genotype', y='Age_Months', hue='Sex')
annot.configure(test='t-test_ind', text_format='star', loc='inside', verbose=0)
annot.apply_and_annotate()

plt.title("Mouse Age (Months) by Genotype and Sex")
plt.ylabel("Age (months)")
plt.xticks(rotation=45)
plt.legend(title='Sex', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "age_by_genotype_sex_with_stats.png"), dpi=300)
plt.close()

# === Plot 3: Grouped Barplot for Weight Start vs. 1mo ===
df_melted = pd.melt(
    df_clean,
    id_vars=['Genotype', 'Sex'],
    value_vars=['Weight_Start', 'Weight_1mo'],
    var_name='Timepoint',
    value_name='Weight'
)

plt.figure(figsize=(10, 6))
ax = sns.barplot(
    data=df_melted,
    x='Genotype', y='Weight',
    hue='Timepoint', ci='sd',
    palette='Set2'
)

# Optional: you could also do pairwise stats between Timepoints here

plt.title("Mean Weight at Start and After 1 Month by Genotype")
plt.ylabel("Weight (g)")
plt.xticks(rotation=45)
plt.xlabel("Genotype")
plt.legend(title="Timepoint", loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "Weight_1mo_vs_start_by_genotype.png"), dpi=300)
plt.close()

# === Done ===

# === Plot 3: Weight at Start and 1 Month, by Genotype and Sex ===
df_long = pd.melt(
    df_clean,
    id_vars=['Animal_ID', 'Genotype', 'Sex'],
    value_vars=['Weight_Start', 'Weight_1mo'],
    var_name='Timepoint',
    value_name='Weight'
)

# Define consistent order
timepoint_order = ['Weight_Start', 'Weight_1mo']

plt.figure(figsize=(12, 6))
ax = sns.violinplot(
    data=df_long,
    x='Genotype', y='Weight', hue='Timepoint',
    split=True, inner=None, palette='Set2',
    order=sorted(df_clean['Genotype'].unique()),
    hue_order=timepoint_order
)

sns.stripplot(
    data=df_long,
    x='Genotype', y='Weight', hue='Timepoint',
    dodge=True, color='black', alpha=0.5,
    jitter=True, linewidth=0.5, marker='o',
    order=sorted(df_clean['Genotype'].unique()),
    hue_order=timepoint_order
)

# Adjust legend to avoid duplication
handles, labels = ax.get_legend_handles_labels()
n = len(timepoint_order)
plt.legend(handles[:n], labels[:n], title='Timepoint', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.title("Mouse Weight at Start and After 1 Month by Genotype")
plt.ylabel("Weight (g)")
plt.xlabel("Genotype")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "Weight_1mo_vs_start_by_genotype_split.png"), dpi=300)

# === Plot 3: Violin Plot of Weight Start vs. 1mo by Genotype and Timepoint ===
df_long = pd.melt(
    df_clean,
    id_vars=['Animal_ID', 'Genotype', 'Sex'],
    value_vars=['Weight_Start', 'Weight_1mo'],
    var_name='Timepoint',
    value_name='Weight'
)

# Combine Genotype and Timepoint into a single label
df_long['Genotype_Timepoint'] = df_long['Genotype'] + " - " + df_long['Timepoint'].str.replace('Weight_', '')

plt.figure(figsize=(12, 6))
ax = sns.violinplot(
    data=df_long,
    x='Genotype_Timepoint', y='Weight',
    inner='box', palette='Set2', cut=0
)
sns.stripplot(
    data=df_long,
    x='Genotype_Timepoint', y='Weight',
    color='black', alpha=0.5, jitter=True, marker='o', linewidth=0.5
)

plt.title("Mouse Weight at Start and After 1 Month by Genotype")
plt.ylabel("Weight (g)")
plt.xlabel("Genotype and Timepoint")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "Weight_1mo_vs_start_by_genotype_2violins.png"), dpi=300)
plt.close()

plt.close()

print("Plots saved to:", results_dir)

import pandas as pd

# === Grouped Summary: count, mean age, mean weight ===
summary = df_clean.groupby(['Genotype', 'Sex']).agg(
    N=('Animal_ID', 'count'),
    Age_Mean=('Age_Months', 'mean'),
    Age_SD=('Age_Months', 'std'),
    Weight_Mean=('Weight_1mo', 'mean'),
    Weight_SD=('Weight_1mo', 'std')
).reset_index()

# === Format summary table for display/export ===
summary_out = summary.copy()
summary_out['Age (months)'] = summary['Age_Mean'].round(1).astype(str) + " +/- " + summary['Age_SD'].round(1).astype(str)
summary_out['Weight (g)'] = summary['Weight_Mean'].round(1).astype(str) + " +/- " + summary['Weight_SD'].round(1).astype(str)

# Keep only the relevant formatted columns
summary_out = summary_out[['Genotype', 'Sex', 'N', 'Age (months)', 'Weight (g)']]

# Save to Excel
summary_table_path = os.path.join(results_dir, "group_summary_table.xlsx")
summary_out.to_excel(summary_table_path, index=False)

print("Summary table saved to:", summary_table_path)
