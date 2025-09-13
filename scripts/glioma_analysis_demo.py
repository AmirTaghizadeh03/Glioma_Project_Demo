# ==============================
# Glioma Multi-Omics Data Processing
# ==============================

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import umap
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# 1. Paths
# ------------------------------
base_dir = r"C:\Users\Asus\Desktop\Glioma_Project_Demo"
raw_dir = os.path.join(base_dir, "data", "raw")
processed_dir = os.path.join(base_dir, "data", "processed")
results_dir = os.path.join(base_dir, "results")
figures_dir = os.path.join(base_dir, "figures")

os.makedirs(processed_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)
os.makedirs(figures_dir, exist_ok=True)

# ------------------------------
# 2. Load Raw Data
# ------------------------------
clinical_file = os.path.join(raw_dir, "Human__TCGA_GBMLGG__MS__Clinical__Clinical__01_28_2016__BI__Clinical__Firehose.tsi")
clinical_df = pd.read_csv(clinical_file, sep="\t", index_col=0)

rna_file = os.path.join(raw_dir, "Human__TCGA_GBMLGG__UNC__RNAseq__HiSeq_RNA__01_28_2016__BI__Gene__Firehose_RSEM_log2.cct")
rna_df = pd.read_csv(rna_file, sep="\t", index_col=0)

cnv_file = os.path.join(raw_dir, "Human__TCGA_GBMLGG__BI__SCNA__SNP_6.0__01_28_2016__BI__Gene__Firehose_GISTIC2.cct")
cnv_df = pd.read_csv(cnv_file, sep="\t", index_col=0)

mutation_file = os.path.join(raw_dir, "Human__TCGA_GBMLGG__WUSM__Mutation__GAIIx__01_28_2016__BI__Gene__Firehose_MutSig2CV(1).cbt")
mutation_df = pd.read_csv(mutation_file, sep="\t", index_col=0)

# ------------------------------
# 3. Align Patients Across Datasets
# ------------------------------
common_patients = list(
    set(clinical_df.columns) & set(rna_df.columns) & set(cnv_df.columns) & set(mutation_df.columns)
)

clinical_common = clinical_df[common_patients].transpose()
rna_common = rna_df[common_patients]
cnv_common = cnv_df[common_patients]
mutation_common = mutation_df[common_patients]

# ------------------------------
# 4. Merge Multi-Omics Data
# ------------------------------
clinical_common.index.name = "patient_id"

combined_matrix = pd.concat([
    clinical_common.reset_index(drop=True),
    rna_common.transpose().reset_index(drop=True),
    cnv_common.transpose().reset_index(drop=True),
    mutation_common.transpose().reset_index(drop=True)
], axis=1)

multiomics_file = os.path.join(processed_dir, "multiomics_final.csv")
combined_matrix.to_csv(multiomics_file, index=False)
print("Multi-omics dataset saved successfully!")

# ------------------------------
# 5. Dimensionality Reduction & Clustering
# ------------------------------
numeric_data = combined_matrix.select_dtypes(include=[np.number])
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_data)

pca = PCA(n_components=50, random_state=42)
pca_data = pca.fit_transform(scaled_data)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_embeddings = reducer.fit_transform(pca_data)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(umap_embeddings)

combined_matrix['UMAP1'] = umap_embeddings[:, 0]
combined_matrix['UMAP2'] = umap_embeddings[:, 1]
combined_matrix['Cluster'] = clusters

plt.figure(figsize=(10, 8))
sns.scatterplot(
    x='UMAP1', y='UMAP2',
    hue='Cluster',
    palette='tab10',
    data=combined_matrix,
    s=50
)
plt.title("UMAP projection of Glioma Multi-Omics data")
plt.savefig(os.path.join(figures_dir, "umap_clusters.png"), dpi=300)
plt.show()

clustered_file = os.path.join(processed_dir, "multiomics_clustered.csv")
combined_matrix.to_csv(clustered_file, index=False)
print("Clustered multi-omics dataset saved successfully!")

# ==============================
# 6. Survival Analysis
# ==============================
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# Make sure survival columns exist
if {"overall_survival", "status", "gender"}.issubset(clinical_common.columns):
    # Prepare survival dataframe
    survival_df = clinical_common[["overall_survival", "status", "gender"]].copy()

    # Convert to numeric
    survival_df["overall_survival"] = pd.to_numeric(survival_df["overall_survival"], errors="coerce")
    survival_df["status"] = pd.to_numeric(survival_df["status"], errors="coerce")

    # Drop missing values
    survival_df = survival_df.dropna(subset=["overall_survival", "status", "gender"])
    print(f"Number of patients with valid survival data: {len(survival_df)}")

    # --------------------------
    # Kaplan-Meier (All patients)
    # --------------------------
    kmf = KaplanMeierFitter()
    T = survival_df["overall_survival"]
    E = survival_df["status"]

    kmf.fit(T, event_observed=E, label="All Patients")

    plt.figure(figsize=(8, 6))
    kmf.plot(ci_show=True)
    plt.title("Kaplan-Meier Survival Curve (All Patients)")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.grid(True)
    plt.savefig(os.path.join(figures_dir, "km_all_patients.png"), dpi=300)
    plt.show()

    # --------------------------
    # Kaplan-Meier by Gender
    # --------------------------
    plt.figure(figsize=(8, 6))
    for gender, subset in survival_df.groupby("gender"):
        kmf = KaplanMeierFitter()
        T = subset["overall_survival"]
        E = subset["status"]
        kmf.fit(T, event_observed=E, label=f"Gender: {gender}")
        kmf.plot(ci_show=False)

    plt.title("Kaplan-Meier Survival Curves by Gender")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, "km_by_gender.png"), dpi=300)
    plt.show()

    # --------------------------
    # Log-rank Test (Male vs Female)
    # --------------------------
    male = survival_df[survival_df["gender"].str.lower() == "male"]
    female = survival_df[survival_df["gender"].str.lower() == "female"]

    if len(male) > 0 and len(female) > 0:
        results = logrank_test(
            male["overall_survival"], female["overall_survival"],
            event_observed_A=male["status"], event_observed_B=female["status"]
        )
        print("Log-rank test p-value (Male vs Female):", results.p_value)
    else:
        print("⚠ Not enough data for log-rank test by gender.")

else:
    print("⚠ Required survival columns not found in clinical data.")

# ==============================
# 7. Survival Analysis by Clusters
# ==============================
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# مطمئن بشیم که Cluster و survival موجوده
if {"Cluster"}.issubset(combined_matrix.columns) and {"overall_survival", "status"}.issubset(clinical_common.columns):
    # Survival DF
    survival_df = clinical_common[["overall_survival", "status"]].copy()
    survival_df["Cluster"] = combined_matrix["Cluster"].values

    # Convert to numeric
    survival_df["overall_survival"] = pd.to_numeric(survival_df["overall_survival"], errors="coerce")
    survival_df["status"] = pd.to_numeric(survival_df["status"], errors="coerce")

    # Drop NA
    survival_df = survival_df.dropna(subset=["overall_survival", "status", "Cluster"])
    print(f"Number of patients with valid survival+cluster data: {len(survival_df)}")

    # --------------------------
    # Kaplan-Meier by Cluster
    # --------------------------
    plt.figure(figsize=(8, 6))
    kmf = KaplanMeierFitter()

    for cluster_id, subset in survival_df.groupby("Cluster"):
        T = subset["overall_survival"]
        E = subset["status"]
        kmf.fit(T, event_observed=E, label=f"Cluster {cluster_id}")
        kmf.plot(ci_show=False)

    plt.title("Kaplan-Meier Survival Curves by Clusters")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, "km_by_clusters.png"), dpi=300)
    plt.show()

    # --------------------------
    # Log-rank test (between clusters)
    # --------------------------
    # Pairwise log-rank tests
    unique_clusters = survival_df["Cluster"].unique()
    from itertools import combinations
    for c1, c2 in combinations(unique_clusters, 2):
        s1 = survival_df[survival_df["Cluster"] == c1]
        s2 = survival_df[survival_df["Cluster"] == c2]
        results = logrank_test(
            s1["overall_survival"], s2["overall_survival"],
            event_observed_A=s1["status"], event_observed_B=s2["status"]
        )
        print(f"Log-rank test p-value (Cluster {c1} vs Cluster {c2}): {results.p_value}")

else:
    print("⚠ Cluster or survival columns not found.")

# ==============================
# 8. Survival Analysis by Histological Type
# ==============================
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt

# ------------------------------
# Prepare survival data
# ------------------------------
survival_df = clinical_common[["overall_survival", "status", "histological_type"]].dropna()

# تبدیل به عددی برای جلوگیری از خطا
survival_df["overall_survival"] = pd.to_numeric(survival_df["overall_survival"], errors="coerce")
survival_df["status"] = pd.to_numeric(survival_df["status"], errors="coerce")
survival_df = survival_df.dropna(subset=["overall_survival", "status", "histological_type"])

print(f"Number of patients with valid survival + histology data: {len(survival_df)}")

# ------------------------------
# Kaplan-Meier by histological type
# ------------------------------
plt.figure(figsize=(10, 8))
kmf = KaplanMeierFitter()

for hist_type, subset in survival_df.groupby("histological_type"):
    T = subset["overall_survival"]
    E = subset["status"]
    kmf.fit(T, event_observed=E, label=str(hist_type))
    kmf.plot(ci_show=False)

plt.title("Kaplan-Meier Survival Curves by Histological Type")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.grid(True)
plt.legend(title="Histology")
plt.savefig(os.path.join(figures_dir, "km_by_histology.png"), dpi=300)
plt.show()

# ------------------------------
# Pairwise log-rank tests
# ------------------------------
hist_types = survival_df["histological_type"].unique()
logrank_results = []

for i in range(len(hist_types)):
    for j in range(i+1, len(hist_types)):
        group1 = survival_df[survival_df["histological_type"] == hist_types[i]]
        group2 = survival_df[survival_df["histological_type"] == hist_types[j]]

        result = logrank_test(
            group1["overall_survival"], group2["overall_survival"],
            event_observed_A=group1["status"], event_observed_B=group2["status"]
        )
        logrank_results.append({
            "Group1": hist_types[i],
            "Group2": hist_types[j],
            "p-value": result.p_value
        })
        print(f"Log-rank test {hist_types[i]} vs {hist_types[j]}: {result.p_value}")

# Save results to CSV
logrank_df = pd.DataFrame(logrank_results)
logrank_file = os.path.join(results_dir, "logrank_histology.csv")
logrank_df.to_csv(logrank_file, index=False)
print(f"Log-rank test results saved to {logrank_file}")

print(survival_df["histological_type"].unique())

# ==============================
# 9. Survival Analysis: GBM vs Non-GBM
# ==============================
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt

# تعریف گروه GBM
gbm_types = ["untreatedprimary(denovo)gbm", "glioblastomamultiforme(gbm)"]
survival_df["GBM_group"] = survival_df["histological_type"].apply(lambda x: "GBM" if x in gbm_types else "Non-GBM")

# Kaplan-Meier
plt.figure(figsize=(8, 6))
kmf = KaplanMeierFitter()

for grp, subset in survival_df.groupby("GBM_group"):
    T = subset["overall_survival"]
    E = subset["status"]
    kmf.fit(T, event_observed=E, label=grp)
    kmf.plot(ci_show=False)

plt.title("Kaplan-Meier Survival Curves: GBM vs Non-GBM")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(figures_dir, "km_gbm_vs_non_gbm.png"), dpi=300)
plt.show()

# Log-rank Test
gbm = survival_df[survival_df["GBM_group"] == "GBM"]
non_gbm = survival_df[survival_df["GBM_group"] == "Non-GBM"]

if len(gbm) > 0 and len(non_gbm) > 0:
    result = logrank_test(
        gbm["overall_survival"], non_gbm["overall_survival"],
        event_observed_A=gbm["status"], event_observed_B=non_gbm["status"]
    )
    print("Log-rank test p-value (GBM vs Non-GBM):", result.p_value)
else:
    print("⚠ Not enough data for GBM vs Non-GBM log-rank test.")

# ==============================
# Save GBM vs Non-GBM log-rank result
# ==============================
gbm_non_gbm_result = {
    "Group1": "GBM",
    "Group2": "Non-GBM",
    "p-value": result.p_value
}
gbm_non_gbm_df = pd.DataFrame([gbm_non_gbm_result])
gbm_non_gbm_file = os.path.join(results_dir, "logrank_gbm_vs_non_gbm.csv")
gbm_non_gbm_df.to_csv(gbm_non_gbm_file, index=False)
print(f"Log-rank GBM vs Non-GBM results saved to {gbm_non_gbm_file}")

# Step 10: Save processed data and results

import os

# Create folders if they don't exist
os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# 1. Save processed survival dataframe
survival_df.to_csv("data/processed/survival_processed.csv", index=False)

# 2. Save clustering results (if you had clustering in earlier steps)
if "cluster" in survival_df.columns:
    survival_df.to_csv("results/survival_with_clusters.csv", index=False)

# 3. Save histology-based survival analysis results
histology_results = pd.DataFrame({
    "Group": ["GBM", "Non-GBM"],
    "N": [len(survival_df[survival_df['histological_type'].str.contains("gbm", case=False)]),
          len(survival_df[~survival_df['histological_type'].str.contains("gbm", case=False)])],
    "Median_Survival": [
        survival_df[survival_df['histological_type'].str.contains("gbm", case=False)]["overall_survival"].median(),
        survival_df[~survival_df['histological_type'].str.contains("gbm", case=False)]["overall_survival"].median()
    ]
})

histology_results.to_csv("results/histology_survival_summary.csv", index=False)

# 4. Save Kaplan–Meier plots (if they were generated)
# Example: fig.savefig("figures/km_histology.png")

print("✅ Step 10 completed: Processed data and results saved successfully.")
