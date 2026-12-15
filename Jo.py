# DATA MINING PROJECT - DUNNHUMBY: THE COMPLETE JOURNEY
# PREPROCESSING
# 1. IMPORT LIBRARIES & LOAD DATASETS
import pandas as pd
import numpy as np

Init_Transaction_Data = pd.read_csv(r"C:\Users\pkaur\Desktop\transaction_data.csv")
Init_Product = pd.read_csv(r"C:\Users\pkaur\Desktop\product.csv")
Init_Causal_Data = pd.read_csv(r"C:\Users\pkaur\Desktop\causal_data.csv")
Init_Coupon = pd.read_csv(r"C:\Users\pkaur\Desktop\coupon.csv")
Init_Coupon_Redempt = pd.read_csv(r"C:\Users\pkaur\Desktop\coupon_redempt.csv")
# 2. DATA REDUCTION - SELECT 100 STORES

unique_stores = Init_Transaction_Data["STORE_ID"].unique()
selected_stores = np.random.default_rng(42).choice(unique_stores, size=min(100, len(unique_stores)), replace=False)
Transaction_Data = Init_Transaction_Data[Init_Transaction_Data["STORE_ID"].isin(selected_stores)].copy()
selected_products = Transaction_Data["PRODUCT_ID"].unique()
Product = Init_Product[Init_Product["PRODUCT_ID"].isin(selected_products)].copy()
Causal_Data = Init_Causal_Data[(Init_Causal_Data["STORE_ID"].isin(selected_stores)) &(Init_Causal_Data["PRODUCT_ID"].isin(selected_products))].copy()
Coupon = Init_Coupon.drop_duplicates().copy()
Coupon_Redempt = Init_Coupon_Redempt.copy()
print("Selected stores:", len(selected_stores))
#------------------------------------------------------------
# CHECK ORIGINAL CAUSAL DATA COVERAGE

print("\n===== ORIGINAL CAUSAL DATA COVERAGE =====")

print("Unique stores:", Init_Causal_Data["STORE_ID"].nunique())
print("Unique weeks:", Init_Causal_Data["WEEK_NO"].nunique())

print("Week range:",
      Init_Causal_Data["WEEK_NO"].min(),
      "-",
      Init_Causal_Data["WEEK_NO"].max())

print("Unique store-week combinations:",
      Init_Causal_Data[["STORE_ID", "WEEK_NO"]]
      .drop_duplicates().shape[0])

print("Unique products:",
      Init_Causal_Data["PRODUCT_ID"].nunique())
#------------------------------------------------------------

# 3. DATA QUALITY CHECKS
Datasets_into_DF = {
    "Transaction": Transaction_Data,
    "Product": Product,
    "Causal": Causal_Data,
    "Coupon": Coupon,
    "Coupon Redempt": Coupon_Redempt }

for name, df in Datasets_into_DF.items():
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

# 4. QUANTITY OUTLIERS CHECK

print("\nQUANTITY STATISTICS:")
print(Transaction_Data["QUANTITY"].describe(percentiles=[0.90, 0.95, 0.99, 0.999]))
print("\nTop 10 largest quantities:")
print(Transaction_Data.nlargest(10, "QUANTITY")[["PRODUCT_ID", "QUANTITY", "SALES_VALUE", "STORE_ID", "WEEK_NO"]])
print("Zero quantities:", (Transaction_Data["QUANTITY"] == 0).sum())
print("Negative quantities:", (Transaction_Data["QUANTITY"] < 0).sum())
# 5. CAUSAL DATA - PROMOTIONAL VARIABLES

print("\nDisplay values:")
print(Causal_Data["display"].value_counts().head(10))
print("\nMailer values:")
print(Causal_Data["mailer"].value_counts().head(10))
Causal_Data["DISPLAY_PROMO"] = (Causal_Data["display"].astype(str).str.strip().ne("0").astype(int))
Causal_Data["MAILER_PROMO"] = (Causal_Data["mailer"].astype(str).str.strip().ne("0").astype(int))

Causal_Data["IS_PROMO"] = ((Causal_Data["DISPLAY_PROMO"] == 1) |(Causal_Data["MAILER_PROMO"] == 1)).astype(int)

print("\nPromotion variables:")
for col in ["DISPLAY_PROMO", "MAILER_PROMO", "IS_PROMO"]:
    print(f"\n{col}:")
    print(Causal_Data[col].value_counts())

# 6. TRANSACTION DATA AGGREGATION

Transaction_Agg = Transaction_Data.groupby(["PRODUCT_ID", "STORE_ID", "WEEK_NO"], as_index=False).agg(UNITS=("QUANTITY", "sum"),SALES_VALUE=("SALES_VALUE", "sum"),
RETAIL_DISC=("RETAIL_DISC", "sum"),COUPON_DISC=("COUPON_DISC", "sum"),COUPON_MATCH_DISC=("COUPON_MATCH_DISC", "sum"),TRANSACTIONS=("BASKET_ID", "nunique"))

print("\nTransaction Aggregated Shape:", Transaction_Agg.shape)

# 7. CAUSAL DATA AGGREGATION

Causal_Agg = Causal_Data.groupby(["PRODUCT_ID", "STORE_ID", "WEEK_NO"], as_index=False).agg(DISPLAY_PROMO=("DISPLAY_PROMO", "max"),MAILER_PROMO=("MAILER_PROMO", "max"),
IS_PROMO=("IS_PROMO", "max"))

print("Causal Aggregated Shape:", Causal_Agg.shape)
print("\nPromotional activity:")
print(Causal_Agg["IS_PROMO"].value_counts())

print("\nCausal duplicate keys:",Causal_Data.duplicated(subset=["PRODUCT_ID", "STORE_ID", "WEEK_NO"]).sum())
print("Aggregated duplicate keys:",Causal_Agg.duplicated(subset=["PRODUCT_ID", "STORE_ID", "WEEK_NO"] ).sum())

# 8. DATA INTEGRATION - MERGING DATASETS
Analysis_Data = Transaction_Agg.merge(Causal_Agg,on=["PRODUCT_ID", "STORE_ID", "WEEK_NO"],how="left")
#--------------------------------------------------------------------------------------------------------
# 8.1 HANDLE MISSING PROMOTION VALUES
Causal_Coverage = (Causal_Data[["STORE_ID", "WEEK_NO"]].drop_duplicates().assign(CAUSAL_COVERED=1))
Analysis_Data = Analysis_Data.merge(Causal_Coverage,on=["STORE_ID", "WEEK_NO"],how="left")
promo_columns = ["DISPLAY_PROMO", "MAILER_PROMO", "IS_PROMO"]
covered_rows = Analysis_Data["CAUSAL_COVERED"] == 1
Analysis_Data.loc[covered_rows, promo_columns] = (Analysis_Data.loc[covered_rows, promo_columns].fillna(0))

print("\nPromotion values after handling missing data:")
print(Analysis_Data["IS_PROMO"].value_counts(dropna=False))
# Remove temporary coverage column
Analysis_Data.drop(columns=["CAUSAL_COVERED"], inplace=True)
#-----------------------------------------------------------------------------------------------------------
Analysis_Data = Analysis_Data.merge(Product[["PRODUCT_ID", "DEPARTMENT", "COMMODITY_DESC", "BRAND"]], on="PRODUCT_ID", how="left")

# 9. MERGE COVERAGE CHECKS

causal_keys = Causal_Agg[["PRODUCT_ID", "STORE_ID", "WEEK_NO"]].drop_duplicates()

transaction_keys = Transaction_Agg[["PRODUCT_ID", "STORE_ID", "WEEK_NO"]]

check = transaction_keys.merge(causal_keys,on=["PRODUCT_ID", "STORE_ID", "WEEK_NO"],how="left",indicator=True)

print("\nMerge coverage:")
print(check["_merge"].value_counts())
print("\nPromotion matching:")
print(Analysis_Data["IS_PROMO"].value_counts(dropna=False))
print("\nMissing promotion records:",Analysis_Data["IS_PROMO"].isna().sum())

transaction_stores = set(Transaction_Agg["STORE_ID"].unique())
causal_stores = set(Causal_Agg["STORE_ID"].unique())

print("\nCommon stores:", len(transaction_stores & causal_stores))
print("Transaction stores:", len(transaction_stores))
print("Causal stores:", len(causal_stores))
print("\nProducts missing from Causal:",len(set(Transaction_Agg["PRODUCT_ID"].unique()) -set(Causal_Agg["PRODUCT_ID"].unique())))
print("\nWeeks missing from Causal:",sorted(set(Transaction_Agg["WEEK_NO"].unique()) -set(Causal_Agg["WEEK_NO"].unique())))
# 10. FINAL ANALYSIS DATA VALIDATION

print("\n===== FINAL ANALYSIS DATA =====")
print("Analysis Data Shape:", Analysis_Data.shape)
print("\nMissing values:")
print(Analysis_Data.isnull().sum())
print("\nDuplicate keys:",Analysis_Data.duplicated(subset=["PRODUCT_ID", "STORE_ID", "WEEK_NO"]).sum())
print("\nUnique products:", Analysis_Data["PRODUCT_ID"].nunique())
print("Unique stores:", Analysis_Data["STORE_ID"].nunique())
print("Unique weeks:", Analysis_Data["WEEK_NO"].nunique())
print("\nFirst 10 records:")
print(Analysis_Data.head(10))
print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")