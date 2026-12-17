import pandas as pd








# Φόρτωση συναλλαγών


transactions = pd.read_csv("Dataset/transaction_data.csv", usecols=["PRODUCT_ID", "STORE_ID", "WEEK_NO", "QUANTITY"])

# Επιλογή 5 καταστημάτων με τις περισσότερες συναλλαγές

selected_stores = (transactions["STORE_ID"].value_counts().head(5).index)

transactions = transactions[transactions["STORE_ID"].isin(selected_stores)].copy()

# Επιλογή 50 προϊόντων με τις περισσότερες πωλήσεις
selected_products = (transactions.groupby("PRODUCT_ID")["QUANTITY"].sum().nlargest(50).index)

transactions = transactions[transactions["PRODUCT_ID"].isin(selected_products)].copy()

print("Συναλλαγές μετά τον περιορισμό:", len(transactions))



# 2. Υπολογισμός εβδομαδιαίων πωλήσεων

keys = ["PRODUCT_ID", "STORE_ID", "WEEK_NO"]

weekly_sales = (transactions.groupby(keys, as_index=False)["QUANTITY"].sum().rename(columns={"QUANTITY": "WEEKLY_QUANTITY"}))




#Τμηματική φόρτωση causal_data.csv


causal_chunks = []

for chunk in pd.read_csv("Dataset/causal_data.csv",usecols=keys + ["display", "mailer"],chunksize=500_000):

    # Κρατάμε μόνο τα επιλεγμένα προϊόντα και καταστήματα
    chunk = chunk[
        chunk["STORE_ID"].isin(selected_stores) &
        chunk["PRODUCT_ID"].isin(selected_products)
    ]

    if not chunk.empty:
        causal_chunks.append(chunk)

causal = pd.concat(causal_chunks, ignore_index=True)

print("Εγγραφές causal μετά τον περιορισμό:", len(causal))




# Κανονικοποίηση κωδικών


causal["display"] = (causal["display"].astype(str).str.strip().str.upper())

causal["mailer"] = (causal["mailer"].astype(str).str.strip().str.upper())







#  One-hot encoding


# φτιαχνω στηλες για καθε μια τιμη του display και του mailer οπου συμπληρωνονται με 0 ή 1
display_dummies = pd.get_dummies(causal["display"],prefix="DISPLAY",dtype="int8")

mailer_dummies = pd.get_dummies(causal["mailer"],prefix="MAILER",dtype="int8")

causal_features = pd.concat([causal[keys].reset_index(drop=True), display_dummies, mailer_dummies],axis=1)




# Ενοποίηση διπλότυπων


# Η μορφη του casual_agg ειναι 
# PRODUCT_ID	STORE_ID	WEEK_NO	DISPLAY_0	DISPLAY_1	DISPLAY_2	...	DISPLAY_A	MAILER_0	MAILER_A	MAILER_D	...	MAILER_Z

causal_agg = causal_features.groupby(keys,as_index=False,sort=False).max()






# Αν υπάρχει άλλος κωδικός εκτός του 0 σε καποια τιμη του των στειλων για καθε πιθανει τιμη των display/mailer τοτε κανουμε την τιμη του display/mailer_0 = 0 ,
# αφαιρούμε την ένδειξη 0 από την ίδια ομάδα.

display_columns = [c for c in causal_agg.columns if c.startswith("DISPLAY_") and c != "DISPLAY_0"]

mailer_columns = [c for c in causal_agg.columns if c.startswith("MAILER_") and c != "MAILER_0"]

if "DISPLAY_0" in causal_agg.columns and display_columns:
    causal_agg["DISPLAY_0"] = (causal_agg[display_columns].max(axis=1) == 0).astype("int8")

if "MAILER_0" in causal_agg.columns and mailer_columns:
    causal_agg["MAILER_0"] = (
        causal_agg[mailer_columns].max(axis=1) == 0
    ).astype("int8")



# Έλεγχος διπλότυπων


duplicates = causal_agg.duplicated(subset=keys)

print("Διπλότυπα μετά την επεξεργασία:", duplicates.sum())



# Συνένωση datasets

final_dataset = pd.merge(
    weekly_sales,
    causal_agg,
    on=keys,
    how="left",
    validate="one_to_one"
)



print("\n Διαστάσεις τελικού dataset:", final_dataset.shape)




# Αντικατάσταση των NaN στις στήλες προωθητικών ενεργειών με 0

promotion_columns = [
    col for col in final_dataset.columns
    if col.startswith("DISPLAY_") or col.startswith("MAILER_")
]

final_dataset[promotion_columns] = (
    final_dataset[promotion_columns].fillna(0).astype("int8")
)




# Complitness
# Τωρα πρεπει να φτιαξω για καθε συνδυασμο product, store μια εγγραφη για καθε βδομαδα.
# Για να το πετυχω αυτο πρεπει να μαθω αρχικα το διαστημα των βδομαδων πχ [2-77]

# Εύρεση πρώτης και τελευταίας εβδομάδας
min_week = final_dataset["WEEK_NO"].min()
max_week = final_dataset["WEEK_NO"].max()

# Δημιουργία συνεχόμενων εβδομάδων
all_weeks = pd.DataFrame({
    "WEEK_NO": range(min_week, max_week + 1)
})







# Φτιαχνω ολους τους μοναδικους συνδυασμους προϊόντων και καταστημάτων
product_store_combinations = final_dataset[
    ["PRODUCT_ID", "STORE_ID"]
].drop_duplicates()

print("Product-store combinations:")
print(product_store_combinations.shape)


# Περιεχει ολους τους συνδιασμους απο το keys για ολες τις βδομαδες 
calendar = product_store_combinations.merge(
    all_weeks,
    how="cross"
)

print("Calendar shape:", calendar.shape)



# Ενωνω το "προιγουμενο" πληρες data set με τις νεες εγγραφες που υπολογισα

full_dataset = calendar.merge(
    final_dataset,
    on=keys,
    how="left",
    validate="one_to_one"
)

print("Full dataset shape:", full_dataset.shape)




# Αφου πλεον εχω πετυχει το να φτιαξω για καθε συνδυασμο product, store μια εγγραφη για καθε βδομαδα,
# πρεπει να φτιαξω ξανα το προβλημα με τις NaN τιμες. Μετα την ενωση που πηρα το νεο "πληρες" dataset,
# για τις νεες εγγραφες που εφτιαξα οι τιμες τους για τις στειλες display, WEEKLY_QUANTITY και mailer ειναι NaN.

# Για τις NaN τιμες του WEEKLY_QUANTITY θα βαλω τιμη 0 στην θεση τους γιατι ειναι made up εγγραφες και δεν εχουν γινει πραγματικες πολυσεις
full_dataset["WEEKLY_QUANTITY"] = (
    full_dataset["WEEKLY_QUANTITY"].fillna(0)
)



# Για τις NaN τιμες των display και mailer κανω την εξης υποθεση : Εάν ένας συνδυασμός PRODUCT_ID, STORE_ID, WEEK_NO
# δεν υπάρχει στο causal_data.csv, τότε θεωρούμε ότι δεν καταγράφηκε κάποια προωθητική ενέργεια για το συγκεκριμένο
# προϊόν, κατάστημα και εβδομάδα. Επομένως, οι αντίστοιχες μεταβλητές DISPLAY και MAILER θα λάβουν τιμή 0.

# Αντικατάσταση NaN με 0
full_dataset[promotion_columns] = (
    full_dataset[promotion_columns].fillna(0)
)


print(full_dataset)




######################################### Feature Engineering #######################################################

# ταξινομω τα δεδομενα, χριαζεται για τον υπολογισμο των χαρακτηριστικων 
full_dataset = full_dataset.sort_values(
    ["PRODUCT_ID", "STORE_ID", "WEEK_NO"]
).reset_index(drop=True)


# 
group = full_dataset.groupby(
    ["PRODUCT_ID", "STORE_ID"]
)["WEEKLY_QUANTITY"]




# QUANTITY_LAG_1
full_dataset["QUANTITY_LAG_1"] = group.shift(1)


# QUANTITY_LAG_2
full_dataset["QUANTITY_LAG_2"] = group.shift(2)

# QUANTITY_LAG_3
full_dataset["QUANTITY_LAG_3"] = group.shift(3)


# QUANTITY_LAG_4
full_dataset["QUANTITY_LAG_4"] = group.shift(4)



# QUANTITY_ROLLING_MEAN_4
full_dataset["QUANTITY_ROLLING_MEAN_4"] = (
    group.transform(
        lambda s: s.shift(1).rolling(window=4, min_periods=4).mean()
    )
)

# QUANTITY_ROLLING_MEAN_8
full_dataset["QUANTITY_ROLLING_MEAN_8"] = (
    group.transform(
        lambda s: s.shift(1).rolling(window=8, min_periods=8).mean()
    )
)


# Φτιαχνω το προβλημα με τα NaN "κοβοντας" τις πρωτες 8 βδομαδες απο το dataset 

features_to_check = [
    "QUANTITY_LAG_1",
    "QUANTITY_LAG_2",
    "QUANTITY_LAG_3",
    "QUANTITY_LAG_4",
    "QUANTITY_ROLLING_MEAN_4",
    "QUANTITY_ROLLING_MEAN_8"
]



model_dataset = full_dataset.dropna(
    subset=features_to_check
).copy()





