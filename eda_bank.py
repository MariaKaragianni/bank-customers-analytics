import pandas as pd
import seaborn as sns
import math
import matplotlib.pyplot as plt  

# --- Φόρτωση του CSV ---
df = pd.read_csv("bank.csv", sep=",")
print(df.head())
print(df.info()) 
print(df['deposit'].value_counts())

# --- [1] Επισκόπηση Δεδομένων(Data Overview) --- 

print("----- Σχήμα δεδομένων (rows, columns) -----")
print(df.shape)

print("\n----- Πληροφορίες για τις στήλες -----")
print(df.info())

print("\n----- Βασικά στατιστικά αριθμητικών πεδίων -----")
print(df.describe().T) # .T για τις στήλες κάθετα

print("\n----- 'Ελεγχος για Missing Values -----")
print(df.isnull().sum())

# --- [2] Ανάλυση του target και αριθμητικών μεταβλητών ---

# Theme & colors
sns.set_theme(style="whitegrid", palette="deep")


# --- [3] Κατανομή του target (yes/no) --- 
plt.figure(figsize=(4,4))
sns.countplot(data=df, x='deposit', hue='deposit', palette=['#78be78', '#c4586d'],  legend=False)
plt.title('Κατανομή στόχου (Deposit)', fontsize=14, fontweight='bold')
plt.xlabel('Απάντηση πελάτη', fontsize=12)
plt.ylabel('Πλήθος', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# --- [4] Κατανομές αριθμητικών χαρακτηριστικών ---
nums_cols = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous']

df[nums_cols].hist(bins=30, color='#64748B', edgecolor='black')
plt.suptitle('Κατανομές αριθμητικών χαρακτηριστικών', fontsize=14)
plt.tight_layout()
plt.show()

# --- [5] Κατανομές κατηγορικών χαρακτηριστικών ---

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.1)
cat_cols = ['job','marital','education','default','housing','loan','contact','month','poutcome']

for col in cat_cols:
    order = df[col].value_counts().sort_values(ascending=True)
    n = len(order)
    height = max(3, 0.45 * n)   # αυτόματο ύψος ανά κατηγορία

    fig, ax = plt.subplots(figsize=(10, height))
    sns.barplot(x=order.values, y=order.index, ax=ax)
    ax.set_title(f"Κατανομή {col}", fontsize=14, fontweight='bold', pad=8)
    ax.set_xlabel("Πλήθος"); ax.set_ylabel("")
    # labels δεξιά σε κάθε μπάρα
    for i, v in enumerate(order.values):
        ax.text(v + max(order.values)*0.01, i, str(v), va='center', fontsize=10)
    plt.tight_layout()
    plt.show()

# --- [6] Boxplots - Numeric vs Target --- 

cols = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous']

plt.figure(figsize=(12, 10))
for i, col in enumerate(cols, 1):
    plt.subplot(3, 2, i)
    sns.boxplot(data=df, x='deposit', y=col, palette=['#78be78', '#c4586d'])
    plt.title(f'{col} vs deposit')
plt.tight_layout()
plt.show()

# --- [7] Correlation Heatmap (numeric + target) ---
df_num = df.copy()
df_num['deposit_bin'] = (df_num['deposit'] == 'yes').astype(int)
num_cols = ['age','balance','duration','campaign','pdays','previous','deposit_bin']

plt.figure(figsize=(8,6))
sns.heatmap(df_num[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()



