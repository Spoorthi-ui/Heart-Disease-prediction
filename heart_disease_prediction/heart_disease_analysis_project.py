# =============================================================================
#  HEART DISEASE DATA ANALYSIS PROJECT  (End-to-End)
#  Dataset  : heart.csv  (918 patients, 12 columns)
#  Tools    : NumPy, Pandas, Matplotlib, Seaborn, SciPy, Scikit-Learn
#  Goal     : Understand which patient features are linked to heart disease
#             and build a simple model that predicts it.
#
#  HOW TO USE IN GOOGLE COLAB
#  1. Paste this whole file into ONE Colab cell (or split at each "STEP" line).
#  2. Run it. When asked, click "Choose Files" and upload heart.csv.
#  3. Everything else runs automatically.
# =============================================================================


# =============================================================================
# STEP 0 : IMPORT LIBRARIES
# -----------------------------------------------------------------------------
# Description:
#   We import every library we need once, at the top.
#   - numpy / pandas      : numbers and tables
#   - matplotlib / seaborn: graphs
#   - scipy               : skewness
#   - sklearn             : preprocessing and machine learning
# =============================================================================
import warnings
warnings.filterwarnings("ignore")          # keeps the output clean for class

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)

sns.set_theme(style="whitegrid", palette="Set2")   # one look for all charts
print("All libraries imported successfully!")


# =============================================================================
# STEP 1 : UPLOAD THE DATASET
# -----------------------------------------------------------------------------
# Description:
#   In Google Colab, files.upload() opens a "Choose Files" button.
#   Select heart.csv from your computer. Colab saves it in its working folder.
#   (If the file is already in the folder, the upload is skipped.)
# =============================================================================
import os

if not os.path.exists("heart.csv"):
    try:
        from google.colab import files
        uploaded = files.upload()                    # <-- click "Choose Files"
        print("Uploaded:", list(uploaded.keys()))
    except ImportError:
        raise FileNotFoundError("Please place heart.csv in the same folder.")
else:
    print("heart.csv found, no upload needed.")


# =============================================================================
# STEP 2 : LOAD THE DATA
# -----------------------------------------------------------------------------
# Description:
#   pd.read_csv() reads the file into a DataFrame (a table).
#   We keep an untouched copy called df_raw so we can always compare
#   "before cleaning" and "after cleaning".
# =============================================================================
df_raw = pd.read_csv("heart.csv")
df = df_raw.copy()
print("Data loaded. Rows, Columns =", df.shape)


# =============================================================================
# STEP 3 : PROJECT INTRODUCTION DASHBOARD  (Home Page)
# -----------------------------------------------------------------------------
# Description:
#   A dashboard is one page that shows the key numbers and charts together.
#   Top row    : 4 "KPI cards" (big numbers that summarise the project).
#   Bottom row : 3 charts  -> how many patients have heart disease,
#                             disease rate by chest pain type,
#                             age distribution by disease status.
#   We use plt.subplots / GridSpec, exactly like the "Combining Plots" notes.
# =============================================================================
total_patients   = len(df)
disease_count    = df["HeartDisease"].sum()
disease_rate     = round(disease_count / total_patients * 100, 1)
average_age      = round(df["Age"].mean(), 1)
male_percent     = round((df["Sex"] == "M").mean() * 100, 1)

fig = plt.figure(figsize=(18, 10))
gs  = fig.add_gridspec(2, 4, height_ratios=[1, 3])   # 2 rows, 4 columns
fig.suptitle("HEART DISEASE ANALYSIS PROJECT  |  Dashboard",
             fontsize=24, fontweight="bold", color="#b5179e")

# ---- Row 1 : four KPI cards ------------------------------------------------
cards = [("Total Patients",  f"{total_patients}",      "#4c78a8"),
         ("Heart Disease",   f"{disease_rate} %",      "#e45756"),
         ("Average Age",     f"{average_age} yrs",     "#54a24b"),
         ("Male Patients",   f"{male_percent} %",      "#f58518")]

for i, (title, value, colour) in enumerate(cards):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(colour)
    ax.text(0.5, 0.62, value, ha="center", va="center",
            fontsize=30, fontweight="bold", color="white")
    ax.text(0.5, 0.22, title, ha="center", va="center",
            fontsize=15, color="white")
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)

# ---- Row 2 : three charts --------------------------------------------------
ax1 = fig.add_subplot(gs[1, 0:1])
sns.countplot(data=df, x="HeartDisease", hue="HeartDisease",
              palette=["#54a24b", "#e45756"], legend=False, ax=ax1)
for bar in ax1.containers:
    ax1.bar_label(bar)
ax1.set_xticklabels(["No Disease", "Disease"])
ax1.set_title("Patients with / without disease", fontsize=13)
ax1.set_xlabel("")

ax2 = fig.add_subplot(gs[1, 1:3])
sns.barplot(data=df, x="ChestPainType", y="HeartDisease",
            hue="ChestPainType", palette="viridis", errorbar=None,
            legend=False, ax=ax2)
ax2.set_title("Disease rate by chest pain type "
              "(ASY = no symptoms, ATA/NAP/TA = pain types)", fontsize=13)
ax2.set_ylabel("Share with heart disease")

ax3 = fig.add_subplot(gs[1, 3:4])
sns.kdeplot(data=df, x="Age", hue="HeartDisease", fill=True,
            palette=["#54a24b", "#e45756"], ax=ax3)
ax3.set_title("Age by disease status", fontsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()


# =============================================================================
# STEP 4 : UNDERSTAND THE DATA  (Data Understanding)
# -----------------------------------------------------------------------------
# Description:
#   Before any analysis, we must know what each column means.
#   Then we look at the first rows, the shape, the data types and
#   the basic statistics.
#
#   Column dictionary
#   -----------------------------------------------------------------
#   Age             : age of the patient (years)
#   Sex             : M = male, F = female
#   ChestPainType   : TA typical angina, ATA atypical angina,
#                     NAP non-anginal pain, ASY asymptomatic
#   RestingBP       : resting blood pressure (mm Hg)
#   Cholesterol     : serum cholesterol (mg/dl)
#   FastingBS       : fasting blood sugar > 120 mg/dl  (1 = yes, 0 = no)
#   RestingECG      : Normal, ST (ST-T abnormality), LVH (thick heart wall)
#   MaxHR           : maximum heart rate achieved
#   ExerciseAngina  : chest pain during exercise (Y / N)
#   Oldpeak         : ST depression during exercise (heart stress measure)
#   ST_Slope        : slope of ST segment: Up, Flat, Down
#   HeartDisease    : TARGET column (1 = disease, 0 = normal)
# =============================================================================
print("First 5 rows:")
display(df.head()) if "display" in globals() else print(df.head())

print("\nShape (rows, columns):", df.shape)
print("\nColumn names:", list(df.columns))

print("\nData types and non-null counts:")
df.info()

print("\nStatistical summary of numerical columns:")
print(df.describe().round(2))

print("\nStatistical summary of categorical columns:")
print(df.describe(include="object"))


# =============================================================================
# STEP 5 : SEPARATE NUMERICAL AND CATEGORICAL COLUMNS
# -----------------------------------------------------------------------------
# Description:
#   Numerical and categorical columns need different plots and different
#   preprocessing, so we split them into two lists now and reuse them later.
#   FastingBS is stored as 0/1 but it is really a Yes/No category,
#   so we treat it as categorical. HeartDisease is our target.
# =============================================================================
target        = "HeartDisease"
num_cols      = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
cat_cols      = ["Sex", "ChestPainType", "FastingBS", "RestingECG",
                 "ExerciseAngina", "ST_Slope"]

print("Numerical  columns:", num_cols)
print("Categorical columns:", cat_cols)
print("Target column     :", target)


# =============================================================================
# STEP 6 : DATA QUALITY CHECK
# -----------------------------------------------------------------------------
# Description:
#   Good analysts always check data quality first:
#   1) Missing values      -> df.isnull().sum()
#   2) Duplicate rows      -> df.duplicated().sum()
#   3) Impossible values   -> e.g. blood pressure or cholesterol = 0
#      (a living person cannot have 0 cholesterol, so 0 here really means
#       "not recorded" = a HIDDEN missing value).
# =============================================================================
print("Missing values per column:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nHidden problems (impossible values):")
print("Cholesterol = 0  :", (df["Cholesterol"] == 0).sum(), "rows")
print("RestingBP   = 0  :", (df["RestingBP"] == 0).sum(), "row")
print("Oldpeak < 0      :", (df["Oldpeak"] < 0).sum(),
      "rows (valid: ST depression can be negative, so we keep them)")

# Picture of the problem: a lot of cholesterol values sit exactly at 0
plt.figure(figsize=(8, 4))
sns.histplot(df["Cholesterol"], bins=30, kde=True, color="tomato")
plt.title("Cholesterol BEFORE cleaning (see the spike at 0)")
plt.show()


# =============================================================================
# STEP 7 : DATA CLEANING  (Handling Hidden Missing Values)
# -----------------------------------------------------------------------------
# Description:
#   Plan:
#   1) Replace the fake zeros with NaN  (NaN = proper "missing" marker).
#   2) Fill NaN with the MEDIAN of the column.
#      Median is used instead of mean because it is not affected by outliers.
#   3) Check that no missing values remain.
# =============================================================================
df["Cholesterol"] = df["Cholesterol"].replace(0, np.nan)
df["RestingBP"]   = df["RestingBP"].replace(0, np.nan)

print("Missing after replacing zeros:")
print(df[["Cholesterol", "RestingBP"]].isnull().sum())

df["Cholesterol"] = df["Cholesterol"].fillna(df["Cholesterol"].median())
df["RestingBP"]   = df["RestingBP"].fillna(df["RestingBP"].median())

print("\nMissing after filling with median:")
print(df.isnull().sum().sum(), "missing values left")

# Before vs After
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df_raw["Cholesterol"], bins=30, kde=True, color="tomato", ax=axes[0])
axes[0].set_title("Before cleaning")
sns.histplot(df["Cholesterol"], bins=30, kde=True, color="seagreen", ax=axes[1])
axes[1].set_title("After cleaning")
plt.tight_layout()
plt.show()


# =============================================================================
# STEP 8 : UNIVARIATE ANALYSIS - NUMERICAL COLUMNS
# -----------------------------------------------------------------------------
# Description:
#   Univariate = studying ONE column at a time.
#   For numerical columns we draw a histogram with a KDE curve to see the
#   shape (peak, spread) and calculate SKEWNESS:
#       skew ~ 0       -> symmetrical
#       skew > 0.5     -> right skewed (long tail on right)
#       skew < -0.5    -> left skewed  (long tail on left)
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
axes = axes.flatten()                       # turn 2x3 grid into a simple list

for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, bins=30, kde=True, ax=axes[i])
    axes[i].set_title(f"Distribution of {col}")

axes[5].axis("off")                         # 6th box is empty, hide it
plt.tight_layout()
plt.show()

print("Skewness of numerical columns:")
for col in num_cols:
    s = skew(df[col])
    if s > 0.5:
        shape = "Right skewed"
    elif s < -0.5:
        shape = "Left skewed"
    else:
        shape = "Almost symmetrical"
    print(f"{col:12s} skew = {s:6.2f}  ->  {shape}")


# =============================================================================
# STEP 9 : UNIVARIATE ANALYSIS - CATEGORICAL COLUMNS
# -----------------------------------------------------------------------------
# Description:
#   For categorical columns a COUNT PLOT shows how many rows fall in each
#   category. bar_label() prints the exact number on top of every bar.
# =============================================================================
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
axes = axes.flatten()

for i, col in enumerate(cat_cols + [target]):
    sns.countplot(data=df, x=col, hue=col, palette="viridis",
                  legend=False, ax=axes[i])
    for bar in axes[i].containers:
        axes[i].bar_label(bar)
    axes[i].set_title(f"Count of {col}")

axes[7].axis("off")
plt.tight_layout()
plt.show()

print("Target balance (in %):")
print((df[target].value_counts(normalize=True) * 100).round(1))


# =============================================================================
# STEP 10 : OUTLIER DETECTION  (Box Plot + IQR Method)
# -----------------------------------------------------------------------------
# Description:
#   An outlier is a value far away from the rest.
#   IQR method:
#       Q1 = 25th percentile,  Q3 = 75th percentile,  IQR = Q3 - Q1
#       Lower Bound = Q1 - 1.5 * IQR
#       Upper Bound = Q3 + 1.5 * IQR
#       Anything outside the bounds is an outlier.
#   First we SEE them with box plots, then we COUNT them with the formula.
# =============================================================================
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, y=col, color="skyblue", ax=axes[i])
    axes[i].set_title(col)
plt.suptitle("Box plots BEFORE treating outliers", fontsize=15)
plt.tight_layout()
plt.show()

print("Outlier count using the IQR method:")
bounds = {}                                  # we store bounds to reuse later
for col in num_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    LB  = Q1 - 1.5 * IQR
    UB  = Q3 + 1.5 * IQR
    bounds[col] = (LB, UB)
    count = ((df[col] < LB) | (df[col] > UB)).sum()
    print(f"{col:12s} LB = {LB:7.1f}   UB = {UB:7.1f}   outliers = {count}")


# =============================================================================
# STEP 11 : OUTLIER TREATMENT  (Winsorization / Capping)
# -----------------------------------------------------------------------------
# Description:
#   We have only 918 patients, so deleting rows would waste precious data.
#   Instead we CAP the values: anything below the lower bound becomes the
#   lower bound, anything above the upper bound becomes the upper bound.
#   This is done with .clip(lower, upper).
# =============================================================================
df_capped = df.copy()
for col in num_cols:
    LB, UB = bounds[col]
    df_capped[col] = df_capped[col].clip(lower=LB, upper=UB)

# Compare box plots before and after
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, y=col, color="salmon", ax=axes[0, i])
    axes[0, i].set_title(f"{col} - Before")
    sns.boxplot(data=df_capped, y=col, color="lightgreen", ax=axes[1, i])
    axes[1, i].set_title(f"{col} - After")
plt.tight_layout()
plt.show()

df = df_capped.copy()                        # from now on we use the capped data
print("Outliers treated. Working DataFrame updated.")


# =============================================================================
# STEP 12 : BIVARIATE ANALYSIS - NUMERICAL vs TARGET
# -----------------------------------------------------------------------------
# Description:
#   Bivariate = studying TWO columns together.
#   Here we ask: "Do patients WITH heart disease have different Age, MaxHR,
#   Oldpeak, ... than patients WITHOUT?"
#   Box plot  -> compares median and spread of each group.
#   Violin plot -> shows the full shape of each group.
# =============================================================================
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x=target, y=col, hue=target,
                palette="Set2", legend=False, ax=axes[0, i])
    axes[0, i].set_title(f"{col} vs HeartDisease")
    sns.violinplot(data=df, x=target, y=col, hue=target,
                   palette="Set1", legend=False, ax=axes[1, i])
plt.tight_layout()
plt.show()

print("Average of each numerical column for each group:")
print(df.groupby(target)[num_cols].mean().round(2))


# =============================================================================
# STEP 13 : BIVARIATE ANALYSIS - CATEGORICAL vs TARGET
# -----------------------------------------------------------------------------
# Description:
#   For each categorical column we draw a count plot split by HeartDisease
#   (hue). We then compute the DISEASE RATE inside every category because
#   a rate is easier to compare than raw counts.
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    sns.countplot(data=df, x=col, hue=target, palette="Set2", ax=axes[i])
    for bar in axes[i].containers:
        axes[i].bar_label(bar)
    axes[i].set_title(f"{col} vs HeartDisease")
plt.tight_layout()
plt.show()

print("Disease rate (%) inside each category:")
for col in cat_cols:
    rate = (df.groupby(col)[target].mean() * 100).round(1)
    print(f"\n{col}")
    print(rate.to_string())


# =============================================================================
# STEP 14 : RELATIONSHIPS BETWEEN NUMERICAL COLUMNS  (Scatter / Regression)
# -----------------------------------------------------------------------------
# Description:
#   regplot draws a scatter plot plus a best-fit line.
#   Age vs MaxHR: older people tend to have a lower maximum heart rate.
#   lmplot with hue draws a separate line for each group (disease / no disease).
# =============================================================================
plt.figure(figsize=(8, 5))
sns.regplot(data=df, x="Age", y="MaxHR",
            scatter_kws={"alpha": 0.4}, line_kws={"color": "red"})
plt.title("Age vs Maximum Heart Rate")
plt.show()

sns.lmplot(data=df, x="Age", y="MaxHR", hue=target,
           height=5, aspect=1.5, scatter_kws={"alpha": 0.5})
plt.title("Age vs MaxHR for each group")
plt.show()


# =============================================================================
# STEP 15 : MULTIVARIATE ANALYSIS  (Pair Plot)
# -----------------------------------------------------------------------------
# Description:
#   A pair plot draws every numerical column against every other one.
#   hue=target colours the points by disease status, so we can spot which
#   combinations separate the two groups best.
# =============================================================================
sns.pairplot(df[num_cols + [target]], hue=target, palette="Set2",
             diag_kind="kde", plot_kws={"alpha": 0.5})
plt.show()


# =============================================================================
# STEP 16 : CORRELATION ANALYSIS  (Heatmap)
# -----------------------------------------------------------------------------
# Description:
#   Correlation is a number between -1 and +1:
#       +1 = both rise together,  0 = no relation,  -1 = one rises, one falls.
#   We use np.triu() to hide the mirror-image upper triangle.
#   Remember: correlation is NOT causation.
# =============================================================================
corr = df[num_cols + ["FastingBS", target]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.5, mask=mask)
plt.title("Correlation Matrix")
plt.show()

print("Correlation of each column with HeartDisease (strongest first):")
print(corr[target].drop(target).sort_values(key=abs, ascending=False).round(2))


# =============================================================================
# STEP 17 : FEATURE ENGINEERING  (Creating New Columns)
# -----------------------------------------------------------------------------
# Description:
#   Feature engineering = making new, more useful columns from old ones.
#   1) AgeGroup  : puts patients in age bands using pd.cut()
#   2) BP_Level  : Normal / Elevated / High blood pressure using np.where()
#   3) Chol_Level: Normal / Borderline / High cholesterol using pd.cut()
# =============================================================================
df["AgeGroup"] = pd.cut(df["Age"], bins=[0, 40, 50, 60, 100],
                        labels=["<=40", "41-50", "51-60", "60+"])

df["BP_Level"] = np.where(df["RestingBP"] < 120, "Normal",
                  np.where(df["RestingBP"] < 140, "Elevated", "High"))

df["Chol_Level"] = pd.cut(df["Cholesterol"], bins=[0, 200, 240, 1000],
                          labels=["Normal", "Borderline", "High"])

print(df[["Age", "AgeGroup", "RestingBP", "BP_Level",
          "Cholesterol", "Chol_Level"]].head(8))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col in zip(axes, ["AgeGroup", "BP_Level", "Chol_Level"]):
    sns.barplot(data=df, x=col, y=target, hue=col, palette="viridis",
                errorbar=None, legend=False, ax=ax)
    for bar in ax.containers:
        ax.bar_label(bar, fmt="%.2f")
    ax.set_title(f"Disease rate by {col}")
plt.tight_layout()
plt.show()


# =============================================================================
# STEP 18 : ENCODING CATEGORICAL DATA
# -----------------------------------------------------------------------------
# Description:
#   Machine learning models understand only numbers, so text must be converted.
#   1) Two-value columns (Sex, ExerciseAngina) -> map to 0 and 1.
#   2) Many-value columns (ChestPainType, RestingECG, ST_Slope)
#      -> One-Hot Encoding with pd.get_dummies(): one new 0/1 column per
#         category. drop_first=True removes one redundant column.
#   The helper columns made in Step 17 are dropped because they are only
#   re-groupings of columns we already have.
# =============================================================================
df_model = df.drop(columns=["AgeGroup", "BP_Level", "Chol_Level"])

df_model["Sex"]            = df_model["Sex"].map({"M": 1, "F": 0})
df_model["ExerciseAngina"] = df_model["ExerciseAngina"].map({"Y": 1, "N": 0})

df_model = pd.get_dummies(df_model,
                          columns=["ChestPainType", "RestingECG", "ST_Slope"],
                          drop_first=True, dtype=int)

print("Shape after encoding:", df_model.shape)
print("Columns:", list(df_model.columns))
df_model.head()


# =============================================================================
# STEP 19 : SPLIT INTO FEATURES (X) AND TARGET (y), THEN TRAIN / TEST
# -----------------------------------------------------------------------------
# Description:
#   X = the input columns,  y = the answer we want to predict.
#   We keep 80% of rows for TRAINING (the model learns) and 20% for TESTING
#   (an exam the model has never seen).
#   stratify=y keeps the same disease ratio in both parts.
#   random_state=42 makes the split the same every time we run.
# =============================================================================
X = df_model.drop(columns=[target])
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training rows:", X_train.shape[0])
print("Testing rows :", X_test.shape[0])


# =============================================================================
# STEP 20 : FEATURE SCALING  (Standardization)
# -----------------------------------------------------------------------------
# Description:
#   Columns have very different ranges (Age ~ 50, Cholesterol ~ 200,
#   Oldpeak ~ 1). Standardization rescales every numerical column to
#   mean = 0 and standard deviation = 1:   z = (x - mean) / std
#   IMPORTANT: learn the scaling only from TRAIN data (fit), then apply it
#   to both TRAIN and TEST (transform). This avoids "data leakage".
# =============================================================================
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled  = X_test.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols]  = scaler.transform(X_test[num_cols])

print("Mean of scaled Age (train) ~", round(X_train_scaled["Age"].mean(), 2))
print("Std  of scaled Age (train) ~", round(X_train_scaled["Age"].std(), 2))


# =============================================================================
# STEP 21 : BUILD THREE MACHINE LEARNING MODELS
# -----------------------------------------------------------------------------
# Description:
#   This is a CLASSIFICATION problem (answer is 0 or 1). We try three models,
#   from simplest to strongest:
#   1) Logistic Regression : draws a straight decision boundary
#   2) Decision Tree       : asks a series of yes/no questions
#   3) Random Forest       : many trees voting together
#   Every model follows the same 3 steps:  create -> fit -> predict.
# =============================================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree":       DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200,
                                                  random_state=42),
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)               # learn
    pred = model.predict(X_test_scaled)              # predict
    predictions[name] = pred
    results[name] = accuracy_score(y_test, pred)     # score
    print(f"{name:20s} accuracy = {results[name] * 100:.1f} %")


# =============================================================================
# STEP 22 : COMPARE MODELS
# -----------------------------------------------------------------------------
# Description:
#   A bar chart makes it easy to see which model performed best on the test set.
# =============================================================================
plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()),
            hue=list(results.keys()), palette="viridis", legend=False)
for bar in plt.gca().containers:
    plt.gca().bar_label(bar, fmt="%.3f")
plt.ylim(0.5, 1)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

best_name = max(results, key=results.get)
print("Best model:", best_name)


# =============================================================================
# STEP 23 : EVALUATE THE BEST MODEL
# -----------------------------------------------------------------------------
# Description:
#   Accuracy alone can hide mistakes, so we also check:
#   - Confusion matrix : correct vs wrong predictions for each class
#       (top-left = true normal, bottom-right = true disease,
#        top-right = false alarm, bottom-left = MISSED disease)
#   - Precision : of patients predicted sick, how many really are?
#   - Recall    : of patients who are really sick, how many did we catch?
#     In healthcare, a high RECALL matters most (do not miss sick patients).
# =============================================================================
best_pred = predictions[best_name]
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_name}")
plt.show()

print(classification_report(y_test, best_pred,
                            target_names=["No Disease", "Disease"]))


# =============================================================================
# STEP 24 : FEATURE IMPORTANCE  (Which columns matter most?)
# -----------------------------------------------------------------------------
# Description:
#   The Random Forest can tell us how much each column helped it decide.
#   This connects the model back to our EDA story.
# =============================================================================
rf = models["Random Forest"]
importance = pd.Series(rf.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

plt.figure(figsize=(9, 6))
sns.barplot(x=importance.values, y=importance.index,
            hue=importance.index, palette="rocket", legend=False)
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.show()

print("Top 5 most important features:")
print(importance.head(5).round(3))


# =============================================================================
# STEP 25 : PREDICT FOR A NEW PATIENT  (Using the model in real life)
# -----------------------------------------------------------------------------
# Description:
#   We make a small table for one new patient with the SAME columns as X,
#   scale it with the SAME scaler, and ask the model for a prediction.
#   Change the values below during class and re-run to show students!
# =============================================================================
new_patient = pd.DataFrame([{col: 0 for col in X.columns}])   # start with zeros

new_patient["Age"]            = 58
new_patient["Sex"]            = 1          # 1 = male
new_patient["RestingBP"]      = 150
new_patient["Cholesterol"]    = 260
new_patient["FastingBS"]      = 1
new_patient["MaxHR"]          = 110
new_patient["ExerciseAngina"] = 1          # 1 = yes
new_patient["Oldpeak"]        = 2.0
# Chest pain type: ASY was removed by drop_first=True, so ASY = all chest pain
# columns left at 0 (this patient is ASY).  ST_Slope: Flat = 1 below.
new_patient["ST_Slope_Flat"]      = 1

new_patient[num_cols] = scaler.transform(new_patient[num_cols])

chance = rf.predict_proba(new_patient)[0][1]
result = "HEART DISEASE LIKELY" if chance >= 0.5 else "Heart disease unlikely"
print(f"Predicted probability of heart disease: {chance * 100:.1f} %")
print("Result:", result)


# =============================================================================
# STEP 26 : FINAL CONCLUSIONS AND BUSINESS INSIGHTS
# -----------------------------------------------------------------------------
# Description:
#   A data analysis project always ends with clear findings in plain language.
#   The numbers below are calculated live from the data.
# =============================================================================
raw_cp = df.groupby("ChestPainType")[target].mean() * 100
raw_ex = df.groupby("ExerciseAngina")[target].mean() * 100
raw_sl = df.groupby("ST_Slope")[target].mean() * 100
raw_sx = df.groupby("Sex")[target].mean() * 100

print("=" * 70)
print("                     PROJECT SUMMARY")
print("=" * 70)
print(f"1. Dataset has {len(df_raw)} patients; {disease_rate}% have heart disease "
      f"(fairly balanced target).")
print(f"2. Hidden problem found: {(df_raw['Cholesterol'] == 0).sum()} zero-cholesterol "
      f"rows were really missing, fixed with the median.")
print(f"3. Chest pain type ASY (no symptoms) has the highest disease rate: "
      f"{raw_cp['ASY']:.0f}% vs {raw_cp['ATA']:.0f}% for ATA.")
print(f"4. Exercise angina = Yes -> {raw_ex['Y']:.0f}% disease, "
      f"No -> {raw_ex['N']:.0f}%.")
print(f"5. ST_Slope Flat/Down -> {raw_sl['Flat']:.0f}% / {raw_sl['Down']:.0f}% disease, "
      f"Up -> {raw_sl['Up']:.0f}%.")
print(f"6. Males show {raw_sx['M']:.0f}% disease vs {raw_sx['F']:.0f}% for females.")
print("7. Patients with disease are older, reach a lower MaxHR and have a higher Oldpeak.")
print(f"8. Best model: {best_name} with {results[best_name] * 100:.1f}% test accuracy.")
print(f"9. Most important features: {', '.join(importance.head(3).index)}.")
print("10. Limitations: small dataset (918 rows), correlation is not causation,")
print("    and a real medical tool would need much more validation.")
print("=" * 70)

# =============================================================================
#  END OF PROJECT
#  Next steps for students: try KNN or SVM, tune hyperparameters,
#  use cross-validation, and build a Streamlit app for the model.
# =============================================================================
