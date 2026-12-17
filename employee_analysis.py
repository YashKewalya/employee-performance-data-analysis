employee_name = "Asha"     # str
employee_age = 28          # int
attendance = 92.5          # float
is_permanent = True        # bool
print(type(employee_name).__name__, type(employee_age).__name__, type(attendance).__name__, type(is_permanent).__name__)
quality, productivity = 80, 75
print("Sum:", quality + productivity)
print("Difference:", quality - productivity)
print("Average:", (quality + productivity) / 2)
print("Is quality higher?", quality > productivity)

def performance_category(score):
    """Return a category for an average score out of 100."""
    if score >= 80:
        return "Excellent"
    elif score >= 65:
        return "Good"
    elif score >= 50:
        return "Average"
    else:
        return "Needs Improvement"

for score in [91, 70, 55, 40]:
    print(score, "->", performance_category(score))

count = 3
while count > 0:
    print("Countdown:", count)
    count -= 1

scores = [70, 82, 65]
scores.append(90)
print("List:", scores)
score_names = ("Quality", "Productivity", "Teamwork")
print("Tuple:", score_names)
employee = {"name": "Asha", "department": "IT", "score": 82}
employee["score"] = 85
print("Dictionary:", employee)
departments = {"IT", "HR", "IT", "Sales"}
print("Set:", sorted(departments))

with open("notes.txt", "w") as file:
    file.write("Employee analysis started\n")
with open("notes.txt", "a") as file:
    file.write("Dataset is synthetic\n")
with open("notes.txt", "r") as file:
    print(file.read())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statistics as st

rng = np.random.default_rng(42)
n = 30
first_names = ["Aarav","Asha","Vikram","Neha","Rohan","Priya","Kabir","Sneha","Arjun","Meera",
               "Ishaan","Pooja","Rahul","Divya","Karan","Anita","Sahil","Kavya","Nikhil","Riya",
               "Aditya","Tanvi","Manish","Shreya","Varun","Isha","Deepak","Nisha","Amit","Sara"]
training = rng.integers(5, 61, n)
experience = rng.integers(1, 16, n)
attendance = rng.integers(65, 101, n)

def make_score():
    values = 45 + 0.55 * training + rng.normal(0, 9, n)
    return np.clip(values, 30, 100).round()

data = pd.DataFrame({
    "Employee_ID": [f"E{i:03d}" for i in range(1, n + 1)],
    "Name": first_names,
    "Age": experience + rng.integers(21, 29, n),
    "Gender": ["Male", "Female"] * 15,
    "Department": rng.choice(["IT", "HR", "Sales", "Finance"], n),
    "Joining_Date": [f"{2026 - y}-{rng.integers(1, 12):02d}-15" for y in experience],
    "Experience_Years": experience,
    "Training_Hours": training,
    "Attendance_Percent": attendance,
    "Quality_Score": make_score(),
    "Productivity_Score": make_score(),
    "Teamwork_Score": make_score(),
})
data["Manager_Rating"] = pd.cut(data[["Quality_Score","Productivity_Score","Teamwork_Score"]].mean(axis=1),
                                bins=[0, 60, 75, 101], labels=["Low", "Medium", "High"]).astype(str)
data["Feedback"] = np.where(data["Training_Hours"] > 30, "Attends training regularly", "Could attend more training")
data.loc[4, "Quality_Score"] = np.nan
data.loc[11, "Attendance_Percent"] = np.nan
data = pd.concat([data, data.iloc[[7]]], ignore_index=True)
data.to_csv("employee_performance.csv", index=False)
print("Saved rows:", len(data))

df = pd.read_csv("employee_performance.csv")
print(df[["Employee_ID","Name","Department","Training_Hours","Quality_Score"]].head().to_string(index=False))
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum()[df.isnull().sum() > 0].to_dict())
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)
for column in ["Quality_Score", "Attendance_Percent"]:
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)
    print(column, "missing values filled with", median_value)
print("Rows after cleaning:", len(df))
print("Missing values left:", df.isnull().sum().sum())

df["Department"] = df["Department"].astype("category")                    # categorical
df["Manager_Rating"] = pd.Categorical(df["Manager_Rating"],
                        categories=["Low", "Medium", "High"], ordered=True)  # ordinal
df["Joining_Date"] = pd.to_datetime(df["Joining_Date"])                   # datetime
df["Feedback_Words"] = df["Feedback"].str.lower().str.split().str.len()   # text
print(df[["Age","Department","Manager_Rating","Joining_Date","Feedback"]].dtypes)
print("Earliest joining year:", df["Joining_Date"].dt.year.min())
print(df["Manager_Rating"].value_counts(sort=False).to_string())

score_columns = ["Quality_Score", "Productivity_Score", "Teamwork_Score"]
df["Total_Score"] = df[score_columns].sum(axis=1)
df["Average_Score"] = (df["Total_Score"] / 3).round(2)
df["Performance_Category"] = df["Average_Score"].apply(performance_category)
print(df.sort_values("Average_Score", ascending=False)[["Name","Department","Average_Score","Performance_Category"]].head().to_string(index=False))
print("\nCategory counts:")
print(df["Performance_Category"].value_counts().to_string())
print("Employees with attendance below 75%:", (df["Attendance_Percent"] < 75).sum())
df.to_csv("employee_performance_cleaned.csv", index=False)

values = df["Average_Score"].tolist()
print("Mean:", round(st.mean(values), 2))
print("Median:", round(st.median(values), 2))
print("Mode of training hours:", st.multimode(df["Training_Hours"].tolist()))
print("Variance:", round(st.variance(values), 2))
print("Standard deviation:", round(st.stdev(values), 2))
for p in [25, 50, 75, 90]:
    print(f"{p}th percentile:", round(float(np.percentile(values, p)), 2))

high = df["Average_Score"] >= 65
more_training = df["Training_Hours"] > 30
print(f"P(score >= 65) = {high.sum()}/{len(df)} = {high.mean():.2f}")
print(f"P(score >= 65 | training > 30) = {high[more_training].sum()}/{more_training.sum()} = {high[more_training].mean():.2f}")
print(f"P(score >= 65 | training <= 30) = {high[~more_training].sum()}/{(~more_training).sum()} = {high[~more_training].mean():.2f}")

print(df[score_columns].agg(["mean","min","max"]).round(2).to_string())
department_summary = df.groupby("Department", observed=True)["Average_Score"].agg(["count","mean"]).round(2)
print(department_summary.to_string())
department_summary["mean"].plot(kind="bar", color="steelblue", title="Average score by department")
plt.ylabel("Average score"); plt.tight_layout(); plt.savefig("chart1.png", dpi=150); plt.close()
df["Average_Score"].plot(kind="hist", bins=8, color="seagreen", edgecolor="black", title="Distribution of average scores")
plt.xlabel("Average score"); plt.tight_layout(); plt.savefig("chart2.png", dpi=150); plt.close()

for number, column in enumerate(["Training_Hours", "Attendance_Percent", "Experience_Years"], start=3):
    r = df[column].corr(df["Average_Score"])
    print(f"Correlation of {column} with Average_Score: {r:.2f}")
    plt.scatter(df[column], df["Average_Score"], color="darkorange")
    plt.title(f"{column} vs Average Score (r = {r:.2f})")
    plt.xlabel(column); plt.ylabel("Average_Score")
    plt.tight_layout(); plt.savefig(f"chart{number}.png", dpi=150); plt.close()
