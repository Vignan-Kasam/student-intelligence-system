
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/student-mat.csv", sep=";")

# Create charts folder if it doesn't exist
import os
os.makedirs("charts", exist_ok=True)

# Graph 1: Final Grade Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="G3", bins=15, kde=True)
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.savefig("charts/grade_distribution.png")
plt.show()

# Graph 2: First Grade vs Final Grade
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="G1", y="G3")
plt.title("First Period Grade vs Final Grade")
plt.xlabel("G1")
plt.ylabel("G3")
plt.savefig("charts/g1_vs_g3.png")
plt.show()

# Graph 3: Study Time vs Final Grade
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Final Grade (G3)")
plt.savefig("charts/studytime_vs_g3.png")
plt.show()

print("All three graphs created successfully!")
