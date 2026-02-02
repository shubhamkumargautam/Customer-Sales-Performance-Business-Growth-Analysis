# ============================================
# 1. Import Libraries
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.linear_model import LinearRegression

# ============================================
# 2. Load Dataset
# ============================================

df = pd.read_csv(r"C:\Users\shubh\Desktop\Arena projects file document\9th week project\sales_data copy.csv")

# ============================================
# 3. Show Column Names & Basic Info
# ============================================

print("Columns in Dataset:")
print(df.columns)

print("\nDataset Info:")
print(df.info())

print("\nFirst 5 Rows:")
print(df.head())

# ============================================
# 4. DATA CLEANING
# ============================================

# Convert Date Column (Correct for YYYY-MM-DD)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Remove missing values
df.dropna(inplace=True)

# Feature Engineering (Year, Month, Day)
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

# Recalculate Total Sales
df['Total_Sales'] = df['Quantity'] * df['Price']

print("\nCleaned Data Sample:")
print(df.head())

# ============================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================

# 1️⃣ Sales by Product
product_sales = df.groupby("Product")["Total_Sales"].sum()
product_sales.plot(kind='bar', figsize=(8,5))
plt.title("Total Sales by Product")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.show()

# 2️⃣ Sales by Region
region_sales = df.groupby("Region")["Total_Sales"].sum()
region_sales.plot(kind='pie', autopct='%1.1f%%', figsize=(6,6))
plt.title("Sales Distribution by Region")
plt.show()

# 3️⃣ Monthly Sales Trend
monthly_sales = df.groupby("Month")["Total_Sales"].sum()
monthly_sales.plot(kind='line', marker='o', figsize=(8,5))
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.show()

# 4️⃣ Customer Purchase Frequency
df['Customer_ID'].value_counts().plot(kind='hist', bins=10, figsize=(8,5))
plt.title("Customer Purchase Frequency")
plt.xlabel("Number of Purchases")
plt.ylabel("Customers")
plt.show()

# 5️⃣ Correlation Heatmap
sns.heatmap(df[['Quantity','Price','Total_Sales']].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# ============================================
# 6. ADVANCED ANALYSIS
# ============================================

# Hypothesis Testing (East vs West Region)
east = df[df['Region']=="East"]['Total_Sales']
west = df[df['Region']=="West"]['Total_Sales']

if len(east) > 0 and len(west) > 0:
    t_stat, p_value = ttest_ind(east, west)
    print("\nT-Test Result (East vs West)")
    print("T-Statistic:", t_stat)
    print("P-Value:", p_value)
else:
    print("\nNot enough data for T-Test")

# Linear Regression (Predict Sales)
X = df[['Quantity']]
y = df['Total_Sales']

model = LinearRegression()
model.fit(X, y)

print("\nLinear Regression Model")
print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)

# ============================================
# 7. BUSINESS INSIGHTS
# ============================================

print("\nTop Products by Sales:")
print(product_sales.sort_values(ascending=False))

print("\nTop Regions by Sales:")
print(region_sales.sort_values(ascending=False))

print("\nTop 5 Customers:")
top_customers = df.groupby("Customer_ID")["Total_Sales"].sum().sort_values(ascending=False).head()
print(top_customers)

# ============================================
# 8. SAVE CLEAN DATA
# ============================================

df.to_csv("Clean_Sales_Data.csv", index=False)
print("\nClean data saved as Clean_Sales_Data.csv")
