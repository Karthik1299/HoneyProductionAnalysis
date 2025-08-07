#!/usr/bin/env python
# coding: utf-8

# ### DOMAIN : Agriculture   
# 
# 
# ### CONTEXT : In 2006, global concern was raised over the rapid decline in the honeybee population, an integral component to American honey agriculture. Large numbers of hives were lost to Colony Collapse Disorder, a phenomenon of disappearing worker bees causing the remaining hive colony to collapse. Speculation to the cause of this disorder points to hive diseases and pesticides harming the pollinators, though no overall consensus has been reached. Twelve years later, some industries are observing recovery but the American honey industry is still largely struggling. The U.S. used to locally produce over half the honey it consumes per year. Now, honey mostly comes from overseas, with 350 of the 400 million pounds of honey consumed every year originating from imports. This dataset provides insight into honey production supply and demand in America by state from 1998 to 2012
# 
# 
# ### PROJECT OBJECTIVE : Perform various EDA & statistical analysis to understand about the data and represent the same

# # Q1. Data Collection and Data Preprocessing 
# 1.1) Import required libraries mand import csv file into a dataframe.

# In[1]:


#importing the libraries
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

# In[2]:


#load the dataset
df = pd.read_csv("honeyproduction.csv")
df = pd.DataFrame(df)

# In[3]:


#Top 5 rows
df.head()

# In[4]:


#data info
df.info()

# 1.2) Show the column names of all individual datasets

# In[5]:


#column names for the honey production dataset
print("Columns for Honey Production Dataset:")
print(df.columns)

# 1.3) Change the datatype of all columns expect price per lb. 

# In[6]:


#data type before conversion
print("Data types before conversion:")
print(df.dtypes)
print("\n")

#column to exclude
exclude_columns = ['priceperlb']
for column in df.columns:
    if column not in exclude_columns and pd.api.types.is_numeric_dtype(df[column]):
        df[column] = df[column].astype('float64')
        
#data type after conversion
print("Data types after conversion:")
print(df.dtypes)

# 1.4) Share 5-point summary and the details about the dataset

# In[7]:


five_point_summary = df.describe().transpose()[['min', '25%', '50%', '75%', 'max']]
print("\n5-point summary for numerical variables:")
print(five_point_summary)

# #### OBSERVATION
# 
# 1.Number of colonies in every state are spread over a huge range. Ranging from 2000.00-510000.00  
# 2.standard deviation of numcol is very high   
# 3.The mean numcol is close to the 75% percentile of the data, indicating a right skew.  
# 4.prodvalue ranges from 162000.00 - 69615000.00  
# 5.price per pound starts from 0.49 to 4.15  

# 1.5) Find the average production per state and shape of dataset.

# In[8]:


#average production
average_production_per_state = df.groupby('state')['totalprod'].mean()
print("Average production per state wise list:")
print(average_production_per_state.head())

# In[9]:


#shape of the dataset
dataset_shape = df.shape
print("\nShape of the dataset:")
print(dataset_shape)

# 1.6) Check the distribution of records for every year

# In[47]:


import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(12, 6))
sns.countplot(x='year', data=df, palette='viridis')
plt.title('Distribution of Records for Each Year')
plt.xlabel('Year')
plt.ylabel('Number of Records')
plt.show()




# 1.7) Find top 10 years with highest totalprod.

# In[11]:


top_10_years = df.groupby('year')['totalprod'].sum().nlargest(10)
print("Top 10 years with the highest total production:")
print(top_10_years) 

# 1.8) Find years with highest and lowest totalprod.

# In[12]:


#Highest totalprod
year_highest_totalprod = df.groupby('year')['totalprod'].sum().idxmax()

#lowest totalprod
year_lowest_totalprod = df.groupby('year')['totalprod'].sum().idxmin()

print(f"Year with the highest total production: {year_highest_totalprod}")
print(f"Year with the lowest total production: {year_lowest_totalprod}")

# 1.9) Find top 10 states with highest totalprod

# In[13]:


#top 10 states with the highest total production
top_10_states = df.groupby('state')['totalprod'].sum().nlargest(10)

print("Top 10 states with the highest total production:")
print(top_10_states)

# # Q2. Data Visualization

# 2.1) Visualize Q1.8 and Q1.9

# In[14]:



# Group by year and calculate the total production
totalprod_by_year = df.groupby('year')['totalprod'].sum().reset_index()

# Create a bar plot to visualize total production across years
plt.figure(figsize=(12, 6))
sns.barplot(x='year', y='totalprod', data=totalprod_by_year, palette='viridis')
plt.title('Total Production Across Years')
plt.xlabel('Year')
plt.ylabel('Total Production (Pounds)')
plt.show()


# ### OBSERVATION
# 
# Year with the highest total production: 2000        
# Year with the lowest total production: 2012

# In[18]:


# Calculate the top 10 states with the highest total production
top_10_states = df.groupby('state')['totalprod'].sum().nlargest(10)

# Calculate the top 10 states with the highest total production
top_10_states = df.groupby('state')['totalprod'].sum().nlargest(10)


# Plotting the bar chart
plt.figure(figsize=(10, 6))
top_10_states.plot(kind='bar', color='skyblue')
plt.title('Top 10 States with Highest Total Production')
plt.xlabel('State')
plt.ylabel('Total Production')
plt.xticks(rotation=45, ha='right')  # Adjust the rotation of x-axis labels for better readability
plt.show()

print("Top 10 states with the highest total production:")
print(top_10_states)

# 2.2) Find states with minimum and max price per lb.

# In[21]:


#state with minimum price lb
state_min_price = df.loc[df['priceperlb'].idxmin(), 'state']

#state with max price lb
state_max_price = df.loc[df['priceperlb'].idxmax(), 'state']

#2.3)visualize of states with minimum and max price per lb. 
plt.figure(figsize=(10, 6))
sns.boxplot(x='state', y='priceperlb', data=df[df['state'] == state_min_price], palette='viridis')
plt.title(f'Price per Pound - {state_min_price}')
plt.xlabel('State')
plt.ylabel('Price per Pound ($)')
plt.xticks(rotation=45, ha='right')
plt.show()

print(f"State with the minimum price per pound: {state_min_price}")
print(f"State with the maximum price per pound: {state_max_price}")

# 2.4) Visualize the totalprod with respect to year. 

# In[44]:


# Plotting total production with respect to year
# Set up the plotting style
sns.set(style="whitegrid")

# Visualization of Total Production with respect to Year
plt.figure(figsize=(12, 6))
sns.lineplot(x='year', y='totalprod', data=df, marker='o', color='blue')
plt.title('Total Production Over the Years')
plt.xlabel('Year')
plt.ylabel('Total Production (Pounds)')
plt.show()

# #### OBSERVATION
# 
# 1.Year  2000 has a highest total production   
# 2.Year 2012 has lowest production
# 

# 2.5) Visualize pairplot and share your insights. 

# In[24]:


# Set up the plotting style 
sns.set(style="whitegrid")

# Select numerical columns for the pairplot
numerical_columns = ['numcol', 'yieldpercol', 'totalprod', 'stocks', 'priceperlb', 'prodvalue']

# Create a pairplot
sns.pairplot(df[numerical_columns])
plt.suptitle('Pairplot of Numerical Variables', y=1.02)
plt.show()

# #### OBSERVATION
# 
# 1.Number of colonies and totalprod has a strong positive correlation as number of colonies increase total production, stocks increases  
# 2.numcol and prodvalue has a positve corrilation   
# 3.yieldpercol has no such strong relation with any of them    
# 4.totalprod and prodvalue has a positve corrilation 

# # Q3 – Statistical Analysis

# 3.1) Visualize distribution of numcol, yieldpercol, priceperlb, stocks in one single frame using subplots and share your insights.

# In[25]:


#plotting style
sns.set(style="whitegrid")

#columns for the subplot
selected_columns = ['numcol', 'yieldpercol', 'priceperlb', 'stocks']

#subplots
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))

# Flatten the axes for easier indexing
axes = axes.flatten()


for i, column in enumerate(selected_columns):
    sns.histplot(df[column], kde=True, ax=axes[i], color='skyblue')
    axes[i].set_title(f'Distribution of {column}')
    axes[i].set_xlabel(column)
    axes[i].set_ylabel('Frequency')

# Adjust layout
plt.tight_layout()
plt.show()

# #### OBSERVATRION 
# 
# 1.Number of colonies, priceperpounds and stocks distribution are right skewed  
# 2.Yield per colony is of normal distribution  

# 3.2) Visualize, boxplot and confirm if there are any outliers. 

# In[27]:


# Set up the plotting style
sns.set(style="whitegrid")


selected_columns = ['numcol', 'yieldpercol', 'priceperlb', 'stocks']

# Creating subplots for each variable
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))
axes = axes.flatten()

# Creating boxplots for each variable
for i, column in enumerate(selected_columns):
    sns.boxplot(x=df[column], ax=axes[i], color='skyblue')
    axes[i].set_title(f'Boxplot of {column}')
    axes[i].set_xlabel(column)

# Adjust layout
plt.tight_layout()
plt.show()

# #### OBSERVATION
# Number of colonies, yieldpercol, priceperlb and stocks has outliers

# 3.3) Find Skewness and Kurtosis of complete dataframe. 

# In[30]:


from scipy.stats import skew, kurtosis

# Calculate skewness and kurtosis for the complete DataFrame
skewness_values = df.skew()
kurtosis_values = df.kurtosis()

# Display the results
print("Skewness for each column:")
print(skewness_values)

print("\nKurtosis for each column:")
print(kurtosis_values)

# 3.4) Make a new copy of dataset and use for further analysis. 

# In[37]:


df_copy = df.copy()
print("Info about the copied DataFrame:")
print(df_copy.info())

# 3.5) Try to make the skewed data as normal as possible & visualize the same.

# In[40]:


#skewed column for transformation
skewed_column = 'totalprod'

# Applying log transformation to the skewed column
df['log_transformed'] = np.log1p(df[skewed_column])

# Visualing the original and log-transformed distributions
plt.figure(figsize=(12, 6))

# Original Distribution
plt.subplot(1, 2, 1)
sns.histplot(df[skewed_column], kde=True, color='blue')
plt.title(f'Original Distribution - {skewed_column}')

# Log-Transformed Distribution
plt.subplot(1, 2, 2)
sns.histplot(df['log_transformed'], kde=True, color='green')
plt.title(f'Log-Transformed Distribution - {skewed_column}')

plt.tight_layout()
plt.show() 

# ### OBSERVATION
# 
# 1. Orginal distribution is right skewed
# 2. After applying log transformation, it compresses large values and expands small values, making the distribution more symmetrical.
# 3. It reduces the impact of extreme values and outliers, helping to make the distribution more normal or approximately normal.

# In[ ]:



