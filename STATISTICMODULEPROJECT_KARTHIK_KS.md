### DOMAIN : Agriculture   


### CONTEXT : In 2006, global concern was raised over the rapid decline in the honeybee population, an integral component to American honey agriculture. Large numbers of hives were lost to Colony Collapse Disorder, a phenomenon of disappearing worker bees causing the remaining hive colony to collapse. Speculation to the cause of this disorder points to hive diseases and pesticides harming the pollinators, though no overall consensus has been reached. Twelve years later, some industries are observing recovery but the American honey industry is still largely struggling. The U.S. used to locally produce over half the honey it consumes per year. Now, honey mostly comes from overseas, with 350 of the 400 million pounds of honey consumed every year originating from imports. This dataset provides insight into honey production supply and demand in America by state from 1998 to 2012


### PROJECT OBJECTIVE : Perform various EDA & statistical analysis to understand about the data and represent the same

# Q1. Data Collection and Data Preprocessing 
1.1) Import required libraries mand import csv file into a dataframe.


```python
#importing the libraries
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
```


```python
#load the dataset
df = pd.read_csv("honeyproduction.csv")
df = pd.DataFrame(df)
```


```python
#Top 5 rows
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>state</th>
      <th>numcol</th>
      <th>yieldpercol</th>
      <th>totalprod</th>
      <th>stocks</th>
      <th>priceperlb</th>
      <th>prodvalue</th>
      <th>year</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>AL</td>
      <td>16000.0</td>
      <td>71</td>
      <td>1136000.0</td>
      <td>159000.0</td>
      <td>0.72</td>
      <td>818000.0</td>
      <td>1998</td>
    </tr>
    <tr>
      <th>1</th>
      <td>AZ</td>
      <td>55000.0</td>
      <td>60</td>
      <td>3300000.0</td>
      <td>1485000.0</td>
      <td>0.64</td>
      <td>2112000.0</td>
      <td>1998</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AR</td>
      <td>53000.0</td>
      <td>65</td>
      <td>3445000.0</td>
      <td>1688000.0</td>
      <td>0.59</td>
      <td>2033000.0</td>
      <td>1998</td>
    </tr>
    <tr>
      <th>3</th>
      <td>CA</td>
      <td>450000.0</td>
      <td>83</td>
      <td>37350000.0</td>
      <td>12326000.0</td>
      <td>0.62</td>
      <td>23157000.0</td>
      <td>1998</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CO</td>
      <td>27000.0</td>
      <td>72</td>
      <td>1944000.0</td>
      <td>1594000.0</td>
      <td>0.70</td>
      <td>1361000.0</td>
      <td>1998</td>
    </tr>
  </tbody>
</table>
</div>




```python
#data info
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 626 entries, 0 to 625
    Data columns (total 8 columns):
     #   Column       Non-Null Count  Dtype  
    ---  ------       --------------  -----  
     0   state        626 non-null    object 
     1   numcol       626 non-null    float64
     2   yieldpercol  626 non-null    int64  
     3   totalprod    626 non-null    float64
     4   stocks       626 non-null    float64
     5   priceperlb   626 non-null    float64
     6   prodvalue    626 non-null    float64
     7   year         626 non-null    int64  
    dtypes: float64(5), int64(2), object(1)
    memory usage: 39.2+ KB
    

1.2) Show the column names of all individual datasets


```python
#column names for the honey production dataset
print("Columns for Honey Production Dataset:")
print(df.columns)
```

    Columns for Honey Production Dataset:
    Index(['state', 'numcol', 'yieldpercol', 'totalprod', 'stocks', 'priceperlb',
           'prodvalue', 'year'],
          dtype='object')
    

1.3) Change the datatype of all columns expect price per lb. 


```python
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
```

    Data types before conversion:
    state           object
    numcol         float64
    yieldpercol      int64
    totalprod      float64
    stocks         float64
    priceperlb     float64
    prodvalue      float64
    year             int64
    dtype: object
    
    
    Data types after conversion:
    state           object
    numcol         float64
    yieldpercol    float64
    totalprod      float64
    stocks         float64
    priceperlb     float64
    prodvalue      float64
    year           float64
    dtype: object
    

1.4) Share 5-point summary and the details about the dataset


```python
five_point_summary = df.describe().transpose()[['min', '25%', '50%', '75%', 'max']]
print("\n5-point summary for numerical variables:")
print(five_point_summary)
```

    
    5-point summary for numerical variables:
                       min          25%         50%         75%          max
    numcol         2000.00    9000.0000    26000.00    63750.00    510000.00
    yieldpercol      19.00      48.0000       60.00       74.00       136.00
    totalprod     84000.00  475000.0000  1533000.00  4175250.00  46410000.00
    stocks         8000.00  143000.0000   439500.00  1489500.00  13800000.00
    priceperlb        0.49       0.9325        1.36        1.68         4.15
    prodvalue    162000.00  759250.0000  1841500.00  4703250.00  69615000.00
    year           1998.00    2001.0000     2005.00     2009.00      2012.00
    

#### OBSERVATION

1.Number of colonies in every state are spread over a huge range. Ranging from 2000.00-510000.00  
2.standard deviation of numcol is very high   
3.The mean numcol is close to the 75% percentile of the data, indicating a right skew.  
4.prodvalue ranges from 162000.00 - 69615000.00  
5.price per pound starts from 0.49 to 4.15  

1.5) Find the average production per state and shape of dataset.


```python
#average production
average_production_per_state = df.groupby('state')['totalprod'].mean()
print("Average production per state wise list:")
print(average_production_per_state.head())
```

    Average production per state wise list:
    state
    AL    8.254667e+05
    AR    2.810400e+06
    AZ    2.032267e+06
    CA    2.316900e+07
    CO    1.750600e+06
    Name: totalprod, dtype: float64
    


```python
#shape of the dataset
dataset_shape = df.shape
print("\nShape of the dataset:")
print(dataset_shape)
```

    
    Shape of the dataset:
    (626, 8)
    

1.6) Check the distribution of records for every year


```python
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(12, 6))
sns.countplot(x='year', data=df, palette='viridis')
plt.title('Distribution of Records for Each Year')
plt.xlabel('Year')
plt.ylabel('Number of Records')
plt.show()



```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_17_0.png)
    


1.7) Find top 10 years with highest totalprod.


```python
top_10_years = df.groupby('year')['totalprod'].sum().nlargest(10)
print("Top 10 years with the highest total production:")
print(top_10_years) 
```

    Top 10 years with the highest total production:
    year
    2000.0    219558000.0
    1998.0    219519000.0
    1999.0    202387000.0
    2001.0    185748000.0
    2004.0    182729000.0
    2003.0    181372000.0
    2010.0    175294000.0
    2005.0    173969000.0
    2002.0    171265000.0
    2008.0    162972000.0
    Name: totalprod, dtype: float64
    

1.8) Find years with highest and lowest totalprod.


```python
#Highest totalprod
year_highest_totalprod = df.groupby('year')['totalprod'].sum().idxmax()

#lowest totalprod
year_lowest_totalprod = df.groupby('year')['totalprod'].sum().idxmin()

print(f"Year with the highest total production: {year_highest_totalprod}")
print(f"Year with the lowest total production: {year_lowest_totalprod}")
```

    Year with the highest total production: 2000.0
    Year with the lowest total production: 2012.0
    

1.9) Find top 10 states with highest totalprod


```python
#top 10 states with the highest total production
top_10_states = df.groupby('state')['totalprod'].sum().nlargest(10)

print("Top 10 states with the highest total production:")
print(top_10_states)
```

    Top 10 states with the highest total production:
    state
    ND    475085000.0
    CA    347535000.0
    SD    266141000.0
    FL    247048000.0
    MT    156562000.0
    MN    144360000.0
    TX    104904000.0
    WI     81833000.0
    MI     72820000.0
    ID     66160000.0
    Name: totalprod, dtype: float64
    

# Q2. Data Visualization

2.1) Visualize Q1.8 and Q1.9


```python

# Group by year and calculate the total production
totalprod_by_year = df.groupby('year')['totalprod'].sum().reset_index()

# Create a bar plot to visualize total production across years
plt.figure(figsize=(12, 6))
sns.barplot(x='year', y='totalprod', data=totalprod_by_year, palette='viridis')
plt.title('Total Production Across Years')
plt.xlabel('Year')
plt.ylabel('Total Production (Pounds)')
plt.show()

```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_26_0.png)
    


### OBSERVATION

Year with the highest total production: 2000        
Year with the lowest total production: 2012


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_28_0.png)
    


    Top 10 states with the highest total production:
    state
    ND    475085000.0
    CA    347535000.0
    SD    266141000.0
    FL    247048000.0
    MT    156562000.0
    MN    144360000.0
    TX    104904000.0
    WI     81833000.0
    MI     72820000.0
    ID     66160000.0
    Name: totalprod, dtype: float64
    

2.2) Find states with minimum and max price per lb.


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_30_0.png)
    


    State with the minimum price per pound: LA
    State with the maximum price per pound: HI
    

2.4) Visualize the totalprod with respect to year. 


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_32_0.png)
    


#### OBSERVATION

1.Year  2000 has a highest total production   
2.Year 2012 has lowest production


2.5) Visualize pairplot and share your insights. 


```python
# Set up the plotting style 
sns.set(style="whitegrid")

# Select numerical columns for the pairplot
numerical_columns = ['numcol', 'yieldpercol', 'totalprod', 'stocks', 'priceperlb', 'prodvalue']

# Create a pairplot
sns.pairplot(df[numerical_columns])
plt.suptitle('Pairplot of Numerical Variables', y=1.02)
plt.show()
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_35_0.png)
    


#### OBSERVATION

1.Number of colonies and totalprod has a strong positive correlation as number of colonies increase total production, stocks increases  
2.numcol and prodvalue has a positve corrilation   
3.yieldpercol has no such strong relation with any of them    
4.totalprod and prodvalue has a positve corrilation 

# Q3 – Statistical Analysis

3.1) Visualize distribution of numcol, yieldpercol, priceperlb, stocks in one single frame using subplots and share your insights.


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_39_0.png)
    


#### OBSERVATRION 

1.Number of colonies, priceperpounds and stocks distribution are right skewed  
2.Yield per colony is of normal distribution  

3.2) Visualize, boxplot and confirm if there are any outliers. 


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_42_0.png)
    


#### OBSERVATION
Number of colonies, yieldpercol, priceperlb and stocks has outliers

3.3) Find Skewness and Kurtosis of complete dataframe. 


```python
from scipy.stats import skew, kurtosis

# Calculate skewness and kurtosis for the complete DataFrame
skewness_values = df.skew()
kurtosis_values = df.kurtosis()

# Display the results
print("Skewness for each column:")
print(skewness_values)

print("\nKurtosis for each column:")
print(kurtosis_values)
```

    Skewness for each column:
    numcol         2.762265
    yieldpercol    0.693433
    totalprod      2.901248
    stocks         3.231799
    priceperlb     1.194120
    prodvalue      3.841915
    year           0.046555
    dtype: float64
    
    Kurtosis for each column:
    numcol          7.880120
    yieldpercol     0.593365
    totalprod       8.897969
    stocks         11.354505
    priceperlb      2.113795
    prodvalue      19.316621
    year           -1.207826
    dtype: float64
    

    C:\Users\Karthik\AppData\Local\Temp\ipykernel_828\1315250240.py:6: FutureWarning: Dropping of nuisance columns in DataFrame reductions (with 'numeric_only=None') is deprecated; in a future version this will raise TypeError.  Select only valid columns before calling the reduction.
      skewness_values = df.skew()
    C:\Users\Karthik\AppData\Local\Temp\ipykernel_828\1315250240.py:7: FutureWarning: Dropping of nuisance columns in DataFrame reductions (with 'numeric_only=None') is deprecated; in a future version this will raise TypeError.  Select only valid columns before calling the reduction.
      kurtosis_values = df.kurtosis()
    

3.4) Make a new copy of dataset and use for further analysis. 


```python
df_copy = df.copy()
print("Info about the copied DataFrame:")
print(df_copy.info())
```

    Info about the copied DataFrame:
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 626 entries, 0 to 625
    Data columns (total 8 columns):
     #   Column       Non-Null Count  Dtype  
    ---  ------       --------------  -----  
     0   state        626 non-null    object 
     1   numcol       626 non-null    float64
     2   yieldpercol  626 non-null    float64
     3   totalprod    626 non-null    float64
     4   stocks       626 non-null    float64
     5   priceperlb   626 non-null    float64
     6   prodvalue    626 non-null    float64
     7   year         626 non-null    float64
    dtypes: float64(7), object(1)
    memory usage: 39.2+ KB
    None
    

3.5) Try to make the skewed data as normal as possible & visualize the same.


```python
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
```


    
![png](STATISTICMODULEPROJECT_KARTHIK_KS_files/STATISTICMODULEPROJECT_KARTHIK_KS_49_0.png)
    


### OBSERVATION

1. Orginal distribution is right skewed
2. After applying log transformation, it compresses large values and expands small values, making the distribution more symmetrical.
3. It reduces the impact of extreme values and outliers, helping to make the distribution more normal or approximately normal.


```python

```
