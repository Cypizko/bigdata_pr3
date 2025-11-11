# Завдання 1
import pandas as pd
brainFile = './Data/brainsize.csv'
brainFrame = pd.read_csv(brainFile)
print(brainFrame.head())

# Завдання 2
print(brainFrame.describe())

# Завдання 3
import numpy as np
import matplotlib.pyplot as plt

menDf = brainFrame[(brainFrame.Gender == 'Male')]
womenDf = brainFrame[(brainFrame.Gender == 'Female')]

# Завдання 4
menMeanSmarts = menDf[["PIQ", "FSIQ", "VIQ"]].mean(axis=1)
plt.scatter(menMeanSmarts, menDf["MRI_Count"])
plt.show()

womenMeanSmarts = womenDf[["PIQ", "FSIQ", "VIQ"]].mean(axis=1)
plt.scatter(womenMeanSmarts, womenDf["MRI_Count"])
plt.show()

# Завдання 5
# brainFrame.corr(method='pearson')
# womenDf.corr(method='pearson')
# menDf.corr(method='pearson')

print(brainFrame.select_dtypes(include=["number"]).corr(method='pearson'))
print(womenDf.select_dtypes(include=["number"]).corr(method='pearson'))
print(menDf.select_dtypes(include=["number"]).corr(method='pearson'))


# Завдання 6
import seaborn as sns
# wcorr = womenDf.corr()
# sns.heatmap(wcorr)
# #plt.savefig('attribute_correlations_women.png', tight_layout=True)

# mcorr = menDf.corr()
# sns.heatmap(mcorr)
# #plt.savefig('attribute_correlations_men.png', tight_layout=True)


wcorr = womenDf.select_dtypes(include=["number"]).corr()
sns.heatmap(wcorr)
plt.savefig('attribute_correlations_women.png', bbox_inches='tight')
plt.show()


mcorr = menDf.select_dtypes(include=["number"]).corr()
sns.heatmap(mcorr)
plt.savefig('attribute_correlations_men.png', bbox_inches='tight')
plt.show()

