import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv('API_SP.POP.TOTL_DS2_en_csv_v2_38144.csv',skiprows=4)

year=df[['Country Name','2007']]
year=year.dropna()
country=["India","China","Nepal","Russian Federation","Angola"]
country_df=year[year['Country Name'].isin(country)]
x = country_df['Country Name'].values
y = country_df['2007'].values

print(year.head())
print(plt.figure(figsize=(12,10)))
print(plt.bar(x,y,color='yellow',width=0.4))
print(plt.title('Population in 2007'))
print(plt.xlabel('Country'))
print(plt.ylabel('Population'))
print(plt.show())
