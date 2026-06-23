import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv('train.csv')
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.columns)
print(df.sample())
print(df.dtypes)
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop("Cabin", axis=1)
print(df.isnull().sum())
print(df.describe(include='all'))
print("Mean Age:", df["Age"].mean())
print("Median Age:", df["Age"].median())
print("Mode of Embarked:")
print(df["Embarked"].mode())

# passenger survived
passengers_survived = df['Survived'].value_counts()
plt.figure(figsize=(6,4))
plt.bar(['Not Survived','Survived'], passengers_survived,color='black')
plt.title("Count of passengers survived")
plt.xlabel("Survival")
plt.ylabel("Count")
plt.show()

# gender distribution 
survival_gender = pd.crosstab(df['Sex'], df['Survived'])
survival_gender.plot(kind='bar',color=('red','black'))
plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("survival count")
plt.show()

#  distribution of passenger class
pclass_counts = df['Pclass'].value_counts()
plt.figure(figsize=(6,4))
plt.bar(pclass_counts.index, pclass_counts.values,color='magenta')
plt.title("Distribution of passenger class")
plt.xlabel("Class")
plt.ylabel("Number of Passengers")
plt.show()

#  passenger class survival
class_survival= df.groupby('Pclass')['Survived'].mean()
plt.figure(figsize=(6,4))
plt.bar(class_survival.index, class_survival.values,color='yellow')
plt.title("Passenger Class survival")
plt.xlabel("Class")
plt.ylabel("Survival")
plt.show()

#  age distribution
plt.figure(figsize=(8,5))
plt.hist(df['Age'], bins=20,color='cyan')
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("number of passenger")
plt.show()

#  fare distribution
plt.figure(figsize=(8,5))
plt.hist(df['Fare'], bins=20,color='orange')
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()

#  age vs survival
survival_age = pd.crosstab(df['Sex'], df['Survived'])
survival_age.plot(kind='bar',color=('brown','black'))
plt.title("age vs Survival")
plt.xlabel("age")
plt.ylabel("survival count")
plt.show()

# fare vs survival
survival_fare = pd.crosstab(df['Sex'], df['Survived'])
survival_fare.plot(kind='bar',color=('purple','black'))
plt.title("fare vs Survival")
plt.xlabel("fare")
plt.ylabel("survival count")
plt.show()






































