import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler, NearMiss


url = "https://raw.githubusercontent.com/AnjulaMehto/Sampling_Assignment/main/Creditcard_data.csv"
data = pd.read_csv(url)

print("Dataset Loaded Successfully\n")
print(data.head())
print("\nClass Distribution:")
print(data['Class'].value_counts())



X = data.drop("Class", axis=1)
y = data["Class"]



scaler = StandardScaler()
X = scaler.fit_transform(X)


samplers = {
    "Sampling1": RandomUnderSampler(random_state=42),
    "Sampling2": RandomOverSampler(random_state=42),
    "Sampling3": SMOTE(random_state=42),
    "Sampling4": NearMiss(),
    "Sampling5": SMOTE(random_state=42, k_neighbors=3)
}


models = {
    "M1": LogisticRegression(max_iter=1000),
    "M2": DecisionTreeClassifier(random_state=42),
    "M3": RandomForestClassifier(random_state=42),
    "M4": SVC(),
    "M5": GaussianNB()
}


results = pd.DataFrame(index=models.keys(), columns=samplers.keys())

for s_name, sampler in samplers.items():
    print(f"\nApplying {s_name}...")
    
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.3, random_state=42
    )

    for m_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        results.loc[m_name, s_name] = round(acc, 2)


print("\n================ FINAL ACCURACY TABLE ================\n")
print(results)


print("\n=========== BEST SAMPLING TECHNIQUE PER MODEL ===========\n")
for model in results.index:
    best_sampling = results.loc[model].astype(float).idxmax()
    best_score = results.loc[model].max()
    print(f"{model} → {best_sampling} with Accuracy = {best_score}%")


results.to_csv("sampling_results.csv")
print("\nResults saved to sampling_results.csv")


